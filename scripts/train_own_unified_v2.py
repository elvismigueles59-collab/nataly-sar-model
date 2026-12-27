import os
import glob
import time
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.networks.mininataly_unified_v2 import MiniNatalyUnifiedV2

IMGSZ = 256
GRID = IMGSZ // 8  # 32
EPOCHS = int(os.getenv("EPOCHS", "30"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
CONF_THRESH = 0.25
IOU_THRESH = 0.50
DATASET_DIRS = ["datasets/thermal_person", "datasets/rgb_person"]
OUT_DIR = "models/own_model"
PTH_PATH = os.path.join(OUT_DIR, "own_unified_v2.pth")
ONNX_PATH = os.path.join(OUT_DIR, "own_unified_v2.onnx")

os.makedirs(OUT_DIR, exist_ok=True)


def scene_label_from_bgr(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lum = float(gray.mean()) / 255.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = float(hsv[:, :, 1].mean()) / 255.0
    if lum > 0.45:
        return 0
    if lum < 0.20:
        return 1
    if sat < 0.25:
        return 2
    return 3


def build_seg_target(boxes, grid):
    seg = np.zeros((grid, grid), dtype=np.float32)
    for cx, cy, w, h in boxes:
        x1, y1 = cx - w / 2.0, cy - h / 2.0
        x2, y2 = cx + w / 2.0, cy + h / 2.0
        for gy in range(grid):
            ccy = (gy + 0.5) / grid
            for gx in range(grid):
                ccx = (gx + 0.5) / grid
                if x1 <= ccx <= x2 and y1 <= ccy <= y2:
                    seg[gy, gx] = 1.0
    return seg


class UnifiedDataset(Dataset):
    def __init__(self, dirs, split="train", imgsz=IMGSZ):
        self.imgsz = imgsz
        self.items = []
        for root in dirs:
            img_dir = os.path.join(root, "images", split)
            lbl_dir = os.path.join(root, "labels", split)
            if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
                continue
            domain = "thermal" if "thermal" in root else "rgb"
            paths = (
                glob.glob(os.path.join(img_dir, "*.jpg"))
                + glob.glob(os.path.join(img_dir, "*.jpeg"))
                + glob.glob(os.path.join(img_dir, "*.png"))
            )
            count = 0
            for p in sorted(paths):
                stem = os.path.splitext(os.path.basename(p))[0]
                lp = os.path.join(lbl_dir, stem + ".txt")
                if not os.path.exists(lp):
                    continue
                boxes = []
                with open(lp, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5 and parts[0] == "0":
                            cx, cy, w, h = map(float, parts[1:5])
                            boxes.append([cx, cy, w, h])
                if boxes:
                    self.items.append((p, boxes, domain))
                    count += 1
            print(f"[DATASET] {root} ({split}): {count} imagenes ({domain})")
        print(f"[DATASET] Total {split}: {len(self.items)}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, boxes, domain = self.items[idx]
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, (self.imgsz, self.imgsz))

        if domain == "thermal":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        scene_label = scene_label_from_bgr(img)

        x = img.astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)

        obj = np.zeros((GRID, GRID), dtype=np.float32)
        box_tgt = np.zeros((GRID, GRID, 4), dtype=np.float32)
        for cx, cy, w, h in boxes:
            gx = min(max(int(cx * GRID), 0), GRID - 1)
            gy = min(max(int(cy * GRID), 0), GRID - 1)
            tx = float(np.clip(cx * GRID - gx, 0.0, 1.0))
            ty = float(np.clip(cy * GRID - gy, 0.0, 1.0))
            if obj[gy, gx] == 0.0 or (w * h) > (box_tgt[gy, gx, 2] * box_tgt[gy, gx, 3]):
                obj[gy, gx] = 1.0
                box_tgt[gy, gx] = [tx, ty, w, h]

        seg_tgt = build_seg_target(boxes, GRID)

        return (
            torch.from_numpy(x),
            torch.from_numpy(obj),
            torch.from_numpy(box_tgt),
            torch.from_numpy(seg_tgt),
            torch.tensor(scene_label, dtype=torch.long),
            domain,
        )


def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    objs = torch.stack([b[1] for b in batch], dim=0)
    boxes = torch.stack([b[2] for b in batch], dim=0)
    segs = torch.stack([b[3] for b in batch], dim=0)
    scenes = torch.stack([b[4] for b in batch], dim=0)
    domains = [b[5] for b in batch]
    return xs, objs, boxes, segs, scenes, domains


def giou_loss(pred_boxes, tgt_boxes):
    if pred_boxes.shape[0] == 0:
        return torch.tensor(0.0, device=pred_boxes.device)
    p_cx, p_cy, p_w, p_h = pred_boxes[:, 0], pred_boxes[:, 1], pred_boxes[:, 2], pred_boxes[:, 3]
    t_cx, t_cy, t_w, t_h = tgt_boxes[:, 0], tgt_boxes[:, 1], tgt_boxes[:, 2], tgt_boxes[:, 3]
    p_x1 = p_cx - p_w / 2; p_y1 = p_cy - p_h / 2
    p_x2 = p_cx + p_w / 2; p_y2 = p_cy + p_h / 2
    t_x1 = t_cx - t_w / 2; t_y1 = t_cy - t_h / 2
    t_x2 = t_cx + t_w / 2; t_y2 = t_cy + t_h / 2
    ix1 = torch.max(p_x1, t_x1); iy1 = torch.max(p_y1, t_y1)
    ix2 = torch.min(p_x2, t_x2); iy2 = torch.min(p_y2, t_y2)
    inter = torch.clamp(ix2 - ix1, min=0) * torch.clamp(iy2 - iy1, min=0)
    p_area = torch.clamp(p_w, min=1e-6) * torch.clamp(p_h, min=1e-6)
    t_area = torch.clamp(t_w, min=1e-6) * torch.clamp(t_h, min=1e-6)
    union = p_area + t_area - inter + 1e-6
    iou = inter / union
    cx1 = torch.min(p_x1, t_x1); cy1 = torch.min(p_y1, t_y1)
    cx2 = torch.max(p_x2, t_x2); cy2 = torch.max(p_y2, t_y2)
    c_area = torch.clamp(cx2 - cx1, min=1e-6) * torch.clamp(cy2 - cy1, min=1e-6)
    giou = iou - (c_area - union) / (c_area + 1e-6)
    return (1.0 - giou).mean()


def iou_xywh(b1, b2):
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float32)
    x1 = b1[:, 0:1] - b1[:, 2:3] / 2; y1 = b1[:, 1:2] - b1[:, 3:4] / 2
    x2 = b1[:, 0:1] + b1[:, 2:3] / 2; y2 = b1[:, 1:2] + b1[:, 3:4] / 2
    qx1 = b2[:, 0:1] - b2[:, 2:3] / 2; qy1 = b2[:, 1:2] - b2[:, 3:4] / 2
    qx2 = b2[:, 0:1] + b2[:, 2:3] / 2; qy2 = b2[:, 1:2] + b2[:, 3:4] / 2
    ix1 = np.maximum(x1, qx1.T); iy1 = np.maximum(y1, qy1.T)
    ix2 = np.minimum(x2, qx2.T); iy2 = np.minimum(y2, qy2.T)
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area1 = b1[:, 2] * b1[:, 3]; area2 = b2[:, 2] * b2[:, 3]
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-6)


def nms_xywh(boxes, scores, iou_thr=0.45):
    if len(boxes) == 0:
        return []
    idxs = scores.argsort()[::-1]
    keep = []
    while len(idxs) > 0:
        i = idxs[0]
        keep.append(i)
        if len(idxs) == 1:
            break
        ious = iou_xywh(boxes[i:i + 1], boxes[idxs[1:]])[0]
        idxs = idxs[1:][ious < iou_thr]
    return keep


def decode_batch(det_out, conf_thresh=CONF_THRESH):
    probs = torch.sigmoid(det_out[:, 0]).detach().cpu().numpy()
    box_sig = torch.sigmoid(det_out[:, 1:5]).permute(0, 2, 3, 1).detach().cpu().numpy()
    results = []
    for b in range(det_out.shape[0]):
        cand = []
        for gy in range(GRID):
            for gx in range(GRID):
                p = float(probs[b, gy, gx])
                if p < conf_thresh:
                    continue
                tx, ty, w, h = box_sig[b, gy, gx]
                cx = (gx + float(tx)) / GRID
                cy = (gy + float(ty)) / GRID
                w = float(np.clip(w, 0.001, 1.0))
                h = float(np.clip(h, 0.001, 1.0))
                cand.append([cx, cy, w, h, p])
        if cand:
            cand = np.array(cand, dtype=np.float32)
            keep = nms_xywh(cand[:, :4], cand[:, 4], 0.45)
            results.append(cand[keep])
        else:
            results.append(np.zeros((0, 5), dtype=np.float32))
    return results


def metrics_det(all_gt, all_preds):
    tp = fp = fn = total_gt = 0
    scores_labels = []
    for gt, preds in zip(all_gt, all_preds):
        total_gt += len(gt)
        if len(preds) == 0:
            fn += len(gt)
            continue
        matched = set()
        for i in np.argsort(preds[:, 4])[::-1]:
            ious = iou_xywh(preds[i:i + 1, :4], gt)[0] if len(gt) else []
            best = -1.0
            bj = -1
            for j, v in enumerate(ious):
                if j not in matched and v > best:
                    best = v
                    bj = j
            if best >= IOU_THRESH and bj >= 0:
                tp += 1
                matched.add(bj)
                scores_labels.append((float(preds[i, 4]), 1))
            else:
                fp += 1
                scores_labels.append((float(preds[i, 4]), 0))
        fn += len(gt) - len(matched)
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    ap = 0.0
    if total_gt > 0 and scores_labels:
        scores_labels.sort(key=lambda x: x[0], reverse=True)
        tps = np.cumsum([s[1] for s in scores_labels])
        fps = np.cumsum([1 - s[1] for s in scores_labels])
        ps = tps / (tps + fps + 1e-9)
        rs = tps / (total_gt + 1e-9)
        prev = 0.0
        for r, p in zip(rs, ps):
            ap += (r - prev) * p
            prev = r
    return {
        "gt": total_gt,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "ap50": round(float(np.clip(ap, 0.0, 1.0)), 4),
    }


def metrics_seg(all_seg_gt, all_seg_pred, thresh=0.5):
    tp = fp = fn = 0
    for gt, pr in zip(all_seg_gt, all_seg_pred):
        g = gt.astype(bool).flatten()
        p = (pr >= thresh).flatten()
        tp += int(np.logical_and(g, p).sum())
        fp += int(np.logical_and(~g, p).sum())
        fn += int(np.logical_and(g, ~p).sum())
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    iou = tp / (tp + fp + fn + 1e-9)
    return {
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "iou": round(float(iou), 4),
    }


def evaluate(model, loader, device):
    model.eval()
    det = {"thermal": ([], []), "rgb": ([], [])}
    seg = {"thermal": ([], []), "rgb": ([], [])}
    scene_correct = 0
    scene_total = 0
    with torch.no_grad():
        for x, objs, boxes, seg_tgts, scenes, domains in loader:
            x = x.to(device)
            det_out, seg_out, scene_out = model(x)
            preds_list = decode_batch(det_out)
            seg_probs = torch.sigmoid(seg_out[:, 0]).cpu().numpy()
            scene_pred = scene_out.argmax(dim=1).cpu().numpy()
            for i, dom in enumerate(domains):
                gt_boxes = []
                for gy in range(GRID):
                    for gx in range(GRID):
                        if objs[i, gy, gx] > 0.5:
                            tx, ty, w, h = boxes[i, gy, gx].numpy().tolist()
                            cx = (gx + tx) / GRID
                            cy = (gy + ty) / GRID
                            gt_boxes.append([cx, cy, w, h])
                gt_arr = np.array(gt_boxes, dtype=np.float32).reshape(-1, 4)
                det[dom][0].append(gt_arr)
                det[dom][1].append(preds_list[i])
                seg[dom][0].append(seg_tgts[i].numpy())
                seg[dom][1].append(seg_probs[i])
                if int(scene_pred[i]) == int(scenes[i]):
                    scene_correct += 1
                scene_total += 1

    out = {}
    for dom in ("thermal", "rgb"):
        if det[dom][0]:
            out[f"det_{dom}"] = metrics_det(det[dom][0], det[dom][1])
            out[f"seg_{dom}"] = metrics_seg(seg[dom][0], seg[dom][1])
    out["scene_acc"] = round(scene_correct / max(1, scene_total), 4)
    print("[EVAL]", out)
    return out


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", device)
    print(f"MiniNatalyUnified v2 | IMGSZ={IMGSZ} | GRID={GRID} | BATCH={BATCH_SIZE} | EPOCHS={EPOCHS}")

    train_ds = UnifiedDataset(DATASET_DIRS, "train")
    val_ds = UnifiedDataset(DATASET_DIRS, "val")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=(2 if device.type == "cuda" else 0),
        pin_memory=(device.type == "cuda"), collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=(2 if device.type == "cuda" else 0),
        pin_memory=(device.type == "cuda"), collate_fn=collate_fn
    )

    model = MiniNatalyUnifiedV2(num_scene_classes=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parametros del modelo: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    bce_obj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
    bce_seg = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0], device=device))
    ce_scene = nn.CrossEntropyLoss()

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for x, objs, boxes, seg_tgts, scenes, _ in train_loader:
            x = x.to(device)
            objs = objs.to(device)
            boxes = boxes.to(device)
            seg_tgts = seg_tgts.to(device)
            scenes = scenes.to(device)

            optimizer.zero_grad()
            det_out, seg_out, scene_out = model(x)

            pred_obj = det_out[:, 0]
            pred_box = torch.sigmoid(det_out[:, 1:5]).permute(0, 2, 3, 1)

            loss_obj = bce_obj(pred_obj, objs)

            pos_mask = objs > 0.5
            if pos_mask.sum() > 0:
                pos_idx = torch.nonzero(pos_mask, as_tuple=False)
                gx_f = pos_idx[:, 2].float()
                gy_f = pos_idx[:, 1].float()
                tgt = boxes[pos_mask]
                tgt_cx = (gx_f + tgt[:, 0]) / GRID
                tgt_cy = (gy_f + tgt[:, 1]) / GRID
                tgt_abs = torch.stack([tgt_cx, tgt_cy, tgt[:, 2], tgt[:, 3]], dim=-1)

                pred_t = pred_box[pos_mask]
                pred_cx = (gx_f + pred_t[:, 0]) / GRID
                pred_cy = (gy_f + pred_t[:, 1]) / GRID
                pred_abs = torch.stack([pred_cx, pred_cy, pred_t[:, 2], pred_t[:, 3]], dim=-1)

                loss_box = giou_loss(pred_abs, tgt_abs)
            else:
                loss_box = torch.tensor(0.0, device=device)

            loss_det = loss_obj + 3.0 * loss_box
            loss_seg = bce_seg(seg_out[:, 0], seg_tgts)
            loss_scene = ce_scene(scene_out, scenes)

            loss = loss_det + 1.0 * loss_seg + 0.5 * loss_scene
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, n_batches)
        print(f"Epoch {epoch}/{EPOCHS} | loss={avg_loss:.4f} | t={time.time() - t0:.1f}s")

    torch.save(model.state_dict(), PTH_PATH)
    print("✅ Pesos guardados en:", PTH_PATH)

    metrics = evaluate(model, val_loader, device)

    model.to("cpu")
    model.eval()
    dummy = torch.randn(1, 3, IMGSZ, IMGSZ)
    torch.onnx.export(
        model, dummy, ONNX_PATH,
        opset_version=12,
        input_names=["images"],
        output_names=["det", "seg", "scene"],
        dynamo=False,
    )
    print("✅ ONNX exportado en:", ONNX_PATH)

    try:
        net_cv = cv2.dnn.readNetFromONNX(ONNX_PATH)
        names = net_cv.getUnconnectedOutLayersNames()
        print("✅ OpenCV cargo el ONNX. Salidas:", names)
    except Exception as e:
        print("⚠️ OpenCV no pudo cargar el ONNX:", e)


if __name__ == "__main__":
    main()
