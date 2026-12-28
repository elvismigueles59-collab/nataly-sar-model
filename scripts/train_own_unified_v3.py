import os
import glob
import time
import json
import random
import shutil
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.networks.mininataly_unified_v3 import MiniNatalyUnifiedV3

CONF_THRESH = float(os.getenv("CONF_THRESH", "0.25"))
IOU_THRESH = 0.5
DATASET_DIRS = ["datasets/thermal_person", "datasets/rgb_person"]
OUT_DIR = "models/own_model"
PTH_PATH = os.path.join(OUT_DIR, "own_unified_v3.pth")
CKPT_PATH = os.path.join(OUT_DIR, "own_unified_v3_ckpt.pth")
ZIP_PATH = "/content/nataly_v3_resultados.zip"
os.makedirs(OUT_DIR, exist_ok=True)


def parse_stages():
    raw = os.getenv("STAGES", "256:35,384:35,512:35")
    batches = {256: 32, 384: 16, 512: 8, 640: 4}
    lrs = [1e-3, 5e-4, 3e-4, 2e-4]
    out = []
    for i, part in enumerate(raw.split(",")):
        r, e = part.split(":")
        r = int(r); e = int(e)
        out.append({"imgsz": r, "epochs": e, "batch": batches.get(r, 8), "lr": lrs[min(i, len(lrs) - 1)]})
    return out


def scene_label(bgr):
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
    seg = np.zeros((grid, grid), np.float32)
    for cx, cy, w, h in boxes:
        x1, y1 = cx - w / 2, cy - h / 2
        x2, y2 = cx + w / 2, cy + h / 2
        gx0 = max(0, int(x1 * grid)); gx1 = min(grid - 1, int(x2 * grid))
        gy0 = max(0, int(y1 * grid)); gy1 = min(grid - 1, int(y2 * grid))
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                ccx = (gx + 0.5) / grid
                ccy = (gy + 0.5) / grid
                if x1 <= ccx <= x2 and y1 <= ccy <= y2:
                    seg[gy, gx] = 1.0
    return seg


class UnifiedDataset(Dataset):
    def __init__(self, dirs, split, imgsz):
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
            n0 = len(self.items)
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
            print(f"[DATASET] {root} ({split}) imgsz={imgsz}: {len(self.items) - n0} ({domain})")
        print(f"[DATASET] Total {split}: {len(self.items)}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, boxes, domain = self.items[idx]
        imgsz = self.imgsz
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((imgsz, imgsz, 3), np.uint8)
        else:
            img = cv2.resize(img, (imgsz, imgsz))

        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            boxes = [[1.0 - cx, cy, w, h] for cx, cy, w, h in boxes]

        if domain == "thermal":
            if random.random() < 0.85:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(2.5, (8, 8))
                gray = clahe.apply(gray)
                img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            if random.random() < 0.5:
                a = random.uniform(0.85, 1.15)
                b = random.uniform(-15, 15)
                img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
            if random.random() < 0.3:
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.8, 1.25), 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        scene = scene_label(img)

        x = img.astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)

        grids = [imgsz // 8, imgsz // 16, imgsz // 32]
        objs = [np.zeros((g, g), np.float32) for g in grids]
        bxs = [np.zeros((g, g, 4), np.float32) for g in grids]

        for cx, cy, w, h in boxes:
            s = max(w, h)
            lvl = 0 if s < 0.075 else (1 if s < 0.20 else 2)
            g = grids[lvl]
            gx = min(max(int(cx * g), 0), g - 1)
            gy = min(max(int(cy * g), 0), g - 1)
            tx = float(np.clip(cx * g - gx, 0.0, 1.0))
            ty = float(np.clip(cy * g - gy, 0.0, 1.0))
            if objs[lvl][gy, gx] == 0.0 or (w * h) > (bxs[lvl][gy, gx, 2] * bxs[lvl][gy, gx, 3]):
                objs[lvl][gy, gx] = 1.0
                bxs[lvl][gy, gx] = [tx, ty, w, h]

        seg = build_seg_target(boxes, grids[0])
        gt = np.array(boxes, np.float32).reshape(-1, 4)

        return (
            torch.from_numpy(x),
            [torch.from_numpy(o) for o in objs],
            [torch.from_numpy(b) for b in bxs],
            torch.from_numpy(seg),
            torch.tensor(scene, dtype=torch.long),
            domain,
            torch.from_numpy(gt),
        )


def collate_fn(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    objs = [torch.stack([b[1][k] for b in batch], dim=0) for k in range(3)]
    bxs = [torch.stack([b[2][k] for b in batch], dim=0) for k in range(3)]
    segs = torch.stack([b[3] for b in batch], dim=0)
    scenes = torch.stack([b[4] for b in batch], dim=0)
    domains = [b[5] for b in batch]
    gts = [b[6] for b in batch]
    return xs, objs, bxs, segs, scenes, domains, gts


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


def decode_batch(dets, grids, conf_thresh=CONF_THRESH):
    B = dets[0].shape[0]
    cands = [[] for _ in range(B)]
    for k, det in enumerate(dets):
        g = grids[k]
        probs = torch.sigmoid(det[:, 0]).detach().cpu().numpy()
        bsig = torch.sigmoid(det[:, 1:5]).permute(0, 2, 3, 1).detach().cpu().numpy()
        for b in range(B):
            ys, xs = np.where(probs[b] >= conf_thresh)
            for gy, gx in zip(ys, xs):
                p = float(probs[b, gy, gx])
                tx, ty, w, h = bsig[b, gy, gx]
                cx = (gx + float(tx)) / g
                cy = (gy + float(ty)) / g
                w = float(np.clip(w, 0.001, 1.0))
                h = float(np.clip(h, 0.001, 1.0))
                cands[b].append([cx, cy, w, h, p])
    results = []
    for b in range(B):
        if cands[b]:
            arr = np.array(cands[b], np.float32)
            keep = nms_xywh(arr[:, :4], arr[:, 4], 0.45)
            results.append(arr[keep])
        else:
            results.append(np.zeros((0, 5), np.float32))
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
        "gt": int(total_gt),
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


def evaluate(model, loader, device, imgsz, conf=CONF_THRESH):
    grids = [imgsz // 8, imgsz // 16, imgsz // 32]
    model.eval()
    det = {"thermal": ([], []), "rgb": ([], [])}
    seg = {"thermal": ([], []), "rgb": ([], [])}
    sc_ok = 0
    sc_n = 0
    with torch.no_grad():
        for x, objs, bxs, segs, scenes, domains, gts in loader:
            d3, d4, d5, seg_out, scene_out = model(x.to(device))
            preds = decode_batch([d3, d4, d5], grids, conf)
            seg_p = torch.sigmoid(seg_out[:, 0]).cpu().numpy()
            sc_p = scene_out.argmax(dim=1).cpu().numpy()
            for i, dom in enumerate(domains):
                det[dom][0].append(gts[i].numpy())
                det[dom][1].append(preds[i])
                seg[dom][0].append(segs[i].numpy())
                seg[dom][1].append(seg_p[i])
                if int(sc_p[i]) == int(scenes[i]):
                    sc_ok += 1
                sc_n += 1
    out = {"imgsz": imgsz, "conf_thresh": conf}
    for dom in ("thermal", "rgb"):
        if det[dom][0]:
            out[f"det_{dom}"] = metrics_det(det[dom][0], det[dom][1])
            out[f"seg_{dom}"] = metrics_seg(seg[dom][0], seg[dom][1])
    out["scene_acc"] = round(sc_ok / max(1, sc_n), 4)
    print("[EVAL]", json.dumps(out, ensure_ascii=False))
    return out


def export_onnx(model, path, imgsz):
    model.to("cpu")
    model.eval()
    dummy = torch.randn(1, 3, imgsz, imgsz)
    torch.onnx.export(
        model, dummy, path,
        opset_version=12,
        input_names=["images"],
        output_names=["det3", "det4", "det5", "seg", "scene"],
        dynamo=False,
    )
    print("✅ ONNX exportado:", path, "| imgsz:", imgsz)
    try:
        net = cv2.dnn.readNetFromONNX(path)
        print("✅ OpenCV cargo ONNX. Salidas:", net.getUnconnectedOutLayersNames())
    except Exception as e:
        print("⚠️ OpenCV error:", e)


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", device)
    stages = parse_stages()
    print("Stages:", stages)

    model = MiniNatalyUnifiedV3().to(device)
    print("Parametros:", f"{sum(p.numel() for p in model.parameters()):,}")

    start_stage = 0
    start_epoch = 1
    if os.path.exists(CKPT_PATH):
        ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        start_stage = int(ck.get("stage", 0))
        start_epoch = int(ck.get("epoch_in_stage", 0)) + 1
        print(f"Reanudando en stage {start_stage + 1}, epoch {start_epoch}")

    for si, st in enumerate(stages):
        if si < start_stage:
            continue
        imgsz = st["imgsz"]
        epochs = st["epochs"]
        batch = st["batch"]
        lr = st["lr"]

        if si == start_stage and start_epoch > epochs:
            print("Stage ya completado, pasando al siguiente")
            start_epoch = 1
            continue

        print(f"\n=== STAGE {si + 1}/{len(stages)} | imgsz={imgsz} | epochs={epochs} | batch={batch} | lr={lr} ===")
        train_ds = UnifiedDataset(DATASET_DIRS, "train", imgsz)
        val_ds = UnifiedDataset(DATASET_DIRS, "val", imgsz)
        train_loader = DataLoader(
            train_ds, batch_size=batch, shuffle=True,
            num_workers=(2 if device.type == "cuda" else 0),
            pin_memory=(device.type == "cuda"), collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch, shuffle=False,
            num_workers=(2 if device.type == "cuda" else 0),
            pin_memory=(device.type == "cuda"), collate_fn=collate_fn,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        bce_obj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
        bce_seg = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0], device=device))
        ce_scene = nn.CrossEntropyLoss()

        first_ep = start_epoch if si == start_stage else 1
        t0 = time.time()
        for ep in range(first_ep, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_b = 0
            for x, objs, bxs, segs, scenes, _, _ in train_loader:
                x = x.to(device)
                scenes = scenes.to(device)
                segs = segs.to(device)
                objs = [o.to(device) for o in objs]
                bxs = [b.to(device) for b in bxs]

                optimizer.zero_grad()
                d3, d4, d5, seg_out, scene_out = model(x)
                dets = [d3, d4, d5]
                loss = 0.0
                for k in range(3):
                    det = dets[k]
                    obj_t = objs[k]
                    box_t = bxs[k]
                    g = det.shape[-1]
                    loss_obj = bce_obj(det[:, 0], obj_t)
                    pred_box = torch.sigmoid(det[:, 1:5]).permute(0, 2, 3, 1)
                    pos = obj_t > 0.5
                    if pos.sum() > 0:
                        idx = torch.nonzero(pos, as_tuple=False)
                        gxf = idx[:, 2].float()
                        gyf = idx[:, 1].float()
                        tgt = box_t[pos]
                        tgt_abs = torch.stack([(gxf + tgt[:, 0]) / g, (gyf + tgt[:, 1]) / g, tgt[:, 2], tgt[:, 3]], dim=-1)
                        pr = pred_box[pos]
                        pr_abs = torch.stack([(gxf + pr[:, 0]) / g, (gyf + pr[:, 1]) / g, pr[:, 2], pr[:, 3]], dim=-1)
                        loss_box = giou_loss(pr_abs, tgt_abs)
                    else:
                        loss_box = torch.tensor(0.0, device=device)
                    loss = loss + loss_obj + 3.0 * loss_box
                loss = loss + 1.0 * bce_seg(seg_out[:, 0], segs) + 0.5 * ce_scene(scene_out, scenes)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                ep_loss += float(loss.item())
                n_b += 1
            scheduler.step()
            print(f"[{imgsz}] Epoch {ep}/{epochs} | loss={ep_loss / max(1, n_b):.4f} | t={time.time() - t0:.1f}s")
            torch.save(
                {"stage": si, "epoch_in_stage": ep, "imgsz": imgsz, "model": model.state_dict()},
                CKPT_PATH,
            )

        torch.save(model.state_dict(), PTH_PATH)
        ev = evaluate(model, val_loader, device, imgsz)
        with open(os.path.join(OUT_DIR, f"eval_v3_{imgsz}.json"), "w", encoding="utf-8") as f:
            json.dump(ev, f, indent=2, ensure_ascii=False)
        export_onnx(model, os.path.join(OUT_DIR, f"own_unified_v3_{imgsz}.onnx"), imgsz)
        model.to(device)
        start_epoch = 1

    try:
        if os.path.exists(ZIP_PATH):
            os.remove(ZIP_PATH)
        shutil.make_archive("/content/nataly_v3_resultados", "zip", root_dir=OUT_DIR)
        print("📦 ZIP:", ZIP_PATH)
    except Exception as e:
        print("⚠️ zip error:", e)


if __name__ == "__main__":
    main()
