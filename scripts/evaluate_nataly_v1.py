import os
import sys
import json
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import types

# --- Stubs necesarios para importar YOLOX ---
if "cython_bbox" not in sys.modules:
    m = types.ModuleType("cython_bbox")
    def _bbox_overlaps(boxes, query_boxes):
        return np.zeros((len(boxes), len(query_boxes)), dtype=np.float32)
    m.bbox_overlaps = _bbox_overlaps
    sys.modules["cython_bbox"] = m

if "pycocotools" not in sys.modules:
    pkg = types.ModuleType("pycocotools")
    coco_mod = types.ModuleType("pycocotools.coco")
    coco_mod.COCO = object
    pkg.coco = coco_mod
    sys.modules["pycocotools"] = pkg
    sys.modules["pycocotools.coco"] = coco_mod

try:
    import loguru  # noqa
except ImportError:
    m = types.ModuleType("loguru")
    class _L:
        def info(self, *a, **k): print("[INFO]", *a)
        def warning(self, *a, **k): print("[WARN]", *a)
        def error(self, *a, **k): print("[ERROR]", *a)
    m.logger = _L()
    sys.modules["loguru"] = m

YOLOX_REPO = os.path.abspath("yolox_repo")
if YOLOX_REPO not in sys.path:
    sys.path.insert(0, YOLOX_REPO)

from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead  # noqa: E402

MODEL_PTH = os.getenv("MODEL_PTH", "models/nataly_v1.pth")
IMGSZ = int(os.getenv("IMGSZ", "416"))
CONF_THRESH = float(os.getenv("CONF_THRESH", "0.25"))
IOU_THRESH = float(os.getenv("IOU_THRESH", "0.5"))
OUT_DIR = "eval_output"

os.makedirs(os.path.join(OUT_DIR, "samples_thermal"), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "samples_rgb"), exist_ok=True)


class EvalDataset(Dataset):
    def __init__(self, root, split="val", imgsz=416):
        self.imgsz = imgsz
        self.items = []
        img_dir = os.path.join(root, "images", split)
        lbl_dir = os.path.join(root, "labels", split)
        if not os.path.isdir(img_dir):
            print(f"[AVISO] No existe {img_dir}")
            return
        for img_path in sorted(
            glob.glob(os.path.join(img_dir, "*.jpg"))
            + glob.glob(os.path.join(img_dir, "*.jpeg"))
            + glob.glob(os.path.join(img_dir, "*.png"))
        ):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            if not os.path.exists(lbl_path):
                continue
            boxes = []
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5 and parts[0] == "0":
                        cx, cy, w, h = map(float, parts[1:5])
                        boxes.append([0.0, cx * imgsz, cy * imgsz, w * imgsz, h * imgsz])
            if boxes:
                self.items.append((img_path, np.array(boxes, dtype=np.float32)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, boxes = self.items[idx]
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, (self.imgsz, self.imgsz))
        img_f = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_f = (img_f - mean) / std
        img_f = img_f.transpose(2, 0, 1)
        return torch.from_numpy(img_f), boxes, img_path


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    boxes = [b[1] for b in batch]
    paths = [b[2] for b in batch]
    return imgs, boxes, paths


def build_model():
    backbone = YOLOPAFPN(depth=0.33, width=0.25, in_channels=[256, 512, 1024], act="silu")
    head = YOLOXHead(num_classes=1, width=0.25, strides=[8, 16, 32], in_channels=[256, 512, 1024], act="silu")
    model = YOLOX(backbone, head)
    state = torch.load(MODEL_PTH, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def iou_xywh_matrix(boxes1, boxes2):
    # boxes: [N, 4] x,y,w,h (像素)
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    b1_x1 = boxes1[:, 0:1] - boxes1[:, 2:3] / 2.0
    b1_y1 = boxes1[:, 1:2] - boxes1[:, 3:4] / 2.0
    b1_x2 = boxes1[:, 0:1] + boxes1[:, 2:3] / 2.0
    b1_y2 = boxes1[:, 1:2] + boxes1[:, 3:4] / 2.0

    b2_x1 = boxes2[:, 0:1] - boxes2[:, 2:3] / 2.0
    b2_y1 = boxes2[:, 1:2] - boxes2[:, 3:4] / 2.0
    b2_x2 = boxes2[:, 0:1] + boxes2[:, 2:3] / 2.0
    b2_y2 = boxes2[:, 1:2] + boxes2[:, 3:4] / 2.0

    inter_x1 = np.maximum(b1_x1, b2_x1.T)
    inter_y1 = np.maximum(b1_y1, b2_y1.T)
    inter_x2 = np.minimum(b1_x2, b2_x2.T)
    inter_y2 = np.minimum(b1_y2, b2_y2.T)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area1 = boxes1[:, 2] * boxes1[:, 3]
    area2 = boxes2[:, 2] * boxes2[:, 3]
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-6)


def nms_xywh(boxes, scores, iou_thresh=0.45):
    if len(boxes) == 0:
        return []
    idxs = scores.argsort()[::-1]
    keep = []
    while len(idxs) > 0:
        i = idxs[0]
        keep.append(i)
        if len(idxs) == 1:
            break
        ious = iou_xywh_matrix(boxes[i:i+1], boxes[idxs[1:]])[0]
        idxs = idxs[1:][ious < iou_thresh]
    return keep


def decode_yolox_output(out, num_classes=1):
    # out: [B, N, 5+C] -> cx, cy, w, h, obj, cls...
    if isinstance(out, (list, tuple)):
        out = out[0]
    if isinstance(out, dict):
        # por si acaso devuelve dict
        for k in ("output", "pred", "predictions"):
            if k in out:
                out = out[k]
                break
    out = out.detach().cpu().numpy()
    if out.ndim == 3:
        b, n, c = out.shape
        cx, cy, w, h = out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]
        obj = out[:, :, 4]
        cls = out[:, :, 5:5+num_classes]
        cls_conf = np.max(cls, axis=2)
        conf = obj * cls_conf
        boxes = np.stack([cx, cy, w, h], axis=-1)  # [B, N, 4]
        return boxes, conf
    raise RuntimeError(f"Forma inesperada de salida: {out.shape}")


def compute_metrics(all_gt, all_preds, iou_thresh=0.5):
    """Calcula Precision, Recall, F1 y AP@0.5 aproximado."""
    tp = 0
    fp = 0
    fn = 0
    total_gt = 0
    # Para AP: guardar (score, is_tp)
    scores_labels = []

    for gt, preds in zip(all_gt, all_preds):
        total_gt += len(gt)
        if len(preds) == 0:
            fn += len(gt)
            continue
        pred_boxes = preds[:, :4]
        pred_scores = preds[:, 4]
        matched_gt = set()
        for i in np.argsort(pred_scores)[::-1]:
            box = pred_boxes[i:i+1]
            ious = iou_xywh_matrix(box, gt)[0] if len(gt) > 0 else []
            best_iou = -1.0
            best_j = -1
            for j, iou in enumerate(ious):
                if j in matched_gt:
                    continue
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= iou_thresh and best_j >= 0:
                tp += 1
                matched_gt.add(best_j)
                scores_labels.append((float(pred_scores[i]), 1))
            else:
                fp += 1
                scores_labels.append((float(pred_scores[i]), 0))
        fn += (len(gt) - len(matched_gt))

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    # AP@0.5 simple (todos los puntos)
    ap = 0.0
    if total_gt > 0 and len(scores_labels) > 0:
        scores_labels.sort(key=lambda x: x[0], reverse=True)
        tps = np.cumsum([s[1] for s in scores_labels])
        fps = np.cumsum([1 - s[1] for s in scores_labels])
        precisions = tps / (tps + fps + 1e-9)
        recalls = tps / (total_gt + 1e-9)
        # integral por intervalos
        prev_rec = 0.0
        for rec, prec in zip(recalls, precisions):
            ap += (rec - prev_rec) * prec
            prev_rec = rec
        ap = float(np.clip(ap, 0.0, 1.0))

    return {
        "gt": int(total_gt),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "ap50": round(float(ap), 4),
    }


def evaluar_dominio(model, root, split="val", save_samples=8, prefix="samples"):
    ds = EvalDataset(root, split=split, imgsz=IMGSZ)
    print(f"\n=== Evaluando {root} ({split}): {len(ds)} imágenes ===")
    if len(ds) == 0:
        return {}

    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_fn)
    all_gt = []
    all_preds = []
    saved = 0

    with torch.no_grad():
        for imgs, gts, paths in loader:
            outputs = model(imgs)
            boxes_batch, conf_batch = decode_yolox_output(outputs)

            for b in range(len(paths)):
                gt = gts[b][:, 1:5]  # cx,cy,w,h en pixeles
                boxes = boxes_batch[b]
                confs = conf_batch[b]

                mask = confs >= CONF_THRESH
                boxes = boxes[mask]
                confs = confs[mask]

                if len(boxes) > 0:
                    keep = nms_xywh(boxes, confs, iou_thresh=0.45)
                    boxes = boxes[keep]
                    confs = confs[keep]
                    preds = np.concatenate([boxes, confs[:, None]], axis=1)
                else:
                    preds = np.zeros((0, 5), dtype=np.float32)

                all_gt.append(gt)
                all_preds.append(preds)

                # Guardar algunas muestras visuales
                if saved < save_samples:
                    img_vis = cv2.imread(paths[b])
                    if img_vis is None:
                        img_vis = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
                    else:
                        img_vis = cv2.resize(img_vis, (IMGSZ, IMGSZ))
                    for g in gt:
                        x1 = int(g[0] - g[2] / 2); y1 = int(g[1] - g[3] / 2)
                        x2 = int(g[0] + g[2] / 2); y2 = int(g[1] + g[3] / 2)
                        cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)  # GT verde
                    for p in preds:
                        x1 = int(p[0] - p[2] / 2); y1 = int(p[1] - p[3] / 2)
                        x2 = int(p[0] + p[2] / 2); y2 = int(p[1] + p[3] / 2)
                        cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Pred rojo
                        cv2.putText(img_vis, f"{p[4]:.2f}", (x1, max(12, y1 - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                    out_name = os.path.join(OUT_DIR, f"{prefix}_{os.path.basename(paths[b])}")
                    cv2.imwrite(out_name, img_vis)
                    saved += 1

    metrics = compute_metrics(all_gt, all_preds, iou_thresh=IOU_THRESH)
    print(f"Resultados {root}: {metrics}")
    return metrics


def main():
    print(f"Cargando modelo: {MODEL_PTH} | IMGSZ={IMGSZ} | CONF_THRESH={CONF_THRESH}")
    model = build_model()

    res_thermal = evaluar_dominio(model, "datasets/thermal_person", "val", save_samples=8, prefix="thermal")
    res_rgb = evaluar_dominio(model, "datasets/rgb_person", "val", save_samples=8, prefix="rgb")

    report = {
        "model": MODEL_PTH,
        "imgsz": IMGSZ,
        "conf_threshold": CONF_THRESH,
        "iou_threshold": IOU_THRESH,
        "thermal_val": res_thermal,
        "rgb_val": res_rgb,
    }

    with open(os.path.join(OUT_DIR, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = f"""# Informe de Evaluación — nataly_v1

- **Modelo:** `{MODEL_PTH}`
- **Tamaño de entrada:** `{IMGSZ}x{IMGSZ}`
- **Umbral de confianza:** `{CONF_THRESH}`
- **Umbral de IoU:** `{IOU_THRESH}`

## Resultados en validación

| Dominio | Imágenes GT | Cajas GT | TP | FP | FN | Precision | Recall | F1 | AP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Térmico (HIT-UAV)** | {len(EvalDataset('datasets/thermal_person', 'val', IMGSZ))} | {res_thermal.get('gt',0)} | {res_thermal.get('tp',0)} | {res_thermal.get('fp',0)} | {res_thermal.get('fn',0)} | {res_thermal.get('precision',0)} | {res_thermal.get('recall',0)} | {res_thermal.get('f1',0)} | {res_thermal.get('ap50',0)} |
| **RGB aéreo (VisDrone)** | {len(EvalDataset('datasets/rgb_person', 'val', IMGSZ))} | {res_rgb.get('gt',0)} | {res_rgb.get('tp',0)} | {res_rgb.get('fp',0)} | {res_rgb.get('fn',0)} | {res_rgb.get('precision',0)} | {res_rgb.get('recall',0)} | {res_rgb.get('f1',0)} | {res_rgb.get('ap50',0)} |

Las imágenes de muestra están en `eval_output/samples_thermal/` (verde = GT, rojo = predicción) y `eval_output/samples_rgb/`.
"""

    with open(os.path.join(OUT_DIR, "evaluation_report.md"), "w", encoding="utf-8") as f:
        f.write(md)

    print("\n✅ Informe guardado en eval_output/evaluation_report.md y .json")


if __name__ == "__main__":
    main()
