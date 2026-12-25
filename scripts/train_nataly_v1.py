import os
import sys
import time
import glob
import random
import shutil
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import types

# --- Stubs dependencias opcionales de YOLOX ---
if "cython_bbox" not in sys.modules:
    m = types.ModuleType("cython_bbox")
    def _bbox_overlaps(boxes, query_boxes):
        boxes = np.asarray(boxes, dtype=np.float32)
        query_boxes = np.asarray(query_boxes, dtype=np.float32)
        N, K = boxes.shape[0], query_boxes.shape[0]
        if N == 0 or K == 0:
            return np.zeros((N, K), dtype=np.float32)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        area_q = (query_boxes[:, 2] - query_boxes[:, 0]) * (query_boxes[:, 3] - query_boxes[:, 1])
        ious = np.zeros((N, K), dtype=np.float32)
        for k in range(K):
            xx1 = np.maximum(boxes[:, 0], query_boxes[k, 0])
            yy1 = np.maximum(boxes[:, 1], query_boxes[k, 1])
            xx2 = np.minimum(boxes[:, 2], query_boxes[k, 2])
            yy2 = np.minimum(boxes[:, 3], query_boxes[k, 3])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            ious[:, k] = inter / (area + area_q[k] - inter + 1e-6)
        return ious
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
    class _Logger:
        def info(self, *a, **k): print("[INFO]", *a)
        def warning(self, *a, **k): print("[WARN]", *a)
        def error(self, *a, **k): print("[ERROR]", *a)
    m.logger = _Logger()
    sys.modules["loguru"] = m

YOLOX_REPO = os.path.abspath("yolox_repo")
if YOLOX_REPO not in sys.path:
    sys.path.insert(0, YOLOX_REPO)

from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead  # noqa: E402

MODEL_NAME = os.getenv("MODEL_NAME", "nataly_v1")
PRETRAINED_PATH = os.getenv("PRETRAINED_PATH", "models/pretrained/yolox_nano.pth")
INIT_WEIGHTS = os.getenv("INIT_WEIGHTS", "models/nataly_v1.pth")
DATASET_DIRS = os.getenv("DATASET_DIRS", "datasets/thermal_person,datasets/rgb_person").split(",")

FINETUNE = os.getenv("FINETUNE", "0") == "1"
LR_FINETUNE = float(os.getenv("LR_FINETUNE", "1e-4"))
RGB_SAMPLER_RATIO = float(os.getenv("RGB_SAMPLER_RATIO", "0.65"))

OUT_DIR = os.getenv("CHECKPOINT_DIR", f"models/checkpoints_{MODEL_NAME}")
OUT_ONNX = f"models/{MODEL_NAME}.onnx"
OUT_PTH = f"models/{MODEL_NAME}.pth"
LATEST_CKPT = os.path.join(OUT_DIR, "latest.pth")
REPO_CKPT = "models/checkpoint_latest.pth"

EPOCHS = int(os.getenv("EPOCHS", "160"))
IMGSZ = int(os.getenv("IMGSZ", "640"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "4"))
MAX_TRAIN_MINUTES = float(os.getenv("MAX_TRAIN_MINUTES", "330"))
MAX_GT = 50

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)


def aplicar_clahe_gris(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class SarPersonDataset(Dataset):
    def __init__(self, split, imgsz=640, dataset_dirs=None):
        self.imgsz = imgsz
        self.items = []
        for root in dataset_dirs or []:
            root = root.strip()
            if not root or not os.path.isdir(root):
                continue
            img_dir = os.path.join(root, "images", split)
            lbl_dir = os.path.join(root, "labels", split)
            if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
                continue
            all_imgs = sorted(
                glob.glob(os.path.join(img_dir, "*.jpg"))
                + glob.glob(os.path.join(img_dir, "*.jpeg"))
                + glob.glob(os.path.join(img_dir, "*.png"))
            )
            found = 0
            for img_path in all_imgs:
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
                    is_thermal = "thermal" in root.lower()
                    self.items.append((img_path, boxes, root, is_thermal))
                    found += 1
            dom = "térmico" if "thermal" in root.lower() else "RGB"
            print(f"[DATASET] {root} ({split}): {found} imágenes con personas (dominio={dom})")
        print(f"[DATASET] Total {split}: {len(self.items)} imágenes con personas")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, boxes, root, is_thermal = self.items[idx]
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, (self.imgsz, self.imgsz))

        boxes = [list(b) for b in boxes]

        # Horizontal flip (ayuda en ambos dominios)
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            for b in boxes:
                b[1] = max(0.0, min(float(self.imgsz), self.imgsz - b[1]))

        if is_thermal:
            # Térmico: CLAHE + gris
            if random.random() < 0.85:
                img = aplicar_clahe_gris(img)
        else:
            # RGB: mantener color, ajustes suaves
            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-15, 15)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.3:
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.8, 1.25), 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        img = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        img = img.transpose(2, 0, 1)

        targets = np.array(boxes, dtype=np.float32)
        return torch.from_numpy(img), torch.from_numpy(targets)


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    max_boxes = max([b[1].shape[0] for b in batch] + [1])
    max_boxes = min(max(max_boxes, 1), MAX_GT)
    bs = len(batch)
    targets = torch.full((bs, max_boxes, 5), -1.0, dtype=torch.float32)
    for i, (_, t) in enumerate(batch):
        n = min(t.shape[0], max_boxes)
        if n > 0:
            targets[i, :n, :] = t[:n]
    return imgs, targets


def build_rgb_weighted_sampler(dataset, rgb_ratio=0.65):
    total = len(dataset)
    if total == 0:
        return None
    rgb_idx = [i for i, it in enumerate(dataset.items) if not it[3]]
    th_idx = [i for i, it in enumerate(dataset.items) if it[3]]
    if not rgb_idx or not th_idx:
        print("[SAMPLER] No se puede balancear: falta uno de los dominios")
        return None
    w = [0.0] * total
    w_rgb = rgb_ratio / len(rgb_idx)
    w_th = (1.0 - rgb_ratio) / len(th_idx)
    for i in rgb_idx: w[i] = w_rgb
    for i in th_idx: w[i] = w_th
    print(f"[SAMPLER] RGB={len(rgb_idx)} (ratio={rgb_ratio:.2f}) | Térmico={len(th_idx)} (ratio={1.0-rgb_ratio:.2f})")
    return WeightedRandomSampler(weights=w, num_samples=total, replacement=True)


def build_model():
    backbone = YOLOPAFPN(depth=0.33, width=0.25, in_channels=[256, 512, 1024], act="silu")
    head = YOLOXHead(num_classes=1, width=0.25, strides=[8, 16, 32], in_channels=[256, 512, 1024], act="silu")
    model = YOLOX(backbone, head)

    if os.path.exists(PRETRAINED_PATH):
        print(f"Cargando pesos preentrenados: {PRETRAINED_PATH}")
        ckpt = torch.load(PRETRAINED_PATH, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        filtered = {k: v for k, v in state.items() if not k.startswith("head.cls_preds.")}
        model.load_state_dict(filtered, strict=False)
    else:
        print("No se encontró el peso preentrenado; inicialización aleatoria.")
    return model


def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    print(f"MODELO: {MODEL_NAME} | IMGSZ={IMGSZ} | BATCH={BATCH_SIZE} | EPOCHS={EPOCHS} | MAX_MIN={MAX_TRAIN_MINUTES} | FINETUNE={FINETUNE}")

    train_ds = SarPersonDataset("train", IMGSZ, DATASET_DIRS)
    val_ds = SarPersonDataset("val", IMGSZ, DATASET_DIRS)
    if len(train_ds) == 0:
        print("❌ No hay imágenes de entrenamiento."); return

    sampler = build_rgb_weighted_sampler(train_ds, RGB_SAMPLER_RATIO) if RGB_SAMPLER_RATIO > 0 else None
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=(sampler is None), sampler=sampler, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = build_model().to(device)
    base_lr = LR_FINETUNE if FINETUNE else 1e-3
    print(f"[OPT] LR base: {base_lr}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=5e-4)

    # Fine-tune: cargar pesos iniciales (nataly_v1.pth) y no el optimizer del ckpt
    if FINETUNE and os.path.exists(INIT_WEIGHTS):
        print(f"FINETUNE: cargando pesos iniciales {INIT_WEIGHTS}")
        st = torch.load(INIT_WEIGHTS, map_location="cpu", weights_only=False)
        if isinstance(st, dict) and "model" in st:
            st = st["model"]
        model.load_state_dict(st, strict=False)

    if os.path.exists(REPO_CKPT) and not os.path.exists(LATEST_CKPT):
        os.makedirs(OUT_DIR, exist_ok=True)
        shutil.copy2(REPO_CKPT, LATEST_CKPT)
        print(f"Restaurado checkpoint desde GitHub: {REPO_CKPT}")

    start_epoch = 0
    if os.path.exists(LATEST_CKPT):
        print(f"Reanudando desde: {LATEST_CKPT}")
        ckpt = torch.load(LATEST_CKPT, map_location="cpu", weights_only=False)
        if not FINETUNE:
            model.load_state_dict(ckpt["model"])
            if "optimizer" in ckpt:
                try: optimizer.load_state_dict(ckpt["optimizer"])
                except Exception as e: print("Aviso: no se cargó optimizer:", e)
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Continuando en la época {start_epoch + 1}")

    remaining = max(1, EPOCHS - start_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining)
    print(f"[SCHED] CosineAnnealing T_max={remaining} (LR={base_lr} -> ~0)")

    t_start = time.time()
    time_limit_s = MAX_TRAIN_MINUTES * 60.0

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, (imgs, targets) in enumerate(train_loader):
            if (time.time() - t_start) > time_limit_s:
                print("⏰ Límite de tiempo de sesión alcanzado. Guardando progreso...")
                break

            imgs = imgs.to(device); targets = targets.to(device)
            optimizer.zero_grad()
            outputs = model(imgs, targets)

            if isinstance(outputs, dict):
                loss = outputs.get("total_loss")
            elif isinstance(outputs, (tuple, list)):
                loss = outputs[0]
            else:
                loss = outputs

            if not isinstance(loss, torch.Tensor):
                print(f"⚠️ Loss no es tensor: {type(loss)}"); break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

            if (batch_idx + 1) % 20 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | loss={loss.item():.4f} | t={time.time()-t_start:.1f}s")

        if n_batches > 0:
            scheduler.step()
            print(f"✅ Epoch {epoch+1} terminada | loss promedio={epoch_loss/n_batches:.4f}")
            ckpt_light = {"epoch": epoch, "model": model.state_dict()}
            torch.save(ckpt_light, LATEST_CKPT)
            torch.save(ckpt_light, REPO_CKPT)
            print(f"💾 Checkpoint ligero guardado: {REPO_CKPT}")

        if (time.time() - t_start) > time_limit_s:
            break

    torch.save(model.state_dict(), OUT_PTH)
    print(f"✅ Pesos finales: {OUT_PTH}")

    model.eval()
    dummy = torch.randn(1, 3, IMGSZ, IMGSZ, device=device)
    with torch.no_grad():
        out = model(dummy)
    output_names = ["output"] if not isinstance(out, (list, tuple)) else [f"output_{i}" for i in range(len(out))]

    torch.onnx.export(model, dummy, OUT_ONNX, opset_version=12, input_names=["images"], output_names=output_names)
    print(f"✅ ONNX exportado: {OUT_ONNX}")


if __name__ == "__main__":
    main()
