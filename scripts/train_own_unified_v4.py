import os
import sys
import time
import json
import random
import shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from src.networks.mininataly_unified_v3 import MiniNatalyUnifiedV3
from train_own_unified_v3 import (
    UnifiedDataset, collate_fn, giou_loss,
    decode_batch, metrics_det, metrics_seg, export_onnx, evaluate,
)

IMGSZ = 512
EPOCHS = int(os.getenv("EPOCHS", "30"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
LR = float(os.getenv("LR", "3e-4"))
DATASET_DIRS = os.getenv(
    "DATASET_DIRS",
    "datasets/thermal_person,datasets/rgb_person,datasets/thermal_short,datasets/rgb_short",
).split(",")
INIT_WEIGHTS = os.getenv("INIT_WEIGHTS", "models/own_model/own_unified_v3.pth")
OUT_DIR = "models/own_model"
PTH_PATH = os.path.join(OUT_DIR, "own_unified_v4.pth")
ONNX_PATH = os.path.join(OUT_DIR, "own_unified_v4.onnx")
CKPT_PATH = os.path.join(OUT_DIR, "own_unified_v4_ckpt.pth")
ZIP_PATH = "/content/nataly_v4_resultados.zip"
os.makedirs(OUT_DIR, exist_ok=True)


def build_balanced_sampler(dataset):
    domains = [it[2] for it in dataset.items]
    counts = Counter(domains)
    n_dom = max(1, len(counts))
    total = len(domains)
    per_dom = total / n_dom
    weights = [per_dom / counts[d] for d in domains]
    print(f"[SAMPLER] Dominios: {dict(counts)}")
    return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def main():
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", device)
    print(f"v4 | IMGSZ={IMGSZ} | BATCH={BATCH_SIZE} | EPOCHS={EPOCHS} | LR={LR}")
    print("DATASET_DIRS:", DATASET_DIRS)

    train_ds = UnifiedDataset(DATASET_DIRS, "train", IMGSZ)
    val_ds = UnifiedDataset(DATASET_DIRS, "val", IMGSZ)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    sampler = build_balanced_sampler(train_ds)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=2, pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    model = MiniNatalyUnifiedV3(num_scene_classes=4).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    if os.path.exists(INIT_WEIGHTS):
        print(f"Cargando v3 como inicio: {INIT_WEIGHTS}")
        state = torch.load(INIT_WEIGHTS, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=False)
        print("✅ Peso v3 cargado")

    start_epoch = 1
    if os.path.exists(CKPT_PATH):
        print(f"Reanudando v4 desde: {CKPT_PATH}")
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0) + 1

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    remaining = max(1, EPOCHS - start_epoch + 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining)

    bce_obj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
    bce_seg = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0], device=device))
    ce_scene = nn.CrossEntropyLoss()

    t0 = time.time()
    for ep in range(start_epoch, EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        nb = 0
        for x, objs, bxs, segs, scenes, _, _ in train_loader:
            x = x.to(device); scenes = scenes.to(device); segs = segs.to(device)
            objs = [o.to(device) for o in objs]
            bxs = [b.to(device) for b in bxs]
            optimizer.zero_grad()
            d3, d4, d5, seg_out, scene_out = model(x)
            dets = [d3, d4, d5]
            loss = 0.0
            for k in range(3):
                det = dets[k]; obj_t = objs[k]; box_t = bxs[k]
                g = det.shape[-1]
                loss_obj = bce_obj(det[:, 0], obj_t)
                pred_box = torch.sigmoid(det[:, 1:5]).permute(0, 2, 3, 1)
                pos = obj_t > 0.5
                if pos.sum() > 0:
                    idx = torch.nonzero(pos, as_tuple=False)
                    gxf = idx[:, 2].float(); gyf = idx[:, 1].float()
                    tgt = box_t[pos]
                    tgt_abs = torch.stack(
                        [(gxf + tgt[:, 0]) / g, (gyf + tgt[:, 1]) / g, tgt[:, 2], tgt[:, 3]],
                        dim=-1,
                    )
                    pr = pred_box[pos]
                    pr_abs = torch.stack(
                        [(gxf + pr[:, 0]) / g, (gyf + pr[:, 1]) / g, pr[:, 2], pr[:, 3]],
                        dim=-1,
                    )
                    loss_box = giou_loss(pr_abs, tgt_abs)
                else:
                    loss_box = torch.tensor(0.0, device=device)
                loss = loss + loss_obj + 3.0 * loss_box
            loss = loss + 1.0 * bce_seg(seg_out[:, 0], segs) + 0.5 * ce_scene(scene_out, scenes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            ep_loss += float(loss.item())
            nb += 1
        scheduler.step()
        print(f"[v4] Epoch {ep}/{EPOCHS} | loss={ep_loss/max(1,nb):.4f} | t={time.time()-t0:.1f}s")
        torch.save({"epoch": ep, "model": model.state_dict()}, CKPT_PATH)

    torch.save(model.state_dict(), PTH_PATH)
    print("✅ Pesos v4:", PTH_PATH)

    evaluate(model, val_loader, device, IMGSZ)
    export_onnx(model, ONNX_PATH, IMGSZ)

    try:
        if os.path.exists(ZIP_PATH):
            os.remove(ZIP_PATH)
        shutil.make_archive("/content/nataly_v4_resultados", "zip", root_dir=OUT_DIR)
        print("📦 ZIP listo:", ZIP_PATH)
    except Exception as e:
        print("⚠️ zip:", e)


if __name__ == "__main__":
    main()
