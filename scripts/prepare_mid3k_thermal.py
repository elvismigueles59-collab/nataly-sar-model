import os
import shutil
import random
from pathlib import Path

REPO_URL = "https://github.com/kennedyk1/MID-3K-thermal.git"
REPO_DIR = Path("datasets/MID-3K-thermal")
OUT = Path("datasets/thermal_short")

if not REPO_DIR.exists():
    print("Clonando MID-3K-thermal...")
    os.system(f"git clone --depth 1 {REPO_URL} {REPO_DIR}")

# Buscar imágenes (preferir 'thermal', si no hay, usar todas)
all_imgs = (
    list(REPO_DIR.rglob("*.png"))
    + list(REPO_DIR.rglob("*.jpg"))
    + list(REPO_DIR.rglob("*.jpeg"))
)
thermal_imgs = [p for p in all_imgs if "thermal" in str(p).lower()]
imgs = thermal_imgs if thermal_imgs else all_imgs
print(f"Imagenes totales: {len(all_imgs)} | termicas: {len(imgs)}")

# Localizar etiquetas por stem
lbl_map = {}
for lf in REPO_DIR.rglob("*.txt"):
    if "label" in str(lf).lower() or "ann" in str(lf).lower():
        lbl_map[lf.stem] = lf
print(f"Etiquetas .txt: {len(lbl_map)}")

pares = []
for img_path in imgs:
    lf = lbl_map.get(img_path.stem)
    if lf is None:
        continue
    lines = lf.read_text(encoding="utf-8", errors="ignore").splitlines()
    person = [l for l in lines if l.strip().startswith("0 ")]
    if person:
        pares.append((img_path, person))

print(f"[MID-3K] Imagenes con persona: {len(pares)}")
if not pares:
    print("❌ No se encontraron personas. Revisar estructura del repo.")
    raise SystemExit(1)

random.seed(42)
random.shuffle(pares)
n_train = int(len(pares) * 0.8)
train_p, val_p = pares[:n_train], pares[n_train:]

for split, subset in [("train", train_p), ("val", val_p)]:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    for img_path, person in subset:
        dst_img = OUT / "images" / split / f"mid3k_{img_path.stem}{img_path.suffix.lower()}"
        dst_lbl = OUT / "labels" / split / f"mid3k_{img_path.stem}.txt"
        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text("\n".join(person) + "\n", encoding="utf-8")

print(f"✅ thermal_short listo: train={len(train_p)}, val={len(val_p)}")
