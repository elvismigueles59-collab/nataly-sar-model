import os
import shutil
from pathlib import Path
from collections import defaultdict

BASE = Path("datasets/HIT-UAV-repo")
OUT = Path("datasets/thermal_person")

# 1. Indexar imágenes disponibles (preferimos las NO rotadas)
imgs_by_stem = defaultdict(list)
for p in BASE.rglob("*"):
    if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
        imgs_by_stem[p.stem].append(p)

def elegir_imagen(candidatas):
    for c in candidatas:
        s = str(c).lower()
        if "rotate" not in s and "normal" in s:
            return c
    for c in candidatas:
        s = str(c).lower()
        if "rotate" not in s:
            return c
    return candidatas[0]

# 2. Buscar etiquetas .txt de yolo_labels
labels_root = BASE / "yolo_labels"
label_files = list(labels_root.rglob("*.txt"))
print(f"Etiquetas .txt encontradas: {len(label_files)}")

# 3. Emparejar imagen y etiqueta
pares = []
for lf in label_files:
    stem = lf.stem
    if stem not in imgs_by_stem:
        continue
    img_path = elegir_imagen(imgs_by_stem[stem])
    split = "val" if "val" in str(lf).lower() else ("train" if "train" in str(lf).lower() else None)
    pares.append((img_path, lf, split))

print(f"Pares imagen-etiqueta encontrados: {len(pares)}")

# Si no hay carpeta train explícita, dividimos 80/20
if not any(s == "train" for _, _, s in pares):
    pares.sort(key=lambda x: x[0].stem)
    n_train = int(len(pares) * 0.8)
    pares = [(ip, lf, "train" if i < n_train else "val") for i, (ip, lf, _) in enumerate(pares)]

# 4. Crear carpetas de salida
for split in ("train", "val"):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

stats = defaultdict(lambda: {"total": 0, "con_persona": 0, "cajas_persona": 0})

for img_path, lf, split in pares:
    if split not in ("train", "val"):
        continue
    lines = lf.read_text(encoding="utf-8", errors="ignore").splitlines()
    person_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5 and parts[0] == "0":
            person_lines.append("0 " + " ".join(parts[1:5]))

    stats[split]["total"] += 1
    if person_lines:
        stats[split]["con_persona"] += 1
        stats[split]["cajas_persona"] += len(person_lines)

    out_stem = f"{split}_{img_path.stem}"
    dst_img = OUT / "images" / split / f"{out_stem}{img_path.suffix.lower()}"
    dst_lbl = OUT / "labels" / split / f"{out_stem}.txt"
    if not dst_img.exists():
        shutil.copy2(img_path, dst_img)
    dst_lbl.write_text("\n".join(person_lines) + ("\n" if person_lines else ""), encoding="utf-8")

yaml_path = OUT / "data.yaml"
yaml_path.write_text(f"""path: {OUT.resolve()}
train: images/train
val: images/val
names:
  0: person
""", encoding="utf-8")

print("\n=== RESUMEN DATASET TÉRMICO REAL (SOLO PERSONAS) ===")
for split in ("train", "val"):
    st = stats[split]
    print(f"{split}: total={st['total']} | con_persona={st['con_persona']} | cajas_persona={st['cajas_persona']}")
print("data.yaml creado en:", yaml_path)
print("images/train:", len(list((OUT/'images'/'train').glob('*'))))
print("images/val:  ", len(list((OUT/'images'/'val').glob('*'))))
