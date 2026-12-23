import os
import shutil
import zipfile
import urllib.request
from pathlib import Path

# VisDrone2019-DET (formato YOLO, imágenes aéreas reales de dron)
TRAIN_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip"
VAL_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"

OUT = Path("datasets/rgb_person")
RAW_BASE = Path("datasets/_visdrone_raw")

# Objetivo: ~50/50 con las 1165 térmicas de HIT-UAV
MAX_TRAIN_RGB = int(os.getenv("MAX_TRAIN_RGB", "1165"))
MAX_VAL_RGB = int(os.getenv("MAX_VAL_RGB", "200"))


def descargar_y_extraer(url: str, zip_name: str):
    zip_path = Path(zip_name)
    if not zip_path.exists():
        print(f"Descargando {zip_name}...")
        urllib.request.urlretrieve(url, zip_path)
    RAW_BASE.mkdir(parents=True, exist_ok=True)
    print(f"Extrayendo {zip_name}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(RAW_BASE)
    zip_path.unlink(missing_ok=True)
    return RAW_BASE


def es_persona(cls_id: str) -> bool:
    # En VisDrone: 0 = pedestrian, 1 = people
    return cls_id in ("0", "1")


def recolectar_pares(raw_root: Path):
    pares = []
    img_dirs = [p for p in raw_root.rglob("images") if p.is_dir()]
    lbl_dirs = [p for p in raw_root.rglob("labels") if p.is_dir()]
    if not img_dirs or not lbl_dirs:
        print(f"[AVISO] No se encontraron images/labels en {raw_root}")
        return pares

    for img_dir in img_dirs:
        # Buscar carpeta labels correspondiente o global
        imgs = sorted(
            list(img_dir.rglob("*.jpg"))
            + list(img_dir.rglob("*.jpeg"))
            + list(img_dir.rglob("*.png"))
        )
        # Índice de etiquetas por stem
        label_map = {}
        for ld in lbl_dirs:
            for lf in ld.rglob("*.txt"):
                label_map[lf.stem] = lf

        for img_path in imgs:
            lf = label_map.get(img_path.stem)
            if lf is None:
                continue
            lines = lf.read_text(encoding="utf-8", errors="ignore").splitlines()
            person_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5 and es_persona(parts[0]):
                    person_lines.append("0 " + " ".join(parts[1:5]))
            if person_lines:
                pares.append((img_path, person_lines))
    return pares


def main():
    if OUT.exists():
        shutil.rmtree(OUT)

    descargar_y_extraer(TRAIN_URL, "visdrone_train.zip")
    descargar_y_extraer(VAL_URL, "visdrone_val.zip")

    pares = recolectar_pares(RAW_BASE)
    print(f"[RGB VisDrone] Imágenes reales con personas encontradas: {len(pares)}")

    if not pares:
        print("❌ No se encontraron imágenes con personas en VisDrone")
        return

    # Orden determinista y mezcla de stems train/val para no sesgar el split
    pares.sort(key=lambda x: x[0].stem)

    n_train = min(len(pares), MAX_TRAIN_RGB)
    train_pares = pares[:n_train]
    val_pares = pares[n_train:n_train + MAX_VAL_RGB]

    if not val_pares:
        n_val = max(1, int(len(train_pares) * 0.15))
        val_pares = train_pares[-n_val:]
        train_pares = train_pares[:-n_val]

    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split, lista in (("train", train_pares), ("val", val_pares)):
        for img_path, person_lines in lista:
            out_stem = f"visdrone_{split}_{img_path.stem}"
            dst_img = OUT / "images" / split / f"{out_stem}{img_path.suffix.lower()}"
            dst_lbl = OUT / "labels" / split / f"{out_stem}.txt"
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)
            dst_lbl.write_text("\n".join(person_lines) + "\n", encoding="utf-8")

    yaml_path = OUT / "data.yaml"
    yaml_path.write_text(
        f"""path: {OUT.resolve()}
train: images/train
val: images/val
names:
  0: person
""",
        encoding="utf-8",
    )
    print(f"✅ Dataset RGB aéreo VisDrone listo: train={len(train_pares)}, val={len(val_pares)}")

    # Limpieza de archivos crudos para ahorrar disco en el runner
    shutil.rmtree(RAW_BASE, ignore_errors=True)


if __name__ == "__main__":
    main()
