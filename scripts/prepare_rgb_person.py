import os
import shutil
import zipfile
import urllib.request
from pathlib import Path
import cv2

TRAIN_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip"
VAL_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"

OUT = Path("datasets/rgb_person")
RAW_BASE = Path("datasets/_visdrone_raw")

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


def es_persona_yolo(cls_id: str) -> bool:
    # En VisDrone convertido a YOLO: 0 = pedestrian, 1 = people
    return cls_id in ("0", "1")


def es_persona_raw_visdrone(cat_id: int) -> bool:
    # En VisDrone raw: 1 = pedestrian, 2 = people
    return cat_id in (1, 2)


def leer_etiqueta_personas(img_path: Path, raw_root: Path):
    """Busca etiqueta en labels/ (YOLO) o annotations/ (raw VisDrone) y devuelve lista YOLO '0 cx cy w h'."""
    stem = img_path.stem

    # 1) Formato YOLO: labels/<stem>.txt
    for lbl in raw_root.rglob(f"{stem}.txt"):
        if "labels" in str(lbl.parent).lower():
            lines = lbl.read_text(encoding="utf-8", errors="ignore").splitlines()
            out = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5 and es_persona_yolo(parts[0]):
                    out.append("0 " + " ".join(parts[1:5]))
            if out:
                return out

    # 2) Formato RAW VisDrone: annotations/<stem>.txt -> left,top,width,height,score,category,...
    img = cv2.imread(str(img_path))
    if img is None:
        return []
    h_img, w_img = img.shape[:2]

    for ann in raw_root.rglob(f"{stem}.txt"):
        if "annotations" in str(ann.parent).lower():
            lines = ann.read_text(encoding="utf-8", errors="ignore").splitlines()
            out = []
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 8:
                    continue
                try:
                    left = float(parts[0])
                    top = float(parts[1])
                    bw = float(parts[2])
                    bh = float(parts[3])
                    cat = int(float(parts[5]))
                except ValueError:
                    continue
                if not es_persona_raw_visdrone(cat):
                    continue
                if bw <= 0 or bh <= 0:
                    continue
                cx = (left + bw / 2.0) / w_img
                cy = (top + bh / 2.0) / h_img
                nw = bw / w_img
                nh = bh / h_img
                cx = min(max(cx, 0.0), 1.0)
                cy = min(max(cy, 0.0), 1.0)
                nw = min(max(nw, 0.0), 1.0)
                nh = min(max(nh, 0.0), 1.0)
                out.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            if out:
                return out

    return []


def main():
    if OUT.exists():
        shutil.rmtree(OUT)

    descargar_y_extraer(TRAIN_URL, "visdrone_train.zip")
    descargar_y_extraer(VAL_URL, "visdrone_val.zip")

    print("Buscando imágenes VisDrone...")
    all_imgs = sorted(
        list(RAW_BASE.rglob("*.jpg"))
        + list(RAW_BASE.rglob("*.jpeg"))
        + list(RAW_BASE.rglob("*.png"))
    )
    print(f"Total imágenes VisDrone encontradas: {len(all_imgs)}")

    pares = []
    for img_path in all_imgs:
        person_lines = leer_etiqueta_personas(img_path, RAW_BASE)
        if person_lines:
            pares.append((img_path, person_lines))
        if len(pares) >= (MAX_TRAIN_RGB + MAX_VAL_RGB):
            break

    print(f"[RGB VisDrone] Imágenes con personas encontradas: {len(pares)}")

    if not pares:
        print("❌ No se encontraron imágenes con personas en VisDrone")
        return

    pares.sort(key=lambda x: x[0].stem)
    train_pares = pares[:MAX_TRAIN_RGB]
    val_pares = pares[MAX_TRAIN_RGB:MAX_TRAIN_RGB + MAX_VAL_RGB]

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

    shutil.rmtree(RAW_BASE, ignore_errors=True)


if __name__ == "__main__":
    main()
