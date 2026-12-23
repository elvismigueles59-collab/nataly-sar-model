import os
import shutil
import zipfile
import urllib.request
from pathlib import Path

ZIP_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
ZIP_PATH = "coco128.zip"
RAW_DIR = Path("datasets/coco128_raw")
OUT = Path("datasets/rgb_person")


def descargar():
    if not os.path.exists(ZIP_PATH):
        print("Descargando coco128.zip (RGB real, ~7 MB)...")
        urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
    if not RAW_DIR.exists():
        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall("datasets")
        if Path("datasets/coco128").exists():
            return Path("datasets/coco128")
    return RAW_DIR


def main():
    raw = descargar()
    img_dir = raw / "images" / "train2017"
    lbl_dir = raw / "labels" / "train2017"

    if not img_dir.exists() or not lbl_dir.exists():
        print("❌ No se encontraron images/train2017 o labels/train2017 en coco128")
        return

    imgs = sorted(
        list(img_dir.glob("*.jpg"))
        + list(img_dir.glob("*.jpeg"))
        + list(img_dir.glob("*.png"))
    )
    pares = []
    for img_path in imgs:
        stem = img_path.stem
        lbl_path = lbl_dir / f"{stem}.txt"
        if not lbl_path.exists():
            continue
        lines = lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        person_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5 and parts[0] == "0":
                person_lines.append("0 " + " ".join(parts[1:5]))
        if person_lines:
            pares.append((img_path, person_lines))

    print(f"[RGB] Imágenes reales con personas encontradas: {len(pares)}")
    if not pares:
        print("❌ No hay imágenes con clase persona en coco128")
        return

    pares.sort(key=lambda x: x[0].stem)
    n_train = max(1, int(len(pares) * 0.8))

    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    for i, (img_path, person_lines) in enumerate(pares):
        split = "train" if i < n_train else "val"
        out_stem = f"rgb_{split}_{img_path.stem}"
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
    print(f"✅ Dataset RGB real listo: train={n_train}, val={len(pares)-n_train}")


if __name__ == "__main__":
    main()
