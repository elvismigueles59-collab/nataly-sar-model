import os
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

LABELS_ZIP = "coco2017labels.zip"
COCO_LABELS = Path("datasets/coco/labels")
OUT = Path("datasets/rgb_short")

MAX_TRAIN = int(os.getenv("MAX_TRAIN_COCO", "2000"))
MAX_VAL = int(os.getenv("MAX_VAL_COCO", "400"))

if not COCO_LABELS.exists():
    print("Descargando etiquetas COCO (~49 MB)...")
    urllib.request.urlretrieve(
        "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip",
        LABELS_ZIP,
    )
    os.system(f"unzip -q {LABELS_ZIP} -d datasets")
    os.remove(LABELS_ZIP)

def find_person_ids(label_dir, limit):
    ids = []
    for lbl in sorted(Path(label_dir).glob("*.txt")):
        with open(lbl, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("0 "):
                    ids.append(lbl.stem)
                    break
        if len(ids) >= limit:
            break
    return ids

def download(img_id, split_name, target_dir):
    url = f"http://images.cocodataset.org/{split_name}/{img_id}.jpg"
    dest = Path(target_dir) / f"{img_id}.jpg"
    if dest.exists():
        return True
    try:
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception:
        return False

def process(split, label_dir, limit, split_name):
    ids = find_person_ids(label_dir, limit)
    print(f"[{split}] ids con persona: {len(ids)}")
    img_dir = OUT / "images" / split
    lbl_dir = OUT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=16) as ex:
        list(tqdm(ex.map(lambda i: download(i, split_name, img_dir), ids), total=len(ids)))

    n = 0
    for img_id in ids:
        src_lbl = Path(label_dir) / f"{img_id}.txt"
        dst_img = img_dir / f"coco_{img_id}.jpg"
        dst_lbl = lbl_dir / f"coco_{img_id}.txt"
        if not (img_dir / f"{img_id}.jpg").exists():
            continue
        lines = src_lbl.read_text(encoding="utf-8", errors="ignore").splitlines()
        person = [l for l in lines if l.strip().startswith("0 ")]
        if not person:
            continue
        # Renombrar la imagen al prefijo coco_
        (img_dir / f"{img_id}.jpg").rename(dst_img)
        dst_lbl.write_text("\n".join(person) + "\n", encoding="utf-8")
        n += 1
    print(f"✅ rgb_short/{split}: {n} imagenes")

process("train", COCO_LABELS / "train2017", MAX_TRAIN, "train2017")
process("val",   COCO_LABELS / "val2017",   MAX_VAL,   "val2017")
