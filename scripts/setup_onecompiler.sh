#!/usr/bin/env bash
set -e

echo "=== 1. Instalando dependencias de Python ==="
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "=== 2. Verificando entorno (Torch, OpenCV, ONNX, YAML) ==="
python scripts/check_env.py

echo "=== 3. Clonando repositorio oficial de HIT-UAV (solo info y enlaces) ==="
mkdir -p datasets
if [ ! -d "datasets/HIT-UAV-repo" ]; then
  git clone --depth 1 https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git datasets/HIT-UAV-repo || echo "No se pudo clonar HIT-UAV repo"
fi
ls -la datasets/HIT-UAV-repo 2>/dev/null || true
grep -iE "http|drive|zenodo|kaggle|download" datasets/HIT-UAV-repo/README.md 2>/dev/null | head -30 || true

echo "=== 4. Descargando pesos preentrenados YOLOX-Nano (Apache 2.0) ==="
mkdir -p models/pretrained
if [ ! -f "models/pretrained/yolox_nano.pth" ]; then
  curl -L -o models/pretrained/yolox_nano.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth || echo "No se pudo descargar yolox_nano.pth"
fi
ls -lh models/pretrained/ 2>/dev/null || true

echo "=== Preparación terminada ==="
