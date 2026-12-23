#!/usr/bin/env bash
set -e

echo "=== 1. Instalando dependencias de Python ==="
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -q loguru psutil thop tabulate

echo "=== 2. Verificando entorno ==="
python scripts/check_env.py

echo "=== 3. Clonando YOLOX (Apache 2.0) ==="
if [ ! -d "yolox_repo" ]; then
  git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git yolox_repo
fi

echo "=== 4. Clonando repositorio HIT-UAV ==="
mkdir -p datasets
if [ ! -d "datasets/HIT-UAV-repo" ]; then
  git clone --depth 1 https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset.git datasets/HIT-UAV-repo || echo "No se pudo clonar HIT-UAV repo"
fi

echo "=== 5. Descargando pesos preentrenados YOLOX-Nano ==="
mkdir -p models/pretrained
if [ ! -f "models/pretrained/yolox_nano.pth" ]; then
  curl -L -o models/pretrained/yolox_nano.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth || echo "No se pudo descargar yolox_nano.pth"
fi

echo "=== Preparación terminada ==="
