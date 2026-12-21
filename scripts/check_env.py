"""Verifica que el entorno de entrenamiento tenga lo necesario."""
import sys

print("Python:", sys.version)

try:
    import torch
    print("Torch:", torch.__version__, "| CPU threads:", torch.get_num_threads())
except Exception as e:
    print("Error importando torch:", e)

try:
    import torchvision
    print("Torchvision:", torchvision.__version__)
except Exception as e:
    print("Error importando torchvision:", e)

try:
    import cv2
    print("OpenCV:", cv2.__version__)
except Exception as e:
    print("Error importando cv2:", e)

try:
    import onnx
    print("ONNX:", onnx.__version__)
except Exception as e:
    print("Error importando onnx:", e)

try:
    import yaml
    print("PyYAML OK")
except Exception as e:
    print("Error importando yaml:", e)

print("Verificación terminada.")
