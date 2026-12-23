# Informe de Evaluación — nataly_v1

- **Modelo:** `models/nataly_v1.pth`
- **Tamaño de entrada:** `416x416`
- **Umbral de confianza:** `0.25`
- **Umbral de IoU:** `0.5`

## Resultados en validación

| Dominio | Imágenes GT | Cajas GT | TP | FP | FN | Precision | Recall | F1 | AP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Térmico (HIT-UAV)** | 171 | 1168 | 874 | 184 | 294 | 0.8261 | 0.7483 | 0.7853 | 0.7108 |
| **RGB aéreo (VisDrone)** | 200 | 5423 | 630 | 784 | 4793 | 0.4455 | 0.1162 | 0.1843 | 0.0743 |

Las imágenes de muestra están en `eval_output/samples_thermal/` (verde = GT, rojo = predicción) y `eval_output/samples_rgb/`.
