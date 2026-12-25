# Informe de Evaluación — nataly_v1

- **Modelo:** `models/nataly_v1.pth`
- **Tamaño de entrada:** `640x640`
- **Umbral de confianza:** `0.25`
- **Umbral de IoU:** `0.5`

## Resultados en validación

| Dominio | Imágenes GT | Cajas GT | TP | FP | FN | Precision | Recall | F1 | AP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Térmico (HIT-UAV)** | 171 | 1168 | 933 | 202 | 235 | 0.822 | 0.7988 | 0.8102 | 0.7676 |
| **RGB aéreo (VisDrone)** | 200 | 1116 | 283 | 369 | 833 | 0.434 | 0.2536 | 0.3201 | 0.1609 |

Las imágenes de muestra están en `eval_output/samples_thermal/` (verde = GT, rojo = predicción) y `eval_output/samples_rgb/`.
