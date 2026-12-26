# Informe de Evaluación — nataly_v1

- **Modelo:** `models/nataly_v1.pth`
- **Tamaño de entrada:** `640x640`
- **Umbral de confianza:** `0.25`
- **Umbral de IoU:** `0.5`

## Resultados en validación

| Dominio | Imágenes GT | Cajas GT | TP | FP | FN | Precision | Recall | F1 | AP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Térmico (HIT-UAV)** | 171 | 1168 | 964 | 213 | 204 | 0.819 | 0.8253 | 0.8222 | 0.7895 |
| **RGB aéreo (VisDrone)** | 200 | 1116 | 335 | 377 | 781 | 0.4705 | 0.3002 | 0.3665 | 0.2152 |

Las imágenes de muestra están en `eval_output/samples_thermal/` (verde = GT, rojo = predicción) y `eval_output/samples_rgb/`.
