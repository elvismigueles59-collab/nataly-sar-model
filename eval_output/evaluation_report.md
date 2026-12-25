# Informe de Evaluación — nataly_v1

- **Modelo:** `models/nataly_v1.pth`
- **Tamaño de entrada:** `640x640`
- **Umbral de confianza:** `0.25`
- **Umbral de IoU:** `0.5`

## Resultados en validación

| Dominio | Imágenes GT | Cajas GT | TP | FP | FN | Precision | Recall | F1 | AP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Térmico (HIT-UAV)** | 171 | 1168 | 957 | 237 | 211 | 0.8015 | 0.8193 | 0.8103 | 0.7873 |
| **RGB aéreo (VisDrone)** | 200 | 1116 | 275 | 328 | 841 | 0.4561 | 0.2464 | 0.32 | 0.1626 |

Las imágenes de muestra están en `eval_output/samples_thermal/` (verde = GT, rojo = predicción) y `eval_output/samples_rgb/`.
