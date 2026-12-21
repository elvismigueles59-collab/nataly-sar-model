# NATALY SAR Model 🛸🌡️

Modelo propio de detección de personas para búsqueda y rescate (SAR) en cámaras RGB y térmicas.

## Datos técnicos
- **Arquitectura base:** YOLOX-Nano (licencia Apache 2.0)
- **Clase:** 0 = `person`
- **Entrenamiento:** Fine-tuning con datasets SAR reales (RGB + térmico)
- **Objetivo:** Exportar a ONNX para integrarlo en NATALY Vision SDK sin restricciones AGPL.

## Estructura
- `src/`: código del modelo y entrenamiento
- `datasets/`: datos locales (ignorados por Git)
- `scripts/`: utilidades y preparación de datos
- `runs/`: resultados y checkpoints (ignorados por Git)
- `models/`: modelos exportados finales (ignorados por Git)

## Licencia
Código propio de uso privado/comercial por su autor.
Base YOLOX-Nano bajo licencia Apache 2.0.
