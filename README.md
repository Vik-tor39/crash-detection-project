# Sistema de Detección Automática de Accidentes de Tránsito

Sistema que procesa video de dashcam (o secuencias de frames del dataset
[DoTA](https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly)) y detecta
accidentes de tránsito en tiempo real mediante un pipeline de cinco módulos:
ingesta, detección de vehículos, seguimiento multi-objeto, análisis cinemático
de colisión y generación de alertas.

**Curso:** Inteligencia Artificial 1 — UDLA
**Grupo:** 12
**Integrantes:** Pablo Yánez, Víctor Suquilanda

---

## Arquitectura

El pipeline se organiza en cinco módulos secuenciales, orquestados por
`main.py`, más un módulo transversal de evaluación:

| Módulo | Responsabilidad | Herramienta |
|---|---|---|
| 1. Ingesta (`modules/ingesta.py`) | Lectura de video o de frames DoTA, submuestreo temporal | OpenCV |
| 2. Detección (`modules/deteccion.py`) | Identificación de vehículos por frame, con ruta adaptativa para baja iluminación | YOLOv8n (`ultralytics`) |
| 3. Seguimiento (`modules/seguimiento.py`) | IDs persistentes por vehículo, asociación en dos etapas estilo ByteTrack | SORT (Kalman + Húngaro) |
| 4. Análisis (`modules/analisis.py`) | Compensación de movimiento de cámara y detección de colisión por señales cinemáticas | NumPy |
| 5. Alerta (`modules/alerta.py`) | Superposición visual, persistencia de banner y registro de eventos | OpenCV + Matplotlib |

`utils/metrics.py` calcula Precision, Recall, F1 y FPS a nivel de evento de
accidente, comparando contra las anotaciones de DoTA. Los scripts en
`experiments/` calibran los umbrales del Módulo 4 y evalúan el sistema y sus
mejoras sobre subconjuntos reservados de DoTA.

El pipeline admite dos puntos de entrada, detectados automáticamente:

- **Archivo de video** (`.mp4`, `.avi`, `.mov`), leído fotograma a fotograma.
- **Carpeta de frames pre-extraídos en formato DoTA**
  (`<video_id>/images/000000.jpg, ...`).

Para el detalle completo de diseño, implementación, experimentación y
mejoras evaluadas, ver `informe_entregable2.md` e `informe_entregable3.md`.

---

## Requisitos

- Python 3.10 u 3.11
- GPU NVIDIA con soporte CUDA (probado sobre RTX 4060, CUDA 12.4); la
  selección de dispositivo la maneja automáticamente `ultralytics`
- Pesos `yolov8n.pt` (se descargan automáticamente en el primer uso, o pueden
  colocarse manualmente en la raíz del proyecto)

## Instalación

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

## Uso

```bash
# Procesar un video único, con ventana de visualización en vivo
python main.py --video ruta/video.mp4

# Procesamiento por lotes, sin ventana
python main.py --batch ruta/carpeta/ --no-display

# Batch + evaluación de métricas contra metadata DoTA
python main.py --batch ruta/carpeta/ --no-display --evaluar

# Ajustar submuestreo o umbral de confianza de YOLO
python main.py --video video.mp4 --sample-rate 3 --conf 0.4

# Demo en vivo a velocidad real, pausando en cada alerta
python main.py --video video.mp4 --playback-speed 1.0 --pausar-en-alerta
```

Cada módulo puede probarse de forma independiente ejecutando su bloque
`__main__` con un video como argumento (por ejemplo,
`python modules/deteccion.py video.mp4`).

### Argumentos principales

| Argumento | Descripción |
|---|---|
| `--video` / `--batch` | Video único o carpeta (mutuamente excluyentes) |
| `--sample-rate` | 1 de cada N frames (default: 5) |
| `--conf` | Umbral de confianza de YOLO (default: 0.5) |
| `--no-display` / `--no-save-video` | Suprime ventana / video anotado |
| `--evaluar` | Calcula métricas contra DoTA (solo con `--batch`) |
| `--condiciones` | JSON `{video_id: condición}` para desglose ambiental |
| `--playback-speed` | Velocidad de la ventana en vivo respecto al video original |
| `--pausar-en-alerta` | Congela la ventana al detectar una colisión |
| `--sin-adaptativo-nocturno` | Desactiva la mejora de detección nocturna |
| `--sin-bytetrack` | Desactiva la asociación en dos etapas del tracker |

### Salidas

Por cada video procesado: video anotado (`.mp4`), eventos de colisión
(`.jsonl` incremental + `.json` consolidado) y una gráfica de línea de tiempo
(`.png`) en `experiments/resultados/`. En modo `--batch --evaluar` se agrega
además un reporte JSON y una gráfica comparativa de Precision/Recall/F1/FPS
por condición ambiental.

---

## Dataset

El sistema se calibró y evaluó con el dataset
[DoTA](https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly) (Detection
of Traffic Anomaly), sobre un subconjunto de 90 videos (60 de ajuste, 15 de
validación, 15 de prueba final, sin traslape), estratificados por la
condición diurno/nocturno.

Estructura de datos esperada:

```
data/dota/
├── frames/<video_id>/images/000000.jpg, ...
├── annotations/<video_id>.json
├── metadata_train.json
└── metadata_val.json
```

---

## Estructura del proyecto

```
accident_detection/
├── requirements.txt
├── main.py                          # Orquestador del pipeline y CLI
├── modules/
│   ├── ingesta.py                   # Módulo 1
│   ├── deteccion.py                 # Módulo 2
│   ├── seguimiento.py               # Módulo 3
│   ├── analisis.py                  # Módulo 4
│   └── alerta.py                    # Módulo 5
├── utils/
│   └── metrics.py                   # Evaluación (Precision, Recall, F1, FPS)
├── experiments/
│   ├── calibrar_umbrales.py
│   ├── evaluar_final.py
│   ├── comparar_mejora_5_2.py
│   ├── comparar_mejora_5_3.py
│   ├── evaluar_mejoras_combinadas.py
│   └── resultados/                  # JSON/PNG de cada corrida
└── data/dota/                       # Dataset DoTA (no versionado)
```

## Documentación

- `entregable1.md` — Antecedentes, propuesta y metodología
- `informe_entregable2.md` — Diseño, implementación, experimentación y mejoras propuestas
- `informe_entregable3.md` — Evaluación final y conclusiones
