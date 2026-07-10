import cv2
import numpy as np
from ultralytics import YOLO

# Clases COCO que corresponden a vehículos
VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck

MODEL_PATH = "yolov8n.pt"
CONFIDENCE = 0.5

# ---------------------------------------------------------------------------
# Mitigación de degradación nocturna (mejora 5.3 del informe_entregable2.md)
# ---------------------------------------------------------------------------
# Diagnóstico (sección 4.4): YOLOv8n detecta ~0.02 vehículos/frame en video
# nocturno a conf=0.5 — el fallo nocturno del sistema es de detección, no de
# los umbrales del Módulo 4. Se aplica realce de contraste (CLAHE) y un
# umbral de confianza reducido únicamente en frames cuya luminancia media
# cae por debajo de LUMINANCIA_UMBRAL; en frames con luminancia normal el
# comportamiento es idéntico al original.
LUMINANCIA_UMBRAL = 70.0   # media del canal V (HSV, 0-255) por debajo de la cual el frame se considera oscuro
CONF_NOCTURNO     = 0.25  # umbral de confianza reducido para frames oscuros
CLAHE_CLIP_LIMIT  = 2.0
CLAHE_TILE_GRID   = (8, 8)

# ---------------------------------------------------------------------------
# Asociación en dos etapas estilo ByteTrack (mejora 5.2 del informe)
# ---------------------------------------------------------------------------
# ByteTrack no descarta las detecciones de confianza intermedia: las usa en
# una segunda etapa para recuperar tracks que la primera etapa (solo alta
# confianza) dejó sin asociar, típicamente por oclusión parcial o blur. Ese
# umbral bajo debe fijarse en el Módulo 2 (aquí), no en el tracker, porque
# es quien decide cuántas detecciones candidatas entrega YOLO en total.
CONF_BAJA_BYTE = 0.10   # piso de confianza para la banda de recuperación

# YOLO usa por defecto iou=0.7 en su propio NMS (solo suprime solapamientos
# casi totales). A confianza baja esto deja sobrevivir cajas casi-duplicadas
# del mismo vehículo (dos cajas del mismo auto con IoU ~0.4-0.6 entre sí),
# que luego el tracker puede usar para "recuperar" dos tracks distintos
# sobre el mismo vehículo físico. Se endurece a NMS_IOU_UMBRAL solo en
# detectar_vehiculos_bandas() (banda baja) — detectar_vehiculos() no la usa,
# para no alterar el comportamiento de SORT de una sola etapa (mejora 5.2).
NMS_IOU_UMBRAL = 0.4


def cargar_modelo(model_path: str = MODEL_PATH) -> YOLO:
    """Carga YOLOv8n una sola vez y lo retorna para reutilizar entre frames."""
    return YOLO(model_path)


def _luminancia_media(frame: np.ndarray) -> float:
    """Luminancia media del frame (canal V de HSV, 0-255)."""
    v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
    return float(v.mean())


def _mejorar_bajo_luz(frame: np.ndarray) -> np.ndarray:
    """
    Realza contraste en frames oscuros mediante CLAHE sobre el canal L
    (espacio LAB), preservando el color. No modifica frame en sitio.
    """
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def detectar_vehiculos(
    frame: np.ndarray,
    modelo: YOLO,
    conf: float = CONFIDENCE,
    adaptativo_nocturno: bool = True,
) -> np.ndarray:
    """
    Detecta vehículos en un frame.

    Si adaptativo_nocturno es True y el frame se considera oscuro
    (luminancia media < LUMINANCIA_UMBRAL), se aplica realce de contraste
    (CLAHE) antes de la inferencia y se usa min(conf, CONF_NOCTURNO) en su
    lugar de conf.

    Returns:
        np.ndarray de forma (N, 5): cada fila es [x1, y1, x2, y2, confianza]
        Array vacío si no hay detecciones.
    """
    conf_efectivo = conf
    if adaptativo_nocturno and _luminancia_media(frame) < LUMINANCIA_UMBRAL:
        frame = _mejorar_bajo_luz(frame)
        conf_efectivo = min(conf, CONF_NOCTURNO)

    results = modelo.predict(frame, conf=conf_efectivo, verbose=False)[0]

    boxes = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id not in VEHICLE_CLASS_IDS:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        score = float(box.conf[0])
        boxes.append([x1, y1, x2, y2, score])

    return np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 5), dtype=np.float32)


def detectar_vehiculos_bandas(
    frame: np.ndarray,
    modelo: YOLO,
    conf_alta: float = CONFIDENCE,
    conf_baja: float = CONF_BAJA_BYTE,
    adaptativo_nocturno: bool = True,
) -> tuple:
    """
    Detecta vehículos separándolos en dos bandas de confianza para la
    asociación en dos etapas de SORTTracker estilo ByteTrack (ver
    modules/seguimiento.py).

    Ejecuta YOLO una sola vez con el umbral bajo (conf_baja) y separa los
    resultados según el umbral alto efectivo (que respeta la misma lógica
    adaptativa nocturna de detectar_vehiculos()).

    Returns:
        (altas, bajas): dos np.ndarray (N, 5) [x1, y1, x2, y2, confianza].
        `altas` son las de confianza >= umbral alto efectivo; `bajas` las de
        confianza entre conf_baja y ese umbral.
    """
    conf_alta_efectivo = conf_alta
    if adaptativo_nocturno and _luminancia_media(frame) < LUMINANCIA_UMBRAL:
        frame = _mejorar_bajo_luz(frame)
        conf_alta_efectivo = min(conf_alta, CONF_NOCTURNO)

    results = modelo.predict(frame, conf=conf_baja, iou=NMS_IOU_UMBRAL, verbose=False)[0]

    altas, bajas = [], []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id not in VEHICLE_CLASS_IDS:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        score = float(box.conf[0])
        fila = [x1, y1, x2, y2, score]
        (altas if score >= conf_alta_efectivo else bajas).append(fila)

    altas_arr = np.array(altas, dtype=np.float32) if altas else np.empty((0, 5), dtype=np.float32)
    bajas_arr = np.array(bajas, dtype=np.float32) if bajas else np.empty((0, 5), dtype=np.float32)
    return altas_arr, bajas_arr


# ---------------------------------------------------------------------------
# Prueba independiente
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    video = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"

    if not Path(video).exists():
        print(f"Video no encontrado: {video}")
        sys.exit(1)

    modelo = cargar_modelo()
    cap = cv2.VideoCapture(video)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("No se pudo leer el primer frame.")
        sys.exit(1)

    luminancia = _luminancia_media(frame)
    print(f"Luminancia media: {luminancia:.1f}  "
          f"({'OSCURO -> realce + conf reducida' if luminancia < LUMINANCIA_UMBRAL else 'normal'})")

    detecciones = detectar_vehiculos(frame, modelo)
    print(f"Detecciones en primer frame: {len(detecciones)}")
    for d in detecciones:
        print(f"  bbox=({d[0]:.0f},{d[1]:.0f},{d[2]:.0f},{d[3]:.0f})  conf={d[4]:.2f}")
