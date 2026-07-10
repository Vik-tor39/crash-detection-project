"""
modules/seguimiento.py — Módulo 3: seguimiento multi-objeto.

SORTTracker implementa SORT (Kalman + Húngaro) y, opcionalmente, la
asociación en dos etapas de ByteTrack (mejora 5.2 del informe): si
update() recibe además un array de detecciones de confianza intermedia,
las usa en una segunda pasada para recuperar tracks que la primera etapa
(solo alta confianza) dejó sin asociar, sin crear tracks nuevos a partir de
ellas. Si se omite ese argumento, el comportamiento es SORT puro, sin
cambios respecto al diseño original.
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

# Tracks eliminados si no reciben detección durante MAX_AGE frames
# (5 en vez de 3: en dashcam la sacudida de cámara durante un choque puede
# hacer que una o dos detecciones consecutivas no encuentren match; con 3
# el track se eliminaba y el ID se perdía justo en el instante relevante)
MAX_AGE = 5
# Frames mínimos antes de que un track sea considerado confirmado
MIN_HITS = 2
# IoU mínimo para asociar detección con track existente
# (0.15 en vez de 0.2: tolera cajas que se desplazan más rápido de lo normal
# entre frames por la propia sacudida de la cámara, sin perder la asociación)
IOU_THRESHOLD = 0.15


# ---------------------------------------------------------------------------
# Utilidades de bounding box
# ---------------------------------------------------------------------------

def _bbox_to_state(bbox):
    """[x1,y1,x2,y2] → [cx, cy, area, ratio]"""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2
    cy = bbox[1] + h / 2
    area = w * h
    ratio = w / (h + 1e-6)
    return np.array([cx, cy, area, ratio], dtype=np.float32)


def _state_to_bbox(state):
    """[cx, cy, area, ratio] → [x1, y1, x2, y2]"""
    cx, cy, area, ratio = state[:4]
    w = np.sqrt(max(area * ratio, 1e-6))
    h = area / (w + 1e-6)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


def _iou(box_a, box_b):
    """IoU entre dos cajas [x1,y1,x2,y2]."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / (union + 1e-6)


def _iou_matrix(detections, predictions):
    """Matriz IoU de forma (len(detections), len(predictions))."""
    mat = np.zeros((len(detections), len(predictions)), dtype=np.float32)
    for i, det in enumerate(detections):
        for j, pred in enumerate(predictions):
            mat[i, j] = _iou(det, pred)
    return mat


# ---------------------------------------------------------------------------
# Filtro de Kalman por vehículo
# ---------------------------------------------------------------------------

class KalmanBoxTracker:
    """
    Estado: [cx, cy, area, ratio, v_cx, v_cy, v_area]
    Medición: [cx, cy, area, ratio]
    """
    _count = 0

    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        # Matriz de transición (movimiento constante)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)

        # Matriz de observación
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=np.float32)

        self.kf.R *= 10.0          # ruido de medición
        self.kf.P[4:, 4:] *= 1000  # alta incertidumbre inicial en velocidades
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01  # ruido de proceso mínimo en v_area
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = _bbox_to_state(bbox).reshape(4, 1)

        self.id = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.time_since_update = 0

    def predict(self):
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] = 0
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return _state_to_bbox(self.kf.x[:4].flatten())

    def update(self, bbox):
        self.kf.update(_bbox_to_state(bbox).reshape(4, 1))
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0

    def get_bbox(self):
        return _state_to_bbox(self.kf.x[:4].flatten())


# ---------------------------------------------------------------------------
# Tracker SORT principal
# ---------------------------------------------------------------------------

class SORTTracker:
    def __init__(self, max_age: int = MAX_AGE, min_hits: int = MIN_HITS,
                 iou_threshold: float = IOU_THRESHOLD):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0
        KalmanBoxTracker._count = 0  # reset IDs al crear un tracker nuevo

    def update(self, detections: np.ndarray, detecciones_bajas: np.ndarray = None) -> np.ndarray:
        """
        Args:
            detections: array (N, 5) con [x1, y1, x2, y2, confianza] de alta
                        confianza, o (0, 5) si no hay detecciones.
            detecciones_bajas: array (K, 5) opcional con detecciones de
                        confianza intermedia (ver modules/deteccion.py,
                        detectar_vehiculos_bandas()). Si se provee, se usa
                        en una segunda etapa de asociación estilo ByteTrack
                        para recuperar tracks que la primera etapa dejó sin
                        asociar (típicamente por oclusión parcial o blur),
                        sin crear tracks nuevos a partir de ellas — mismo
                        comportamiento que SORT si se omite este argumento.

        Returns:
            np.ndarray (M, 5): [x1, y1, x2, y2, track_id] de tracks activos.
        """
        self.frame_count += 1

        # 1. Predecir posición de tracks existentes
        predicted = [t.predict() for t in self.trackers]

        # 2. Etapa 1: asociar detecciones de alta confianza (algoritmo Húngaro)
        det_boxes = detections[:, :4] if len(detections) > 0 else np.empty((0, 4))
        matched, unmatched_dets, unmatched_trks = self._associate(
            det_boxes, predicted, self.iou_threshold
        )

        for det_i, trk_i in matched:
            self.trackers[trk_i].update(det_boxes[det_i])

        # 3. Etapa 2 (ByteTrack): recuperar tracks no asociados en la etapa 1
        #    usando detecciones de confianza intermedia. No se crean tracks
        #    nuevos a partir de estas — solo extienden tracks ya existentes.
        #    Se excluyen de la recuperación los tracks cuya predicción ya se
        #    solapa fuertemente con un track que SÍ se emparejó en la etapa 1:
        #    recuperarlos también duplicaría el mismo vehículo bajo dos IDs
        #    cuando la asignación húngara fue ambigua entre tracks cercanos.
        if detecciones_bajas is not None and len(detecciones_bajas) > 0 and unmatched_trks:
            boxes_emparejados_etapa1 = [predicted[trk_i] for _, trk_i in matched]
            candidatos_recuperacion = [
                j for j in unmatched_trks
                if not any(_iou(predicted[j], b) >= self.iou_threshold for b in boxes_emparejados_etapa1)
            ]
            if candidatos_recuperacion:
                predicciones_no_asociadas = [predicted[j] for j in candidatos_recuperacion]
                det_bajas_boxes = detecciones_bajas[:, :4]
                matched_baja, _, _ = self._associate(
                    det_bajas_boxes, predicciones_no_asociadas, self.iou_threshold
                )
                for det_i, local_j in matched_baja:
                    self.trackers[candidatos_recuperacion[local_j]].update(det_bajas_boxes[det_i])

        # 4. Crear tracks para detecciones de alta confianza sin asociar.
        #    Se descarta una detección "sin asociar" si en realidad coincide
        #    con un track que ya fue actualizado este mismo frame (etapa 1 o
        #    2): la asignación húngara puede, con tracks cercanos, dejar una
        #    detección sin pareja aunque corresponda al mismo vehículo que ya
        #    quedó cubierto por otro track — crear un track nuevo ahí
        #    duplicaría el mismo vehículo con dos IDs simultáneos.
        boxes_actualizados = [t.get_bbox() for t in self.trackers if t.time_since_update == 0]
        for det_i in unmatched_dets:
            bbox_det = det_boxes[det_i]
            if any(_iou(bbox_det, b) >= self.iou_threshold for b in boxes_actualizados):
                continue
            nuevo = KalmanBoxTracker(bbox_det)
            self.trackers.append(nuevo)
            boxes_actualizados.append(bbox_det)

        # 5. Eliminar tracks muertos
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]

        # 6. Retornar tracks confirmados
        results = []
        for t in self.trackers:
            if t.time_since_update == 0 and (t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                bbox = t.get_bbox()
                results.append([*bbox, t.id])

        return np.array(results, dtype=np.float32) if results else np.empty((0, 5), dtype=np.float32)

    def _associate(self, detections, predictions, iou_threshold):
        if len(predictions) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(predictions)))

        iou_mat = _iou_matrix(detections, predictions)
        row_ind, col_ind = linear_sum_assignment(-iou_mat)

        matched, unmatched_dets, unmatched_trks = [], [], []

        matched_set_d, matched_set_t = set(), set()
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_threshold:
                matched.append((r, c))
                matched_set_d.add(r)
                matched_set_t.add(c)

        unmatched_dets = [i for i in range(len(detections)) if i not in matched_set_d]
        unmatched_trks = [j for j in range(len(predictions)) if j not in matched_set_t]

        return matched, unmatched_dets, unmatched_trks


# ---------------------------------------------------------------------------
# Prueba independiente
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import cv2
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from modules.ingesta import leer_video
    from modules.deteccion import cargar_modelo, detectar_vehiculos

    video = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
    if not Path(video).exists():
        print(f"Video no encontrado: {video}")
        sys.exit(1)

    modelo = cargar_modelo()
    tracker = SORTTracker()

    for frame_idx, frame in leer_video(video, sample_rate=5):
        dets = detectar_vehiculos(frame, modelo)
        tracks = tracker.update(dets)
        print(f"Frame {frame_idx:4d} | dets={len(dets):2d} | tracks activos={len(tracks)}")
        for t in tracks:
            print(f"  ID={int(t[4])}  bbox=({t[0]:.0f},{t[1]:.0f},{t[2]:.0f},{t[3]:.0f})")
