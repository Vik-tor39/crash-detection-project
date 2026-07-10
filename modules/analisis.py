import numpy as np
from collections import defaultdict, deque

# ---------------------------------------------------------------------------
# Umbrales ajustables (dashcam introduce ruido en trayectorias)
# ---------------------------------------------------------------------------
IOU_UMBRAL          = 0.05   # IoU mínimo entre bboxes para considerar colisión
CAIDA_VELOCIDAD     = 0.20   # fracción de caída respecto al promedio (20 %)
CAMBIO_DIRECCION    = 20.0   # grados de cambio de dirección mínimo
FRAMES_CONSECUTIVOS = 2      # frames seguidos con todas las condiciones activas
VENTANA_VELOCIDAD   = 10     # frames de historia para calcular velocidad promedio
VELOCIDAD_MINIMA    = 1.0    # px/frame — ignora vehículos casi estáticos

# Valores calibrados por barrido sistemático sobre 60 videos DoTA de ajuste
# (experiments/calibrar_umbrales.py, ver experiments/resultados/calibracion_umbrales.json):
# mejor F1 global = 0.267 (P=0.311, R=0.233) con estos mismos IOU_UMBRAL y
# CAMBIO_DIRECCION, y CAIDA_VELOCIDAD=0.20 en vez del 0.30 usado en Tier 1.
# El recall nocturno fue 0/7 en todas las combinaciones probadas — causa
# diagnosticada en el Módulo 2 (YOLOv8n detecta ~0 vehículos/frame de noche
# a conf=0.5), no en estos umbrales.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iou(a, b):
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def _centro(bbox):
    return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2], dtype=np.float32)


def _angulo_entre(v1, v2):
    """Ángulo en grados entre dos vectores 2-D."""
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


# ---------------------------------------------------------------------------
# Analizador de colisiones
# ---------------------------------------------------------------------------

class AnalizadorColision:
    """
    Mantiene historial cinemático por vehículo y evalúa colisiones entre pares.

    Antes de calcular velocidad y dirección, se resta a cada vehículo el
    movimiento global de la cámara —estimado como la mediana de los vectores
    de desplazamiento de todos los vehículos activos del frame—, ya que en
    video de dashcam la sacudida de la cámara se mezcla con el movimiento
    real de cada vehículo y puede enmascarar o simular una colisión.

    La decisión de colisión requiere solapamiento espacial (IoU) y que AL
    MENOS UNO de los dos vehículos del par muestre, por sí mismo, una señal
    de movimiento anómalo (caída de velocidad o cambio de dirección) — no se
    combinan señales provenientes de vehículos distintos.

    Debe instanciarse una vez por video y llamar a analizar() en cada frame.
    """

    def __init__(
        self,
        iou_umbral: float          = IOU_UMBRAL,
        caida_velocidad: float     = CAIDA_VELOCIDAD,
        cambio_direccion: float    = CAMBIO_DIRECCION,
        frames_consecutivos: int   = FRAMES_CONSECUTIVOS,
        ventana_velocidad: int     = VENTANA_VELOCIDAD,
    ):
        self.iou_umbral          = iou_umbral
        self.caida_velocidad     = caida_velocidad
        self.cambio_direccion    = cambio_direccion
        self.frames_consecutivos = frames_consecutivos
        self.ventana_velocidad   = ventana_velocidad

        # último centro conocido por track_id, para derivar el vector crudo del frame
        self._centro_previo: dict[int, np.ndarray] = {}
        # vectores de desplazamiento ya compensados por movimiento de cámara
        self._vectores:     dict[int, deque] = defaultdict(lambda: deque(maxlen=2))
        self._velocidades:  dict[int, deque] = defaultdict(lambda: deque(maxlen=ventana_velocidad))

        # contador de frames consecutivos por par (id_menor, id_mayor)
        self._streak: dict[tuple, int] = defaultdict(int)
        # pares que ya dispararon alerta (para no repetir en el mismo evento)
        self._alertados: set[tuple] = set()

    def analizar(self, tracks: np.ndarray) -> list[dict]:
        """
        Evalúa colisiones en el frame actual.

        Args:
            tracks: array (M, 5) con [x1, y1, x2, y2, track_id]
                    proveniente de SORTTracker.update()

        Returns:
            Lista de dicts con información de cada colisión detectada:
            {id_a, id_b, iou, velocidad_a, velocidad_b, angulo_a, angulo_b, bbox_a, bbox_b}
        """
        if len(tracks) == 0:
            return []

        ids_activos = set()
        bboxes: dict[int, np.ndarray] = {}
        vectores_crudos: dict[int, np.ndarray] = {}

        for t in tracks:
            bbox = t[:4]
            tid  = int(t[4])
            ids_activos.add(tid)
            bboxes[tid] = bbox

            centro = _centro(bbox)
            previo = self._centro_previo.get(tid)
            if previo is not None:
                vectores_crudos[tid] = centro - previo
            self._centro_previo[tid] = centro

        # --- Compensación de movimiento de cámara ---
        # Con menos de 2 vectores no hay referencia para aislar el
        # movimiento propio de cada vehículo del de la cámara.
        if len(vectores_crudos) >= 2:
            movimiento_camara = np.median(np.stack(list(vectores_crudos.values())), axis=0)
        else:
            movimiento_camara = np.zeros(2, dtype=np.float32)

        # --- Actualizar historial cinemático (ya compensado) ---
        info = {}   # track_id → {bbox, velocidad}
        for tid, bbox in bboxes.items():
            vector_comp = (vectores_crudos[tid] - movimiento_camara
                           if tid in vectores_crudos else np.zeros(2, dtype=np.float32))

            self._vectores[tid].append(vector_comp)
            velocidad = float(np.linalg.norm(vector_comp))
            self._velocidades[tid].append(velocidad)

            info[tid] = {"bbox": bbox, "velocidad": velocidad}

        # Limpiar historial de tracks que ya no existen (SORT no reutiliza IDs)
        for tid in list(self._centro_previo):
            if tid not in ids_activos:
                del self._centro_previo[tid]
                self._vectores.pop(tid, None)
                self._velocidades.pop(tid, None)

        # Limpiar streak de pares cuyos tracks ya no existen
        pares_muertos = [p for p in self._streak if not (p[0] in ids_activos and p[1] in ids_activos)]
        for p in pares_muertos:
            del self._streak[p]
            self._alertados.discard(p)

        # --- Evaluar pares ---
        colisiones = []
        ids = list(info.keys())

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                id_a, id_b = ids[i], ids[j]
                par = (min(id_a, id_b), max(id_a, id_b))
                da, db = info[id_a], info[id_b]

                # Condición 1: solapamiento espacial
                iou = _iou(da["bbox"], db["bbox"])
                if iou < self.iou_umbral:
                    self._streak[par] = 0
                    continue

                # Condición 2: al menos uno de los dos vehículos muestra, por
                # sí mismo, una señal de movimiento anómalo (caída de
                # velocidad O cambio de dirección) — sin mezclar señales de
                # vehículos distintos.
                angulo_a  = self._angulo_cambio(id_a)
                angulo_b  = self._angulo_cambio(id_b)
                anomalo_a = self._caida_vel(id_a) or angulo_a >= self.cambio_direccion
                anomalo_b = self._caida_vel(id_b) or angulo_b >= self.cambio_direccion

                if not (anomalo_a or anomalo_b):
                    self._streak[par] = 0
                    continue

                # Todas las condiciones se cumplen → incrementar streak
                self._streak[par] += 1

                # Condición 3: persistencia
                if self._streak[par] >= self.frames_consecutivos and par not in self._alertados:
                    self._alertados.add(par)
                    colisiones.append({
                        "id_a":       id_a,
                        "id_b":       id_b,
                        "iou":        round(iou, 3),
                        "vel_a":      round(da["velocidad"], 2),
                        "vel_b":      round(db["velocidad"], 2),
                        "angulo_a":   round(angulo_a, 1),
                        "angulo_b":   round(angulo_b, 1),
                        "bbox_a":     da["bbox"].tolist(),
                        "bbox_b":     db["bbox"].tolist(),
                    })

        return colisiones

    # --- Métodos auxiliares internos ---

    def _caida_vel(self, tid: int) -> bool:
        """True si la velocidad (compensada) actual cayó ≥ CAIDA_VELOCIDAD respecto al promedio histórico."""
        hist = self._velocidades[tid]
        if len(hist) < 2:
            return False
        vel_actual = hist[-1]
        promedio   = float(np.mean(list(hist)[:-1]))
        if promedio < VELOCIDAD_MINIMA:
            return False
        return vel_actual <= promedio * (1.0 - self.caida_velocidad)

    def _angulo_cambio(self, tid: int) -> float:
        """
        Ángulo entre los dos últimos vectores de desplazamiento compensados.

        Si alguno de los dos vectores tiene magnitud menor a VELOCIDAD_MINIMA
        se considera no confiable: con vehículos casi estáticos el ruido de
        subpíxel domina la dirección y produce ángulos grandes espurios que
        no corresponden a un giro real.
        """
        vectores = self._vectores[tid]
        if len(vectores) < 2:
            return 0.0
        v1, v2 = vectores[-2], vectores[-1]
        if np.linalg.norm(v1) < VELOCIDAD_MINIMA or np.linalg.norm(v2) < VELOCIDAD_MINIMA:
            return 0.0
        return _angulo_entre(v1, v2)


# ---------------------------------------------------------------------------
# Función principal del módulo (interfaz única hacia main.py)
# ---------------------------------------------------------------------------

def analizar_frame(tracks: np.ndarray, analizador: AnalizadorColision) -> list[dict]:
    """
    Wrapper de una línea para mantener la firma consistente con los demás módulos.
    El objeto analizador debe crearse una vez por video en main.py.
    """
    return analizador.analizar(tracks)


# ---------------------------------------------------------------------------
# Prueba independiente
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from modules.ingesta import leer_video
    from modules.deteccion import cargar_modelo, detectar_vehiculos
    from modules.seguimiento import SORTTracker

    video = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
    if not Path(video).exists():
        print(f"Video no encontrado: {video}")
        sys.exit(1)

    modelo    = cargar_modelo()
    tracker   = SORTTracker()
    analizador = AnalizadorColision()
    total_col = 0

    for frame_idx, frame in leer_video(video, sample_rate=5):
        dets   = detectar_vehiculos(frame, modelo)
        tracks = tracker.update(dets)
        cols   = analizar_frame(tracks, analizador)
        if cols:
            total_col += len(cols)
            for c in cols:
                print(f"[Frame {frame_idx}] COLISION IDs {c['id_a']}-{c['id_b']} "
                      f"IoU={c['iou']} vel=({c['vel_a']},{c['vel_b']}) "
                      f"ang=({c['angulo_a']}°,{c['angulo_b']}°)")

    print(f"\nTotal eventos de colisión detectados: {total_col}")
