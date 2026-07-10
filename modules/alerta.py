import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Parámetros visuales
# ---------------------------------------------------------------------------
COLOR_NORMAL    = (0, 255, 0)      # BGR verde — vehículo sin incidencia
COLOR_COLISION  = (0, 0, 255)      # BGR rojo  — vehículo involucrado en colisión
COLOR_TEXTO     = (255, 255, 255)  # blanco
COLOR_BANNER    = (0, 0, 200)      # fondo del banner de alerta
GROSOR_BBOX     = 2
FONT            = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE      = 0.55
FONT_GROSOR     = 1
BANNER_ALPHA    = 0.55             # transparencia del banner de alerta
BANNER_PERSISTENCIA = 8             # frames (submuestreados) que el banner
                                    # sigue visible tras la última detección


# ---------------------------------------------------------------------------
# Dibujo sobre frame
# ---------------------------------------------------------------------------

def _bbox_int(bbox):
    return tuple(int(v) for v in bbox[:4])


def dibujar_frame(
    frame: np.ndarray,
    tracks: np.ndarray,
    colisiones: list[dict],
    frame_idx: int,
) -> np.ndarray:
    """
    Superpone bounding boxes, IDs y alertas de colisión sobre el frame.

    Args:
        frame:      imagen BGR original (no se modifica en sitio)
        tracks:     array (M, 5) con [x1, y1, x2, y2, track_id]
        colisiones: lista de dicts producida por analisis.analizar_frame()
        frame_idx:  índice del frame original (para overlay de texto)

    Returns:
        np.ndarray: frame anotado (copia)
    """
    out = frame.copy()
    ids_colision = {c["id_a"] for c in colisiones} | {c["id_b"] for c in colisiones}

    # Bounding boxes de todos los vehículos
    for t in tracks:
        x1, y1, x2, y2 = _bbox_int(t)
        tid   = int(t[4])
        color = COLOR_COLISION if tid in ids_colision else COLOR_NORMAL
        cv2.rectangle(out, (x1, y1), (x2, y2), color, GROSOR_BBOX)
        cv2.putText(out, f"ID {tid}", (x1, y1 - 6),
                    FONT, FONT_SCALE, color, FONT_GROSOR, cv2.LINE_AA)

    # Banner de alerta si hay colisiones
    if colisiones:
        h, w = out.shape[:2]
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, 38), COLOR_BANNER, -1)
        cv2.addWeighted(overlay, BANNER_ALPHA, out, 1 - BANNER_ALPHA, 0, out)

        pares = ", ".join(f"ID{c['id_a']}-ID{c['id_b']}" for c in colisiones)
        texto = f"  ACCIDENTE DETECTADO  |  {pares}  |  frame {frame_idx}"
        cv2.putText(out, texto, (6, 26),
                    FONT, FONT_SCALE, COLOR_TEXTO, FONT_GROSOR, cv2.LINE_AA)

    # Frame index (esquina inferior derecha)
    h, w = out.shape[:2]
    cv2.putText(out, f"f{frame_idx}", (w - 70, h - 8),
                FONT, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------
# Logger de eventos
# ---------------------------------------------------------------------------

class AlertaLogger:
    """Registra eventos de colisión en memoria y los persiste en disco."""

    def __init__(self, video_path: str, out_dir: str = "experiments/resultados"):
        self.video_name = Path(video_path).stem
        self.out_dir    = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.eventos: list[dict] = []
        self._stamp  = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Log incremental: cada evento se escribe a disco apenas ocurre, para
        # no perder nada si el proceso se interrumpe a mitad de un video.
        self._jsonl_path = self.out_dir / f"{self.video_name}_{self._stamp}_eventos.jsonl"

        # Estado para mantener el banner de alerta visible varios frames
        # después de la última detección real (no afecta lo registrado).
        self._contador_frames    = 0
        self._ultima_colision_en = None
        self._ultimas_colisiones: list[dict] = []

    def registrar(self, frame_idx: int, colisiones: list[dict]) -> None:
        for c in colisiones:
            evento = {
                "video":    self.video_name,
                "frame":    frame_idx,
                "id_a":     c["id_a"],
                "id_b":     c["id_b"],
                "iou":      c["iou"],
                "vel_a":    c["vel_a"],
                "vel_b":    c["vel_b"],
                "angulo_a": c["angulo_a"],
                "angulo_b": c["angulo_b"],
            }
            self.eventos.append(evento)
            self._escribir_incremental(evento)

    def _escribir_incremental(self, evento: dict) -> None:
        with open(self._jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(evento, ensure_ascii=False) + "\n")

    def colisiones_para_mostrar(
        self, colisiones: list[dict], persistencia: int = BANNER_PERSISTENCIA
    ) -> list[dict]:
        """
        Colisiones a dibujar en el frame actual: si no hay una detección
        propia de este frame, mantiene visibles las últimas detectadas
        durante `persistencia` frames para que la alerta sea perceptible.
        Solo afecta el dibujo — el log registra únicamente detecciones reales.
        """
        self._contador_frames += 1
        if colisiones:
            self._ultima_colision_en = self._contador_frames
            self._ultimas_colisiones = colisiones
            return colisiones
        if (self._ultima_colision_en is not None
                and self._contador_frames - self._ultima_colision_en <= persistencia):
            return self._ultimas_colisiones
        return []

    def guardar_json(self) -> Path:
        path = self.out_dir / f"{self.video_name}_{self._stamp}_eventos.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.eventos, f, indent=2, ensure_ascii=False)
        return path

    def guardar_grafica(self) -> Path | None:
        if not self.eventos:
            return None

        frames = [e["frame"] for e in self.eventos]
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.vlines(frames, 0, 1, colors="red", linewidth=1.5, label="alerta colisión")
        ax.set_xlabel("Frame original")
        ax.set_yticks([])
        ax.set_title(f"Alertas de colisión — {self.video_name}")
        ax.legend(loc="upper right")
        plt.tight_layout()

        path = self.out_dir / f"{self.video_name}_{self._stamp}_timeline.png"
        fig.savefig(path, dpi=100)
        plt.close(fig)
        return path


# ---------------------------------------------------------------------------
# Función principal del módulo
# ---------------------------------------------------------------------------

def procesar_alerta(
    frame: np.ndarray,
    tracks: np.ndarray,
    colisiones: list[dict],
    frame_idx: int,
    logger: AlertaLogger,
) -> np.ndarray:
    """
    Combina dibujo y registro en una sola llamada.
    Retorna el frame anotado listo para mostrar o guardar.
    """
    if colisiones:
        logger.registrar(frame_idx, colisiones)
    colisiones_visibles = logger.colisiones_para_mostrar(colisiones)
    return dibujar_frame(frame, tracks, colisiones_visibles, frame_idx)


# ---------------------------------------------------------------------------
# Prueba independiente
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from modules.ingesta import leer_video
    from modules.deteccion import cargar_modelo, detectar_vehiculos
    from modules.seguimiento import SORTTracker
    from modules.analisis import AnalizadorColision, analizar_frame

    video = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
    if not Path(video).exists():
        print(f"Video no encontrado: {video}")
        sys.exit(1)

    modelo     = cargar_modelo()
    tracker    = SORTTracker()
    analizador = AnalizadorColision()
    logger     = AlertaLogger(video)

    out_video  = Path("experiments/resultados") / (Path(video).stem + "_anotado.mp4")
    writer     = None

    try:
        for frame_idx, frame in leer_video(video, sample_rate=5):
            dets      = detectar_vehiculos(frame, modelo)
            tracks    = tracker.update(dets)
            colisions = analizar_frame(tracks, analizador)
            anotado   = procesar_alerta(frame, tracks, colisions, frame_idx, logger)

            if writer is None:
                h, w = anotado.shape[:2]
                writer = cv2.VideoWriter(
                    str(out_video),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    10,
                    (w, h),
                )
            writer.write(anotado)

            cv2.imshow("Deteccion de accidentes", anotado)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    json_path = logger.guardar_json()
    graf_path = logger.guardar_grafica()
    print(f"Eventos registrados : {len(logger.eventos)}")
    print(f"JSON guardado en    : {json_path}")
    if graf_path:
        print(f"Gráfica guardada en : {graf_path}")
    print(f"Video anotado en    : {out_video}")
