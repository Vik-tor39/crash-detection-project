import cv2
from pathlib import Path


def leer_video(video_path: str, sample_rate: int = 5):
    """
    Lee un video y entrega frames submuestreados (1 de cada sample_rate).

    Yields:
        tuple[int, np.ndarray]: (frame_idx_original, frame BGR)
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise IOError(f"OpenCV no pudo abrir el video: {video_path}")

        fps_original = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        meta = {
            "fps_original": fps_original,
            "fps_efectivo": fps_original / sample_rate,
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "video_path": str(path),
        }

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_rate == 0:
                yield frame_idx, frame
            frame_idx += 1

    except (IOError, cv2.error) as e:
        raise RuntimeError(f"Error leyendo video '{video_path}': {e}") from e
    finally:
        cap.release()


def leer_frames_dota(carpeta_video: str, sample_rate: int = 1):
    """
    Lee una carpeta de frames ya extraídos en formato DoTA
    (``<carpeta_video>/images/000000.jpg, 000001.jpg, ...``) y entrega
    frames submuestreados, igual que leer_video().

    A diferencia de leer_video(), el índice de frame entregado coincide
    directamente con la posición en la secuencia de imágenes — el mismo
    espacio de índices que usan anomaly_start/anomaly_end en el metadata
    de DoTA, ya que estas imágenes son la extracción original del video.

    Yields:
        tuple[int, np.ndarray]: (frame_idx, frame BGR)
    """
    carpeta_imagenes = Path(carpeta_video) / "images"
    if not carpeta_imagenes.exists():
        raise FileNotFoundError(f"Carpeta de imágenes no encontrada: {carpeta_imagenes}")

    imagenes = sorted(carpeta_imagenes.glob("*.jpg"))
    if not imagenes:
        raise FileNotFoundError(f"Sin imágenes .jpg en: {carpeta_imagenes}")

    try:
        for frame_idx, img_path in enumerate(imagenes):
            if frame_idx % sample_rate != 0:
                continue
            frame = cv2.imread(str(img_path))
            if frame is None:
                raise IOError(f"No se pudo leer imagen: {img_path}")
            yield frame_idx, frame
    except cv2.error as e:
        raise RuntimeError(f"Error leyendo frames en '{carpeta_video}': {e}") from e


def get_frames_meta_dota(
    carpeta_video: str, sample_rate: int = 1, fps_asumido: float = 10.0
) -> dict:
    """
    Metadatos de una carpeta de frames DoTA.

    DoTA no distribuye el fps original de cada clip; fps_asumido (10 fps,
    valor típico reportado para los frames extraídos del dataset) se usa
    únicamente para estimar fps_efectivo y el FPS de reproducción/escritura
    de video — no afecta el cálculo de Precision/Recall/F1, que se hace por
    índice de frame, no por tiempo.
    """
    carpeta_imagenes = Path(carpeta_video) / "images"
    if not carpeta_imagenes.exists():
        raise FileNotFoundError(f"Carpeta de imágenes no encontrada: {carpeta_imagenes}")

    imagenes = sorted(carpeta_imagenes.glob("*.jpg"))
    if not imagenes:
        raise FileNotFoundError(f"Sin imágenes .jpg en: {carpeta_imagenes}")

    primer_frame = cv2.imread(str(imagenes[0]))
    if primer_frame is None:
        raise IOError(f"No se pudo leer imagen: {imagenes[0]}")
    height, width = primer_frame.shape[:2]

    return {
        "fps_original": fps_asumido,
        "fps_efectivo": fps_asumido / sample_rate,
        "total_frames": len(imagenes),
        "width": width,
        "height": height,
        "video_path": str(carpeta_video),
    }


def get_video_meta(video_path: str, sample_rate: int = 5) -> dict:
    """Retorna metadatos del video sin iterar frames."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise IOError(f"OpenCV no pudo abrir el video: {video_path}")

        fps_original = cap.get(cv2.CAP_PROP_FPS)
        return {
            "fps_original": fps_original,
            "fps_efectivo": fps_original / sample_rate,
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "video_path": str(path),
        }
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Prueba independiente
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    video = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"

    print(f"Probando ingesta con: {video}")
    meta = get_video_meta(video)
    print(f"  FPS original : {meta['fps_original']:.1f}")
    print(f"  FPS efectivo : {meta['fps_efectivo']:.1f}")
    print(f"  Resolución   : {meta['width']}x{meta['height']}")
    print(f"  Frames totales: {meta['total_frames']}")

    count = 0
    for idx, frame in leer_video(video):
        count += 1
        if count == 1:
            print(f"  Primer frame entregado: idx={idx}, shape={frame.shape}")
    print(f"  Frames entregados: {count} (de {meta['total_frames']} originales)")
