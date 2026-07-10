"""
main.py — Pipeline completo de detección de accidentes de tránsito.

Modos de uso:
  # Video único con ventana de visualización
  python main.py --video ruta/video.mp4

  # Batch silencioso (sin ventana) sobre una carpeta
  python main.py --batch ruta/carpeta/ --no-display

  # Batch + evaluación con metadata DoTA
  python main.py --batch ruta/carpeta/ --no-display --evaluar

  # Ajustar sample rate o umbral de confianza YOLO
  python main.py --video video.mp4 --sample-rate 3 --conf 0.4
"""

import argparse
import json
import sys
import time
import cv2
from pathlib import Path

from modules.ingesta     import leer_video, get_video_meta, leer_frames_dota, get_frames_meta_dota
from modules.deteccion   import cargar_modelo, detectar_vehiculos, detectar_vehiculos_bandas
from modules.seguimiento import SORTTracker
from modules.analisis    import AnalizadorColision, analizar_frame
from modules.alerta      import AlertaLogger, procesar_alerta
from utils.metrics       import (
    cargar_anotaciones, evaluar_video,
    generar_reporte, CronometroFPS,
)

# ---------------------------------------------------------------------------
# Procesamiento de un video
# ---------------------------------------------------------------------------

def procesar_video(
    video_path: str,
    modelo,
    sample_rate: int       = 5,
    conf: float            = 0.5,
    mostrar: bool          = True,
    guardar_video: bool    = True,
    out_dir: str           = "experiments/resultados",
    playback_speed: float  = 1.0,
    pausar_en_alerta: bool = False,
    umbrales_colision: dict | None = None,
    adaptativo_nocturno: bool = True,
    usar_bytetrack: bool = True,
) -> tuple[AlertaLogger, float]:
    """
    Ejecuta el pipeline completo sobre un video, o sobre una carpeta de
    frames ya extraídos en formato DoTA (``video_path`` apuntando a
    ``<video_id>/`` con una subcarpeta ``images/`` dentro) — se detecta
    automáticamente según si ``video_path`` es un archivo o un directorio.

    playback_speed controla el ritmo de la ventana en vivo (1.0 = tiempo real
    respecto al video original, 2.0 = doble de rápido, 0.5 = mitad). No afecta
    al video guardado en disco ni al modo batch sin ventana.

    umbrales_colision permite sobreescribir los parámetros por defecto de
    AnalizadorColision (iou_umbral, caida_velocidad, cambio_direccion,
    frames_consecutivos) — usado por el barrido de calibración de umbrales.

    adaptativo_nocturno habilita en el Módulo 2 el realce de contraste y el
    umbral de confianza reducido en frames oscuros (mejora 5.3). Se expone
    para poder desactivarlo y así medir el contraste antes/después.

    usar_bytetrack habilita la asociación en dos etapas de SORTTracker
    (mejora 5.2): el Módulo 2 entrega detecciones de alta y de confianza
    intermedia, y el tracker usa esta última para recuperar tracks no
    asociados en la primera etapa. Si es False, el pipeline usa solo
    detectar_vehiculos() (una banda) y SORT de una sola etapa, igual que
    antes de la mejora — para poder medir el contraste antes/después.

    Returns:
        (AlertaLogger con los eventos registrados, fps_medio)
    """
    path = Path(video_path)
    es_carpeta_frames = path.is_dir()

    if es_carpeta_frames:
        meta = get_frames_meta_dota(video_path, sample_rate)
    else:
        meta = get_video_meta(video_path, sample_rate)
    print(f"\n[{path.name}]  {meta['width']}x{meta['height']}  "
          f"{meta['fps_original']:.1f} fps  →  {meta['total_frames']} frames")

    tracker    = SORTTracker()
    analizador = AnalizadorColision(**(umbrales_colision or {}))
    logger     = AlertaLogger(video_path, out_dir)
    cronometro = CronometroFPS()
    writer     = None

    # Duración objetivo de cada frame mostrado, para que la ventana en vivo
    # reproduzca al ritmo del video original en vez de a la velocidad máxima
    # de inferencia (que antes hacía casi imperceptible la alerta).
    duracion_frame = 1.0 / max(meta["fps_efectivo"], 1e-6) / max(playback_speed, 1e-6)

    generador = (leer_frames_dota(video_path, sample_rate) if es_carpeta_frames
                 else leer_video(video_path, sample_rate))

    try:
        for frame_idx, frame in generador:
            t_inicio_ciclo = time.perf_counter()
            cronometro.iniciar_frame()

            if usar_bytetrack:
                dets_altas, dets_bajas = detectar_vehiculos_bandas(
                    frame, modelo, conf_alta=conf, adaptativo_nocturno=adaptativo_nocturno
                )
                tracks = tracker.update(dets_altas, dets_bajas)
            else:
                dets   = detectar_vehiculos(frame, modelo, conf, adaptativo_nocturno)
                tracks = tracker.update(dets)
            colisiones = analizar_frame(tracks, analizador)
            anotado    = procesar_alerta(frame, tracks, colisiones, frame_idx, logger)

            cronometro.finalizar_frame()

            if guardar_video:
                if writer is None:
                    h, w = anotado.shape[:2]
                    out_video = Path(out_dir) / f"{path.stem}_anotado.mp4"
                    writer = cv2.VideoWriter(
                        str(out_video),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        max(1.0, meta["fps_efectivo"]),
                        (w, h),
                    )
                writer.write(anotado)

            if mostrar:
                cv2.imshow("Deteccion de accidentes  [q = salir]", anotado)

                if colisiones and pausar_en_alerta:
                    print(f"  >> Alerta en frame {frame_idx} — pausado "
                          f"(cualquier tecla para continuar)")
                    cv2.waitKey(0)

                transcurrido = time.perf_counter() - t_inicio_ciclo
                espera_ms = max(1, int((duracion_frame - transcurrido) * 1000))
                if cv2.waitKey(espera_ms) & 0xFF == ord("q"):
                    print("  Interrumpido por usuario.")
                    break

        if logger.eventos:
            print(f"  Eventos detectados: {len(logger.eventos)}")
        else:
            print("  Sin colisiones detectadas.")

    except (FileNotFoundError, RuntimeError) as e:
        print(f"  ERROR: {e}", file=sys.stderr)
    finally:
        if writer:
            writer.release()
        if mostrar:
            cv2.destroyAllWindows()

        json_path = logger.guardar_json()
        logger.guardar_grafica()
        print(f"  Eventos → {json_path}")

    return logger, cronometro.fps()


# ---------------------------------------------------------------------------
# Modo batch
# ---------------------------------------------------------------------------

def procesar_batch(
    carpeta: str,
    modelo,
    sample_rate: int       = 5,
    conf: float            = 0.5,
    mostrar: bool          = False,
    evaluar: bool          = False,
    condiciones: dict      = None,
    out_dir: str           = "experiments/resultados",
    playback_speed: float  = 1.0,
    pausar_en_alerta: bool = False,
    adaptativo_nocturno: bool = True,
    usar_bytetrack: bool = True,
) -> None:
    carpeta_path = Path(carpeta)
    videos = sorted(
        list(carpeta_path.glob("*.mp4")) +
        list(carpeta_path.glob("*.avi")) +
        list(carpeta_path.glob("*.mov"))
    )

    if not videos:
        print(f"No se encontraron videos en: {carpeta}")
        return

    print(f"Batch: {len(videos)} videos en '{carpeta}'")

    resultados_eval = []
    fps_por_video   = {}
    anotaciones     = {}

    if evaluar:
        meta_train = Path("data/dota/metadata_train.json")
        meta_val   = Path("data/dota/metadata_val.json")
        paths_exist = [str(p) for p in [meta_train, meta_val] if p.exists()]
        if paths_exist:
            anotaciones = cargar_anotaciones(*paths_exist)
            print(f"Anotaciones DoTA cargadas: {len(anotaciones)} videos")
        else:
            print("Metadata DoTA no encontrada — se omite evaluación.")
            evaluar = False

    for video_path in videos:
        logger, fps = procesar_video(
            str(video_path), modelo,
            sample_rate      = sample_rate,
            conf             = conf,
            mostrar          = mostrar,
            out_dir          = out_dir,
            playback_speed      = playback_speed,
            pausar_en_alerta    = pausar_en_alerta,
            adaptativo_nocturno = adaptativo_nocturno,
            usar_bytetrack      = usar_bytetrack,
        )
        fps_por_video[video_path.stem] = fps

        if evaluar and video_path.stem in anotaciones:
            r = evaluar_video(video_path.stem, logger.eventos, anotaciones[video_path.stem])
            resultados_eval.append(r)

    if evaluar and resultados_eval:
        generar_reporte(
            resultados_eval,
            fps_por_video = fps_por_video,
            condiciones   = condiciones or {},
            out_dir       = out_dir,
            nombre        = "reporte_batch",
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    ap = argparse.ArgumentParser(
        description="Detección automática de accidentes de tránsito"
    )
    grupo = ap.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--video", metavar="ARCHIVO",
                       help="Procesa un único video")
    grupo.add_argument("--batch", metavar="CARPETA",
                       help="Procesa todos los videos de una carpeta")

    ap.add_argument("--sample-rate", type=int, default=5, metavar="N",
                    help="Tomar 1 de cada N frames (default: 5)")
    ap.add_argument("--conf", type=float, default=0.5, metavar="F",
                    help="Umbral de confianza YOLO (default: 0.5)")
    ap.add_argument("--no-display", action="store_true",
                    help="No mostrar ventana (útil en batch)")
    ap.add_argument("--no-save-video", action="store_true",
                    help="No guardar video anotado")
    ap.add_argument("--evaluar", action="store_true",
                    help="Calcular métricas contra metadata DoTA (solo --batch)")
    ap.add_argument("--condiciones", metavar="JSON",
                    help="JSON con {video_id: condicion} para desglose ambiental")
    ap.add_argument("--out-dir", default="experiments/resultados", metavar="DIR",
                    help="Directorio de salida (default: experiments/resultados)")
    ap.add_argument("--playback-speed", type=float, default=1.0, metavar="X",
                    help="Velocidad de la ventana en vivo respecto al video "
                         "original (1.0 = tiempo real, 2.0 = 2x, 0.5 = mitad; "
                         "default: 1.0)")
    ap.add_argument("--pausar-en-alerta", action="store_true",
                    help="Pausar la ventana en vivo al detectar una colisión "
                         "(cualquier tecla para continuar); útil en demos")
    ap.add_argument("--sin-adaptativo-nocturno", action="store_true",
                    help="Desactiva el realce de contraste y la confianza "
                         "reducida en frames oscuros (Módulo 2). Útil para "
                         "medir el contraste antes/después de la mejora 5.3")
    ap.add_argument("--sin-bytetrack", action="store_true",
                    help="Desactiva la asociación en dos etapas de "
                         "SORTTracker (Módulo 3) y usa SORT de una sola "
                         "etapa. Útil para medir el contraste antes/después "
                         "de la mejora 5.2")

    return ap.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()

    print("Cargando modelo YOLOv8n...")
    modelo = cargar_modelo()

    condiciones = {}
    if args.condiciones:
        cond_path = Path(args.condiciones)
        if cond_path.exists():
            with open(cond_path, "r", encoding="utf-8") as f:
                condiciones = json.load(f)
        else:
            print(f"Archivo de condiciones no encontrado: {args.condiciones}",
                  file=sys.stderr)

    if args.video:
        procesar_video(
            args.video,
            modelo,
            sample_rate      = args.sample_rate,
            conf             = args.conf,
            mostrar          = not args.no_display,
            guardar_video    = not args.no_save_video,
            out_dir          = args.out_dir,
            playback_speed   = args.playback_speed,
            pausar_en_alerta = args.pausar_en_alerta,
            adaptativo_nocturno = not args.sin_adaptativo_nocturno,
            usar_bytetrack      = not args.sin_bytetrack,
        )
    else:
        procesar_batch(
            args.batch,
            modelo,
            sample_rate      = args.sample_rate,
            conf             = args.conf,
            mostrar          = not args.no_display,
            evaluar          = args.evaluar,
            condiciones      = condiciones,
            out_dir          = args.out_dir,
            playback_speed   = args.playback_speed,
            pausar_en_alerta = args.pausar_en_alerta,
            adaptativo_nocturno = not args.sin_adaptativo_nocturno,
            usar_bytetrack      = not args.sin_bytetrack,
        )


if __name__ == "__main__":
    main()
