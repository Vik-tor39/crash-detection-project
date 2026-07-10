"""
experiments/evaluar_final.py — Evaluación final del sistema, con los
umbrales calibrados en Tier 2 (valores por defecto de modules/analisis.py),
sobre los subconjuntos de validación y prueba final de DoTA reservados por
experiments/calibrar_umbrales.py (nunca usados para elegir umbrales).

Uso:
    python experiments/evaluar_final.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import procesar_video
from modules.deteccion import cargar_modelo
from utils.metrics import cargar_anotaciones, evaluar_video, generar_reporte

RAIZ            = Path(__file__).resolve().parents[1]
FRAMES_DIR      = RAIZ / "data" / "dota" / "frames"
ANOTACIONES_DIR = RAIZ / "data" / "dota" / "annotations"
OUT_DIR         = RAIZ / "experiments" / "resultados"


def _cargar_night(video_id: str) -> bool | None:
    p = ANOTACIONES_DIR / f"{video_id}.json"
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f).get("night")


def evaluar_subset(nombre: str, video_ids: list, modelo, anotaciones: dict) -> dict:
    resultados, fps_por_video, condiciones = [], {}, {}

    for vid in video_ids:
        carpeta = FRAMES_DIR / vid
        logger, fps = procesar_video(
            str(carpeta), modelo,
            sample_rate=1, mostrar=False, guardar_video=False,
            out_dir=str(OUT_DIR / f"_eval_{nombre}_tmp"),
        )
        resultados.append(evaluar_video(vid, logger.eventos, anotaciones[vid]))
        fps_por_video[vid] = fps
        condiciones[vid] = "nocturno" if _cargar_night(vid) else "diurno"

    print(f"\n{'=' * 60}\nSUBCONJUNTO: {nombre.upper()} ({len(video_ids)} videos)\n{'=' * 60}")
    return generar_reporte(
        resultados, fps_por_video=fps_por_video, condiciones=condiciones,
        out_dir=str(OUT_DIR), nombre=f"evaluacion_{nombre}",
    )


def main():
    print("Cargando modelo YOLOv8n...")
    modelo = cargar_modelo()

    anotaciones = cargar_anotaciones(
        str(RAIZ / "data/dota/metadata_train.json"),
        str(RAIZ / "data/dota/metadata_val.json"),
    )

    calib_path = OUT_DIR / "calibracion_umbrales.json"
    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)

    validacion = calib["subset_validacion_reservado"]
    prueba     = calib["subset_prueba_reservado"]
    print(f"Validación: {len(validacion)} videos | Prueba final: {len(prueba)} videos "
          f"(reservados desde la calibración, no usados hasta ahora)")

    reporte_validacion = evaluar_subset("validacion", validacion, modelo, anotaciones)
    reporte_prueba     = evaluar_subset("prueba_final", prueba, modelo, anotaciones)

    resumen_path = OUT_DIR / "evaluacion_final_resumen.json"
    with open(resumen_path, "w", encoding="utf-8") as f:
        json.dump({
            "validacion": reporte_validacion,
            "prueba_final": reporte_prueba,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nResumen final → {resumen_path}")


if __name__ == "__main__":
    main()
