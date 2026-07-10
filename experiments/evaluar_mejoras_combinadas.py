"""
experiments/evaluar_mejoras_combinadas.py — Contraste antes/después con las
dos mejoras implementadas (5.2 ByteTrack + 5.3 detección nocturna) activas
simultáneamente, para el informe final del Entregable 3.

"Antes"   = usar_bytetrack=False, adaptativo_nocturno=False (estado del Entregable 2)
"Después" = usar_bytetrack=True,  adaptativo_nocturno=True  (estado actual por defecto)

Uso:
    python experiments/evaluar_mejoras_combinadas.py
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


def evaluar_subset(nombre: str, video_ids: list, modelo, anotaciones: dict,
                    usar_bytetrack: bool, adaptativo_nocturno: bool) -> dict:
    resultados, fps_por_video, condiciones = [], {}, {}

    for vid in video_ids:
        carpeta = FRAMES_DIR / vid
        logger, fps = procesar_video(
            str(carpeta), modelo,
            sample_rate=1, mostrar=False, guardar_video=False,
            out_dir=str(OUT_DIR / f"_cmpfinal_{nombre}_tmp"),
            usar_bytetrack=usar_bytetrack,
            adaptativo_nocturno=adaptativo_nocturno,
        )
        resultados.append(evaluar_video(vid, logger.eventos, anotaciones[vid]))
        fps_por_video[vid] = fps
        condiciones[vid] = "nocturno" if _cargar_night(vid) else "diurno"

    etiqueta = "despues_final" if usar_bytetrack else "antes_final"
    print(f"\n{'=' * 60}\n{etiqueta.upper()} — {nombre.upper()} ({len(video_ids)} videos)\n{'=' * 60}")
    return generar_reporte(
        resultados, fps_por_video=fps_por_video, condiciones=condiciones,
        out_dir=str(OUT_DIR), nombre=f"{etiqueta}_{nombre}",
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

    subsets = {
        "validacion": calib["subset_validacion_reservado"],
        "prueba_final": calib["subset_prueba_reservado"],
    }

    resumen = {}
    for nombre, video_ids in subsets.items():
        antes = evaluar_subset(nombre, video_ids, modelo, anotaciones,
                                usar_bytetrack=False, adaptativo_nocturno=False)
        despues = evaluar_subset(nombre, video_ids, modelo, anotaciones,
                                  usar_bytetrack=True, adaptativo_nocturno=True)
        resumen[nombre] = {"antes_final": antes, "despues_final": despues}

    resumen_path = OUT_DIR / "comparacion_final_combinada.json"
    with open(resumen_path, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}\nRESUMEN COMPARATIVO ANTES / DESPUÉS — MEJORAS COMBINADAS (5.2 + 5.3)\n{'=' * 60}")
    for nombre, r in resumen.items():
        a, d = r["antes_final"]["por_condicion"], r["despues_final"]["por_condicion"]
        print(f"\n[{nombre.upper()}]")
        for cond in ("diurno", "nocturno", "todos"):
            if cond not in a or cond not in d:
                continue
            ma, md = a[cond], d[cond]
            print(f"  {cond:9s}  ANTES:   P={ma['precision']:.3f} R={ma['recall']:.3f} F1={ma['f1']:.3f}  "
                  f"TP/FP/FN={ma['tp']}/{ma['fp']}/{ma['fn']}  FPS={ma['fps_medio']}")
            print(f"  {'':9s}  DESPUÉS: P={md['precision']:.3f} R={md['recall']:.3f} F1={md['f1']:.3f}  "
                  f"TP/FP/FN={md['tp']}/{md['fp']}/{md['fn']}  FPS={md['fps_medio']}")

    print(f"\nResumen completo → {resumen_path}")


if __name__ == "__main__":
    main()
