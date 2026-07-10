"""
experiments/comparar_mejora_5_3.py — Contraste antes/después de la mejora
5.3 (mitigación de degradación nocturna en el Módulo 2: realce de contraste
CLAHE + confianza reducida en frames oscuros, ver informe_entregable2.md
sección 5.3) sobre los subconjuntos de validación y prueba final reservados.

"Antes"   = adaptativo_nocturno=False (comportamiento previo a la mejora)
"Después" = adaptativo_nocturno=True  (comportamiento actual por defecto)

Ambos modos se evalúan en la misma corrida, sobre los mismos videos y con
los mismos umbrales del Módulo 4, para que el único factor que cambie entre
"antes" y "después" sea la mejora 5.3.

Uso:
    python experiments/comparar_mejora_5_3.py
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
                    adaptativo_nocturno: bool) -> dict:
    resultados, fps_por_video, condiciones = [], {}, {}

    for vid in video_ids:
        carpeta = FRAMES_DIR / vid
        logger, fps = procesar_video(
            str(carpeta), modelo,
            sample_rate=1, mostrar=False, guardar_video=False,
            out_dir=str(OUT_DIR / f"_cmp53_{nombre}_tmp"),
            adaptativo_nocturno=adaptativo_nocturno,
        )
        resultados.append(evaluar_video(vid, logger.eventos, anotaciones[vid]))
        fps_por_video[vid] = fps
        condiciones[vid] = "nocturno" if _cargar_night(vid) else "diurno"

    etiqueta = "despues_5_3" if adaptativo_nocturno else "antes_5_3"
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
        antes    = evaluar_subset(nombre, video_ids, modelo, anotaciones, adaptativo_nocturno=False)
        despues  = evaluar_subset(nombre, video_ids, modelo, anotaciones, adaptativo_nocturno=True)
        resumen[nombre] = {"antes_5_3": antes, "despues_5_3": despues}

    resumen_path = OUT_DIR / "comparacion_mejora_5_3.json"
    with open(resumen_path, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}\nRESUMEN COMPARATIVO ANTES / DESPUÉS — MEJORA 5.3\n{'=' * 60}")
    for nombre, r in resumen.items():
        a, d = r["antes_5_3"]["por_condicion"], r["despues_5_3"]["por_condicion"]
        print(f"\n[{nombre.upper()}]")
        for cond in ("diurno", "nocturno", "todos"):
            if cond not in a or cond not in d:
                continue
            ma, md = a[cond], d[cond]
            print(f"  {cond:9s}  ANTES:   P={ma['precision']:.3f} R={ma['recall']:.3f} F1={ma['f1']:.3f}  "
                  f"TP/FP/FN={ma['tp']}/{ma['fp']}/{ma['fn']}")
            print(f"  {'':9s}  DESPUÉS: P={md['precision']:.3f} R={md['recall']:.3f} F1={md['f1']:.3f}  "
                  f"TP/FP/FN={md['tp']}/{md['fp']}/{md['fn']}")

    print(f"\nResumen completo → {resumen_path}")


if __name__ == "__main__":
    main()
