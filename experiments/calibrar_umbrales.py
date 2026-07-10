"""
experiments/calibrar_umbrales.py — Barrido de umbrales del Módulo 4
(Tier 2 de la refactorización) sobre un subconjunto de ajuste real de DoTA.

Selecciona de forma determinista 60 videos de ajuste + 15 de validación +
15 de prueba final (reservados, NO usados aquí) entre los videos DoTA
descargados localmente en data/dota/frames/, estratificados por día/noche
(campo "night" de las anotaciones individuales en data/dota/annotations/).

No se filtra por anomaly_class: DoTA etiqueta anomalías de tránsito en
general (viraje evasivo, cambio de carril, frenado súbito, casi-choque),
no exclusivamente colisiones con contacto físico entre vehículos, que es
lo único que el Módulo 4 (basado en IoU) puede detectar. El recall medido
aquí está por lo tanto acotado por la fracción de anomalías del dataset
que sí involucran contacto — se documenta como limitación conocida.

Uso:
    python experiments/calibrar_umbrales.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import procesar_video
from modules.deteccion import cargar_modelo
from utils.metrics import cargar_anotaciones, evaluar_video, calcular_metricas

RAIZ            = Path(__file__).resolve().parents[1]
FRAMES_DIR      = RAIZ / "data" / "dota" / "frames"
ANOTACIONES_DIR = RAIZ / "data" / "dota" / "annotations"
OUT_DIR         = RAIZ / "experiments" / "resultados"
TMP_DIR         = OUT_DIR / "_calibracion_tmp"

N_AJUSTE     = 60
N_VALIDACION = 15
N_PRUEBA     = 15

# Umbrales vigentes tras Tier 1 (modules/analisis.py) — punto de partida.
BASELINE = {
    "iou_umbral":          0.05,
    "caida_velocidad":     0.30,
    "cambio_direccion":    20.0,
    "frames_consecutivos": 2,
}

# Barrido tipo "coordinate descent": se varía un parámetro a la vez sobre
# el baseline, en vez de una malla completa (36 combinaciones → 8), para
# mantener el costo de cómputo acotado (~25-30 min sobre 60 videos).
COMBOS = [
    dict(BASELINE),
    {**BASELINE, "iou_umbral": 0.10},
    {**BASELINE, "iou_umbral": 0.20},
    {**BASELINE, "caida_velocidad": 0.20},
    {**BASELINE, "caida_velocidad": 0.45},
    {**BASELINE, "cambio_direccion": 15.0},
    {**BASELINE, "cambio_direccion": 30.0},
    {**BASELINE, "frames_consecutivos": 3},
]


def _cargar_night(video_id: str) -> bool | None:
    p = ANOTACIONES_DIR / f"{video_id}.json"
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f).get("night")


def seleccionar_subsets(anotaciones: dict):
    """
    Devuelve (ajuste, validacion, prueba): listas de video_id disjuntas,
    seleccionadas deterministamente (orden alfabético) entre los videos
    DoTA con frames locales + anotación individual + ventana de anomalía
    válida, estratificadas por día/noche según la proporción del pool
    completo.
    """
    disponibles = sorted(p.name for p in FRAMES_DIR.iterdir() if p.is_dir())

    dia, noche = [], []
    for vid in disponibles:
        meta = anotaciones.get(vid)
        if meta is None:
            continue
        if not (0 <= meta["anomaly_start"] < meta["anomaly_end"] <= meta["num_frames"]):
            continue
        night = _cargar_night(vid)
        if night is None:
            continue
        (noche if night else dia).append(vid)

    total_pool = len(dia) + len(noche)
    frac_noche = len(noche) / total_pool if total_pool else 0.0

    def tomar(n):
        nonlocal dia, noche
        n_noche = round(n * frac_noche)
        n_dia = n - n_noche
        elegidos = sorted(dia[:n_dia] + noche[:n_noche])
        dia, noche = dia[n_dia:], noche[n_noche:]
        return elegidos

    ajuste     = tomar(N_AJUSTE)
    validacion = tomar(N_VALIDACION)
    prueba     = tomar(N_PRUEBA)
    return ajuste, validacion, prueba


def evaluar_combo(video_ids, modelo, umbrales, anotaciones, condiciones):
    resultados = []
    for vid in video_ids:
        carpeta = FRAMES_DIR / vid
        logger, _ = procesar_video(
            str(carpeta), modelo,
            sample_rate=1, mostrar=False, guardar_video=False,
            out_dir=str(TMP_DIR),
            umbrales_colision=umbrales,
        )
        resultados.append(evaluar_video(vid, logger.eventos, anotaciones[vid]))

    metricas_globales = calcular_metricas(
        sum(r["tp"] for r in resultados),
        sum(r["fp"] for r in resultados),
        sum(r["fn"] for r in resultados),
    )

    metricas_por_condicion = {}
    for cond in ("diurno", "nocturno"):
        sub = [r for r in resultados if condiciones.get(r["video"]) == cond]
        if sub:
            metricas_por_condicion[cond] = calcular_metricas(
                sum(r["tp"] for r in sub),
                sum(r["fp"] for r in sub),
                sum(r["fn"] for r in sub),
            )

    return metricas_globales, metricas_por_condicion, resultados


def main():
    print("Cargando modelo YOLOv8n...")
    modelo = cargar_modelo()

    anotaciones = cargar_anotaciones(
        str(RAIZ / "data/dota/metadata_train.json"),
        str(RAIZ / "data/dota/metadata_val.json"),
    )

    ajuste, validacion, prueba = seleccionar_subsets(anotaciones)
    condiciones = {vid: ("nocturno" if _cargar_night(vid) else "diurno") for vid in ajuste}

    print(f"Subconjunto de ajuste: {len(ajuste)} videos "
          f"({sum(1 for c in condiciones.values() if c == 'nocturno')} nocturno, "
          f"{sum(1 for c in condiciones.values() if c == 'diurno')} diurno)")
    print(f"Reservados (NO usados en esta calibración): "
          f"{len(validacion)} validación, {len(prueba)} prueba final")
    print(f"Barrido: {len(COMBOS)} combinaciones × {len(ajuste)} videos = "
          f"{len(COMBOS) * len(ajuste)} corridas\n")

    resultados_globales = []
    t_inicio = time.perf_counter()

    for i, combo in enumerate(COMBOS, 1):
        t0 = time.perf_counter()
        metricas, por_condicion, _ = evaluar_combo(ajuste, modelo, combo, anotaciones, condiciones)
        dt = time.perf_counter() - t0
        print(f"[{i}/{len(COMBOS)}] {combo}")
        print(f"    Global    → P={metricas['precision']:.3f} R={metricas['recall']:.3f} "
              f"F1={metricas['f1']:.3f}  (TP={metricas['tp']} FP={metricas['fp']} FN={metricas['fn']})  "
              f"[{dt:.0f}s]")
        for cond, m in por_condicion.items():
            print(f"    {cond:9s} → P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
        resultados_globales.append({
            "umbrales": combo, "metricas": metricas, "por_condicion": por_condicion,
        })

    resultados_globales.sort(key=lambda r: r["metricas"]["f1"], reverse=True)
    mejor = resultados_globales[0]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "calibracion_umbrales.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "subset_ajuste": ajuste,
            "subset_validacion_reservado": validacion,
            "subset_prueba_reservado": prueba,
            "resultados": resultados_globales,
        }, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"Tiempo total: {round(time.perf_counter() - t_inicio, 1)}s")
    print("MEJOR COMBINACIÓN (por F1 global)")
    print("=" * 60)
    print(json.dumps(mejor, indent=2, ensure_ascii=False))
    print(f"\nResultados completos → {out_path}")


if __name__ == "__main__":
    main()
