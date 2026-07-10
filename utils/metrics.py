"""
utils/metrics.py — Evaluación cuantitativa del sistema de detección.

Nivel de granularidad: EVENTO por video.
  TP : al menos una alerta cae dentro de [anomaly_start, anomaly_end]
  FP : cada alerta que cae FUERA de esa ventana
  FN : video anotado sin ninguna alerta en la ventana

El metadata de DoTA no incluye condición ambiental; se acepta un dict
opcional {video_id: "diurno"|"nocturno"|"adverso"} para desglosar por
condición. Si no se provee, todos los videos se agrupan bajo "todos".
"""

import json
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict


# ---------------------------------------------------------------------------
# Carga de anotaciones
# ---------------------------------------------------------------------------

def cargar_anotaciones(*metadata_paths: str) -> dict[str, dict]:
    """
    Carga uno o más archivos metadata_*.json de DoTA.

    Returns:
        {video_id: {"anomaly_start": int, "anomaly_end": int,
                    "anomaly_class": str, "num_frames": int, "subset": str}}
    """
    anotaciones = {}
    for path in metadata_paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Metadata no encontrada: {path}")
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        anotaciones.update(data)
    return anotaciones


# ---------------------------------------------------------------------------
# Evaluación por video
# ---------------------------------------------------------------------------

def evaluar_video(
    video_id: str,
    eventos: list[dict],
    anotacion: dict,
) -> dict:
    """
    Compara las alertas detectadas contra la anotación ground-truth de un video.

    Args:
        video_id  : nombre del video (sin extensión), clave en el metadata
        eventos   : lista de dicts del AlertaLogger para ese video
                    (cada dict tiene al menos {"frame": int})
        anotacion : entrada del metadata para ese video_id

    Returns:
        {"video": str, "tp": int, "fp": int, "fn": int,
         "alertas_total": int, "anomaly_start": int, "anomaly_end": int}
    """
    inicio = anotacion["anomaly_start"]
    fin    = anotacion["anomaly_end"]

    frames_alerta = [e["frame"] for e in eventos]

    alertas_en_ventana  = [f for f in frames_alerta if inicio <= f <= fin]
    alertas_fuera       = [f for f in frames_alerta if not (inicio <= f <= fin)]

    tp = 1 if alertas_en_ventana else 0
    fn = 1 - tp
    fp = len(alertas_fuera)

    return {
        "video":         video_id,
        "tp":            tp,
        "fp":            fp,
        "fn":            fn,
        "alertas_total": len(frames_alerta),
        "anomaly_start": inicio,
        "anomaly_end":   fin,
        "anomaly_class": anotacion.get("anomaly_class", ""),
    }


# ---------------------------------------------------------------------------
# Métricas agregadas
# ---------------------------------------------------------------------------

def calcular_metricas(tp: int, fp: int, fn: int) -> dict:
    """Precision, Recall y F1 a partir de conteos agregados."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1":        round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
    }


# ---------------------------------------------------------------------------
# Medición de FPS
# ---------------------------------------------------------------------------

class CronometroFPS:
    """Mide el FPS efectivo del pipeline frame a frame."""

    def __init__(self):
        self._tiempos: list[float] = []
        self._t0: float | None = None

    def iniciar_frame(self):
        self._t0 = time.perf_counter()

    def finalizar_frame(self):
        if self._t0 is not None:
            self._tiempos.append(time.perf_counter() - self._t0)
            self._t0 = None

    def fps(self) -> float:
        if not self._tiempos:
            return 0.0
        return round(1.0 / float(np.mean(self._tiempos)), 2)

    def reset(self):
        self._tiempos.clear()
        self._t0 = None


# ---------------------------------------------------------------------------
# Reporte completo
# ---------------------------------------------------------------------------

def generar_reporte(
    resultados: list[dict],
    fps_por_video: dict[str, float] | None = None,
    condiciones: dict[str, str] | None = None,
    out_dir: str = "experiments/resultados",
    nombre: str = "reporte",
) -> dict:
    """
    Agrega resultados por video y genera reporte global + por condición.

    Args:
        resultados     : lista de dicts de evaluar_video()
        fps_por_video  : {video_id: fps} medido durante inferencia
        condiciones    : {video_id: "diurno"|"nocturno"|"adverso"}
                         Si None, todos se agrupan bajo "todos"
        out_dir        : directorio donde guardar JSON y gráficas
        nombre         : prefijo del archivo de salida

    Returns:
        dict con métricas globales y por condición
    """
    fps_por_video = fps_por_video or {}
    condiciones   = condiciones   or {}

    # Agrupar por condición
    grupos: dict[str, list[dict]] = defaultdict(list)
    for r in resultados:
        cond = condiciones.get(r["video"], "todos")
        grupos[cond].append(r)
        if cond != "todos":
            grupos["todos"].append(r)

    reporte: dict = {"por_condicion": {}}

    for cond, items in grupos.items():
        tp = sum(i["tp"] for i in items)
        fp = sum(i["fp"] for i in items)
        fn = sum(i["fn"] for i in items)
        metricas = calcular_metricas(tp, fp, fn)

        fps_vals = [fps_por_video[i["video"]] for i in items if i["video"] in fps_por_video]
        metricas["fps_medio"] = round(float(np.mean(fps_vals)), 2) if fps_vals else None
        metricas["n_videos"]  = len({i["video"] for i in items})

        reporte["por_condicion"][cond] = metricas

    reporte["detalle_videos"] = resultados

    # Guardar JSON
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_file = out_path / f"{nombre}.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)

    # Gráfica de barras por condición
    _grafica_metricas(reporte["por_condicion"], out_path / f"{nombre}_metricas.png")

    _imprimir_reporte(reporte)
    return reporte


def _grafica_metricas(por_condicion: dict, out_path: Path) -> None:
    condiciones = [c for c in por_condicion if c != "todos"]
    if not condiciones:
        condiciones = list(por_condicion.keys())

    metricas_keys = ["precision", "recall", "f1"]
    x = np.arange(len(condiciones))
    ancho = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Barras de precisión/recall/F1
    ax = axes[0]
    for i, m in enumerate(metricas_keys):
        vals = [por_condicion[c].get(m, 0) for c in condiciones]
        ax.bar(x + i * ancho, vals, ancho, label=m.capitalize())
    ax.set_xticks(x + ancho)
    ax.set_xticklabels(condiciones)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 por condición")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # FPS por condición
    ax2 = axes[1]
    fps_vals = [por_condicion[c].get("fps_medio") or 0 for c in condiciones]
    bars = ax2.bar(condiciones, fps_vals, color="steelblue")
    ax2.set_ylabel("FPS medio")
    ax2.set_title("FPS por condición ambiental")
    ax2.bar_label(bars, fmt="%.1f", padding=2)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _imprimir_reporte(reporte: dict) -> None:
    print("\n" + "=" * 55)
    print("REPORTE DE EVALUACIÓN")
    print("=" * 55)
    for cond, m in reporte["por_condicion"].items():
        fps_str = f"{m['fps_medio']} fps" if m["fps_medio"] is not None else "—"
        print(f"\n  [{cond.upper()}]  ({m['n_videos']} videos)")
        print(f"    Precision : {m['precision']:.4f}")
        print(f"    Recall    : {m['recall']:.4f}")
        print(f"    F1        : {m['f1']:.4f}")
        print(f"    TP/FP/FN  : {m['tp']} / {m['fp']} / {m['fn']}")
        print(f"    FPS medio : {fps_str}")
    print("=" * 55 + "\n")


# ---------------------------------------------------------------------------
# Prueba independiente
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    # Busca todos los eventos JSON en experiments/resultados/
    resultados_dir = Path("experiments/resultados")
    eventos_files  = list(resultados_dir.glob("*_eventos.json"))

    if not eventos_files:
        print("No hay archivos *_eventos.json en experiments/resultados/")
        sys.exit(0)

    # Carga anotaciones DoTA
    anotaciones = cargar_anotaciones(
        "data/dota/metadata_train.json",
        "data/dota/metadata_val.json",
    )

    resultados = []
    for ef in eventos_files:
        with open(ef, "r", encoding="utf-8") as f:
            eventos = json.load(f)

        # Infiere video_id del nombre del archivo (<video_id>_<stamp>_eventos.json)
        video_id = ef.stem.rsplit("_", 2)[0]

        if video_id not in anotaciones:
            print(f"[SKIP] {video_id} — no está en el metadata")
            continue

        r = evaluar_video(video_id, eventos, anotaciones[video_id])
        resultados.append(r)
        print(f"  {video_id}: TP={r['tp']} FP={r['fp']} FN={r['fn']}")

    if resultados:
        generar_reporte(resultados, nombre="evaluacion_prueba")
    else:
        print("Ningún video coincidió con el metadata.")
