"""
diagnostico.py — Muestra señales cinemáticas frame a frame para calibrar umbrales.
Uso: python diagnostico.py --video VIDEO [--sample-rate N]
"""
import argparse
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict, deque

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.ingesta     import leer_video
from modules.deteccion   import cargar_modelo, detectar_vehiculos
from modules.seguimiento import SORTTracker

VENTANA = 10


def _centro(bbox):
    return np.array([(bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2], dtype=np.float32)

def _iou(a, b):
    xa=max(a[0],b[0]); ya=max(a[1],b[1]); xb=min(a[2],b[2]); yb=min(a[3],b[3])
    inter=max(0,xb-xa)*max(0,yb-ya)
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-6)

def _angulo(v1, v2):
    n1,n2=np.linalg.norm(v1),np.linalg.norm(v2)
    if n1<1e-6 or n2<1e-6: return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1,v2)/(n1*n2),-1,1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--sample-rate", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.5)
    args = ap.parse_args()

    modelo  = cargar_modelo()
    tracker = SORTTracker()

    centros  = defaultdict(lambda: deque(maxlen=VENTANA+1))
    velocidades = defaultdict(lambda: deque(maxlen=VENTANA))

    max_iou   = 0.0
    max_caida = 0.0
    max_ang   = 0.0

    print(f"\nDiagnóstico: {args.video}  (sample_rate={args.sample_rate})\n")
    print(f"{'Frame':>6} | {'Tracks':>6} | {'IoU_max':>8} | {'Caida_vel%':>10} | {'Ang_max°':>9}")
    print("-" * 55)

    for frame_idx, frame in leer_video(args.video, args.sample_rate):
        dets   = detectar_vehiculos(frame, modelo, args.conf)
        tracks = tracker.update(dets)

        # Actualizar historial
        for t in tracks:
            tid    = int(t[4])
            centro = _centro(t[:4])
            centros[tid].append(centro)
            hist = centros[tid]
            vel  = float(np.linalg.norm(hist[-1]-hist[-2])) if len(hist)>=2 else 0.0
            velocidades[tid].append(vel)

        # Calcular señales entre pares
        ids  = [int(t[4]) for t in tracks]
        iou_max   = 0.0
        caida_max = 0.0
        ang_max   = 0.0

        for i in range(len(tracks)):
            for j in range(i+1, len(tracks)):
                iou = _iou(tracks[i,:4], tracks[j,:4])
                iou_max = max(iou_max, iou)

            tid = ids[i]
            hist_v = velocidades[tid]
            if len(hist_v) >= 2:
                vel_actual  = hist_v[-1]
                promedio    = float(np.mean(list(hist_v)[:-1]))
                if promedio > 1.0:
                    caida = max(0.0, (promedio - vel_actual) / promedio)
                    caida_max = max(caida_max, caida)

            hist_c = centros[tid]
            if len(hist_c) >= 3:
                v1 = hist_c[-2]-hist_c[-3]
                v2 = hist_c[-1]-hist_c[-2]
                ang_max = max(ang_max, _angulo(v1, v2))

        max_iou   = max(max_iou,   iou_max)
        max_caida = max(max_caida, caida_max)
        max_ang   = max(max_ang,   ang_max)

        if frame_idx % (args.sample_rate * 10) == 0 or iou_max > 0.1:
            print(f"{frame_idx:>6} | {len(tracks):>6} | {iou_max:>8.3f} | "
                  f"{caida_max*100:>9.1f}% | {ang_max:>8.1f}°")

    print("\n" + "=" * 55)
    print("MÁXIMOS OBSERVADOS EN TODO EL VIDEO:")
    print(f"  IoU máximo           : {max_iou:.3f}   (umbral actual: 0.30)")
    print(f"  Caída velocidad máx  : {max_caida*100:.1f}%  (umbral actual: 60%)")
    print(f"  Ángulo cambio máx    : {max_ang:.1f}°  (umbral actual: 30°)")
    print("=" * 55)


if __name__ == "__main__":
    main()
