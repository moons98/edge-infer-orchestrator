"""Pick One Euro parameters from two dms --csv runs (my_video, my_video2 labels hard-coded).

Jitter = RMS frame-to-frame change in still, frontal windows; lag = shift that best aligns the
filtered signal with the raw one during head turns.
usage: python tools/euro_tune.py my_video.csv my_video2.csv
"""
import csv, math, sys
import numpy as np

class OneEuro:
    def __init__(s, mc, beta, dc=1.0): s.mc, s.beta, s.dc = mc, beta, dc; s.x = s.dx = s.t = None
    @staticmethod
    def a(dt, fc): r = 2 * math.pi * fc * dt; return r / (r + 1)
    def __call__(s, t, x):
        if s.t is None or t - s.t > 0.5: s.t, s.x, s.dx = t, x, 0.0; return x
        dt = t - s.t; s.t = t
        dx = (x - s.x) / dt if dt > 0 else 0
        s.dx = s.dx + s.a(dt, s.dc) * (dx - s.dx)
        fc = s.mc + s.beta * abs(s.dx)
        s.x = s.x + s.a(dt, fc) * (x - s.x)
        return s.x

def load(f):
    R = list(csv.DictReader(open(f)))
    return [(float(r['t']), {k: float(r[k + '_raw']) for k in ('head_yaw', 'head_pitch', 'gaze_yaw', 'gaze_pitch') if r[k + '_raw']}) for r in R]

V1, V2 = load(sys.argv[1]), load(sys.argv[2])
still = [(V1, 8, 11), (V1, 52.5, 54.5), (V2, 11.5, 13.5), (V2, 5.5, 6.4)]
turns = [(V1, 4.5, 8.5), (V1, 24, 28.5)]

def run(V, key, mc, beta):
    f = OneEuro(mc, beta); out = []
    for t, d in V:
        if key in d: out.append((t, d[key], f(t, d[key])))
        else: f.t = None
    return out

def jitter(key, mc, beta):
    s_raw, s_f = [], []
    for V, a, b in still:
        o = [x for x in run(V, key, mc, beta) if a <= x[0] < b]
        s_raw.append(np.sqrt(np.mean(np.diff([x[1] for x in o])**2))); s_f.append(np.sqrt(np.mean(np.diff([x[2] for x in o])**2)))
    return np.mean(s_raw), np.mean(s_f)

def lag_ms(key, mc, beta):
    ls = []
    for V, a, b in turns:
        o = [x for x in run(V, key, mc, beta) if a <= x[0] < b]
        r = np.array([x[1] for x in o]); f = np.array([x[2] for x in o])
        best = min(range(0, 15), key=lambda k: np.mean((f[k:] - r[:len(r) - k]) ** 2))
        ls.append(best / 30 * 1000)
    return np.mean(ls)


for key in ['head_yaw','head_pitch','gaze_yaw','gaze_pitch']:
    for mc in [0.3, 0.5, 1.0]:
        for beta in [0.0, 0.01, 0.03, 0.1]:
            jr, jf = jitter(key, mc, beta)
            print(f"{key:10s} mc={mc:3.1f} beta={beta:4.2f}  frame jitter {jr:5.2f} -> {jf:5.2f} deg ({100*(1-jf/jr):3.0f}% less)  turn lag {lag_ms(key, mc, beta):4.0f} ms")
