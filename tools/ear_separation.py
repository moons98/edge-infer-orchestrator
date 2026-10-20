"""EAR separation between labeled open / closed intervals of a dms --csv log.

Labels are hand-picked frame by frame from my_video (54 s, phone at dashboard height,
glasses; the eyes open briefly around 41 s and 45.8 s). Prints per-run distribution stats
and ROC AUC (closed vs open) for mean / left / right EAR.
usage: python tools/ear_separation.py run1.csv [run2.csv ...]
"""
import sys

import numpy as np
import pandas as pd

CLOSED = [(14.6, 19.9), (39.3, 40.4), (42.3, 45.3), (47.0, 51.4)]
OPEN = [(0, 5), (8, 13.5), (21, 24.5), (28, 29.5), (37.5, 38.5), (41.0, 41.8), (52.5, 54.5)]


def label(t):
    if any(a <= t < b for a, b in CLOSED):
        return "closed"
    if any(a <= t < b for a, b in OPEN):
        return "open"
    return None


def auc(neg, pos):
    """P(score_open > score_closed): 1.0 = perfectly separable by a threshold."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


for path in sys.argv[1:]:
    d = pd.read_csv(path)
    d["label"] = d.t.map(label)
    d = d.dropna(subset=["label", "ear"])
    print(f"== {path}  (open n={sum(d.label == 'open')}, closed n={sum(d.label == 'closed')})")
    for col in ["ear", "ear_l", "ear_r"]:
        o, c = d[d.label == "open"][col], d[d.label == "closed"][col]
        print(f"  {col:6} open {o.mean():.3f}±{o.std():.3f} [p5 {o.quantile(.05):.3f}]   "
              f"closed {c.mean():.3f}±{c.std():.3f} [p95 {c.quantile(.95):.3f}]   AUC {auc(c, o):.3f}")
