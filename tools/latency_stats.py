"""Latency percentiles per job from dms --trace files.

usage: python tools/latency_stats.py run1.json [run2.json ...]
Prints one row per run: p50 / p99 / max (ms) of each job, plus frame->landmarks (e2e).
"""
import json
import sys
from collections import defaultdict

JOBS = ["frame->landmarks", "landmark", "blazeface", "blendshape", "face_attrib", "overlay", "record", "display"]


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))] if v else float("nan")


rows = []
for path in sys.argv[1:]:
    ev = json.load(open(path))["traceEvents"]
    dur = defaultdict(list)
    for e in ev:
        if e["ph"] == "X":
            dur[e["name"]].append(e["dur"] / 1e3)
    rows.append((path, dur))

print(f"{'run':28s}" + "".join(f"{j[:16]:>22s}" for j in JOBS))
print(f"{'':28s}" + "".join(f"{'p50 / p99 / max':>22s}" for _ in JOBS))
for path, dur in rows:
    name = path.rsplit("/", 1)[-1].removesuffix(".json")
    cells = []
    for j in JOBS:
        v = dur.get(j, [])
        cells.append(f"{pct(v, 50):6.1f}/{pct(v, 99):6.1f}/{max(v) if v else float('nan'):6.1f}" if v else f"{'-':>20s}")
    print(f"{name:28s}" + "".join(f"{c:>22s}" for c in cells))
