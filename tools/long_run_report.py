#!/usr/bin/env python3
"""Summarise a tools/long_run.sh output directory, per minute and overall.

    python3 tools/long_run_report.py bringup/logs/long_1021_064000

Per minute: frames shown (fps), end-to-end latency p50/p99 from timing.csv (frame ready ->
landmarks / shown), hottest CPU / GPU / NPU zone, lowest big-core and GPU clock, dms RSS.
Overall: drops, RSS growth after warm-up, the whole-run model table from stats.csv.
"""
import csv
import re
import sys
from pathlib import Path


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100 * len(v)))]


def main():
    d = Path(sys.argv[1])
    timing = list(csv.DictReader(open(d / "timing.csv")))
    sysrows = list(csv.DictReader(open(d / "sys.csv")))
    log = (d / "dms.log").read_text()

    t0 = float(timing[0]["t"])
    minutes = {}
    for r in timing:
        m = int((float(r["t"]) - t0) // 60)
        e = minutes.setdefault(m, {"n": 0, "lm": [], "shown": []})
        e["n"] += 1
        e["lm"].append(float(r["track_done"]))
        e["shown"].append(float(r["shown"]))
    sysmin = {}
    for r in sysrows:
        sysmin.setdefault(int(r["s"]) // 60, []).append(r)

    print(f"{'min':>3} {'fps':>5} {'lm p50/p99':>12} {'shown p50/p99':>14} {'cpu C':>6} {'gpu C':>6} {'npu C':>6} "
          f"{'cpu4 MHz':>9} {'cpu7 MHz':>9} {'gpu MHz':>8} {'rss MB':>7}")
    for m in sorted(minutes):
        e = minutes[m]
        s = sysmin.get(m, [])
        mx = lambda k: max((float(r[k]) for r in s), default=float("nan"))
        mn = lambda k: min((float(r[k]) for r in s), default=float("nan"))
        span = 60 if m < max(minutes) else max(1e-6, float(timing[-1]["t"]) - t0 - 60 * m)
        print(f"{m:>3} {e['n'] / span:5.1f} {pct(e['lm'], 50):5.1f}/{pct(e['lm'], 99):5.1f} "
              f"{pct(e['shown'], 50):6.1f}/{pct(e['shown'], 99):6.1f} {mx('cpu_c'):6.1f} {mx('gpu_c'):6.1f} {mx('npu_c'):6.1f} "
              f"{mn('cpu4_mhz'):9.0f} {mn('cpu7_mhz'):9.0f} {mn('gpu_mhz'):8.0f} {mx('rss_mb'):7.0f}")

    done = re.search(r"done: (\d+) frames shown in ([\d.]+)s \(([\d.]+) fps\).*dropped (\d+)", log)
    if done:
        print(f"\nframes {done[1]} in {done[2]} s ({done[3]} fps), dropped {done[4]}")
    for line in log.splitlines():
        if "tracked frames" in line or "from the same frame" in line:
            print(line.strip())
    rss = [(int(r["s"]), float(r["rss_mb"])) for r in sysrows if float(r["rss_mb"]) > 0]
    warm = [v for s, v in rss if s >= 60]
    if warm:
        print(f"RSS after 1 min {warm[0]:.0f} MB, end {warm[-1]:.0f} MB, max {max(warm):.0f} MB")
    for k, name in (("cpu_c", "CPU"), ("gpu_c", "GPU"), ("npu_c", "NPU"), ("skin_c", "skin")):
        v = [float(r[k]) for r in sysrows]
        print(f"{name} temperature {v[0]:.1f} -> {v[-1]:.1f} C (max {max(v):.1f})")
    whole = log[log.find("latency, whole run"):]
    if whole:
        print("\n" + whole.split("stats:")[0].rstrip())


if __name__ == "__main__":
    main()
