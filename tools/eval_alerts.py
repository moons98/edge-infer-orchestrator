#!/usr/bin/env python3
"""Score a dms run (--csv) against hand labels: alert timing, missed and false alerts, eye
closure timing, accessory icons, presence.

    python3 tools/eval_alerts.py labels.csv run.csv [--drowsy-s 3] [--distract-s 3.5]

labels.csv, one row per labelled interval (seconds on the video's clock; `t` in the dms CSV):

    start,end,label
    12.4,16.9,closed        eyes closed (expect DROWSY at start + drowsy_s if long enough)
    30.0,34.2,away          looking off the road (DISTRACTED at start + distract_s)
    40.0,52.0,sunglasses    worn (also glasses, mask): icon expected on at start + 1 s
    55.0,60.0,absent        driver out of the frame: NOT PRESENT at start + 3 s

Intervals shorter than the alarm time must not raise an alert (counted as correct rejections).
An alert is matched to a label of its kind if it comes on between the label start and its end
plus --slack; any other alert onset is a false alert. Euro NCAP allows +-0.2 s on warning time.
"""
import argparse
import csv
import sys


def onsets(rows, pred):
    """Times where pred(row) turns true."""
    out, prev = [], False
    for r in rows:
        cur = pred(r)
        if cur and not prev:
            out.append(float(r["t"]))
        prev = cur
    return out


def offsets(rows, pred):
    out, prev = [], False
    for r in rows:
        cur = pred(r)
        if prev and not cur:
            out.append(float(r["t"]))
        prev = cur
    return out


def first_in(times, lo, hi):
    return next((t for t in times if lo <= t <= hi), None)


def rel(x, base):
    return None if x is None else x - base


def fmt(v):
    return "-" if v is None else f"{v:+.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("run")
    ap.add_argument("--drowsy-s", type=float, default=3.0)
    ap.add_argument("--distract-s", type=float, default=3.5)
    ap.add_argument("--accessory-s", type=float, default=1.0, help="icon debounce")
    ap.add_argument("--presence-s", type=float, default=3.0)
    ap.add_argument("--slack", type=float, default=1.0, help="seconds after a label end an alert may still match it")
    ap.add_argument("--tol", type=float, default=0.2, help="timing tolerance for the pass column")
    a = ap.parse_args()

    labels = [(float(r["start"]), float(r["end"]), r["label"].strip()) for r in csv.DictReader(open(a.labels))]
    rows = list(csv.DictReader(open(a.run)))
    if not rows:
        sys.exit("empty run CSV")

    alert_on = {k: onsets(rows, lambda r, k=k: r["alert"] == k) for k in ("DROWSY", "DISTRACTED")}
    kinds = {"closed": ("DROWSY", a.drowsy_s), "away": ("DISTRACTED", a.distract_s)}
    matched = {k: set() for k in alert_on}
    errors, results = [], []
    n_expected = n_hit = n_reject = n_short = 0

    print("alerts")
    print(f"  {'label':<10} {'start':>7} {'end':>7} {'expected':>9} {'alert at':>9} {'error':>7}  result")
    for s, e, lab in labels:
        if lab not in kinds:
            continue
        kind, alarm = kinds[lab]
        hit = first_in(alert_on[kind], s, e + a.slack)
        if hit is not None:
            matched[kind].add(hit)
        if e - s >= alarm:
            n_expected += 1
            exp = s + alarm
            err = None if hit is None else hit - exp
            ok = err is not None and abs(err) <= a.tol
            n_hit += hit is not None
            if err is not None:
                errors.append(err)
            res = "MISSED" if hit is None else ("ok" if ok else "late" if err > 0 else "early")
            print(f"  {lab:<10} {s:7.2f} {e:7.2f} {exp:9.2f} {fmt(hit) if hit is None else f'{hit:9.2f}':>9} {fmt(err):>7}  {res}")
        else:
            n_short += 1
            n_reject += hit is None
            print(f"  {lab:<10} {s:7.2f} {e:7.2f} {'(short)':>9} {'-' if hit is None else f'{hit:.2f}':>9} {'':>7}  "
                  f"{'ok (no alert)' if hit is None else 'FALSE (too short)'}")

    false = [(k, t) for k, ts in alert_on.items() for t in ts if t not in matched[k]]
    for k, t in sorted(false, key=lambda x: x[1]):
        print(f"  false alert {k} at {t:.2f}")

    print("\neye closure (state CLOSED vs label)")
    closed_on = onsets(rows, lambda r: r["state"] == "CLOSED")
    closed_off = offsets(rows, lambda r: r["state"] == "CLOSED")
    c_err_on, c_err_off = [], []
    for s, e, lab in labels:
        if lab != "closed":
            continue
        on = first_in(closed_on, s - 0.5, e)
        off = first_in(closed_off, e - 0.5, e + 1.5)
        if on is not None:
            c_err_on.append(on - s)
        if off is not None:
            c_err_off.append(off - e)
        print(f"  {s:7.2f}-{e:7.2f}  CLOSED from {fmt(rel(on, s))} s, OPEN again {fmt(rel(off, e))} s")

    print("\naccessories (icon vs label + debounce)")
    for item in ("glasses", "sunglasses", "mask"):
        col = f"{item}_on"
        on_t = onsets(rows, lambda r: r[col] == "1")
        off_t = offsets(rows, lambda r: r[col] == "1")
        for s, e, lab in labels:
            if lab != item:
                continue
            on = first_in(on_t, s - 0.5, e)
            off = first_in(off_t, e - 0.5, e + 3)
            print(f"  {item:<10} {s:7.2f}-{e:7.2f}  on {fmt(rel(on, s + a.accessory_s))} s, "
                  f"off {fmt(rel(off, e + a.accessory_s))} s (vs label + {a.accessory_s:.0f} s)")
        lab_spans = [(s, e) for s, e, lab in labels if lab == item]
        stray = [t for t in on_t if not any(s - 0.5 <= t <= e for s, e in lab_spans)]
        for t in stray:
            print(f"  {item:<10} icon on at {t:.2f} with no label")

    print("\npresence")
    gone = onsets(rows, lambda r: r["present"] == "0")
    back = onsets(rows, lambda r: r["present"] == "1")
    for s, e, lab in labels:
        if lab != "absent":
            continue
        g = first_in(gone, s, e + 1)
        b = first_in(back, e, e + 10)
        print(f"  {s:7.2f}-{e:7.2f}  NOT PRESENT {fmt(rel(g, s + a.presence_s))} s, PRESENT again "
              f"{fmt(rel(b, e + a.presence_s))} s (vs label + {a.presence_s:.0f} s)")

    print("\nsummary")
    print(f"  alerts expected {n_expected}, raised {n_hit}, missed {n_expected - n_hit}, false {len(false)}; "
          f"short intervals {n_short}, correctly ignored {n_reject}")
    if errors:
        within = sum(abs(x) <= a.tol for x in errors)
        print(f"  alert timing error mean {sum(errors) / len(errors):+.3f} s, max |{max(abs(x) for x in errors):.3f}| s, "
              f"{within}/{len(errors)} within +-{a.tol} s")
    if c_err_on:
        print(f"  eye closure start error mean {sum(c_err_on) / len(c_err_on):+.3f} s (includes the debounce)")
    if c_err_off:
        print(f"  eye opening error mean {sum(c_err_off) / len(c_err_off):+.3f} s")


if __name__ == "__main__":
    main()
