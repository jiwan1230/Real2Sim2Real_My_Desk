"""Per loop object (loop_objects.VARIANTS), where the car-key skill breaks: data/loops/pick_<v>.json and
hang_<v>.json from chain10.sh. Perception (not found, look unreachable, re-stage asked, ring fit RMS, top wire
error), the pick with the privileged and the perceived ring, and the hang (branch A).

    python loop_baseline_table.py [--dir data/loops] [--prefix pickL_]    # --loop runs (chain11)
"""
import argparse
import json
from pathlib import Path

import numpy as np

import loop_objects


def pick_row(r):
    ok = [e for e in r if not e.get("rejected") and "perceived" in e]
    med = lambda k: float(np.median([e[k] for e in ok if k in e])) if any(k in e for e in ok) else float("nan")
    return dict(scenes=len(r), rejected=sum(bool(e.get("rejected")) for e in r),
                not_found=sum(bool(e.get("not_found")) for e in r), unreachable=sum(bool(e.get("look_unreachable")) for e in r),
                run=len(ok), restage=sum(e["restage"] for e in ok), rms_px=med("rms_px"), top_mm=med("top_err_mm"),
                axis_deg=med("axis_err_deg"), curve_mm=med("curve_err_mm"),
                priv=sum(e["privileged"]["success"] for e in ok),
                perc=sum(e["perceived"]["success"] for e in ok), abstain=sum(e["perceived"]["abstain"] for e in ok),
                states={s: sum(e["ring_state"] == s for e in ok) for s in ("stand", "tilt", "flat")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(loop_objects.ROOT / "data/loops"))
    ap.add_argument("--prefix", default="pick_")
    a = ap.parse_args()
    D = Path(a.dir)
    print(f"{'object':22s} {'run':>4s} {'nf':>3s} {'unr':>3s} {'rstg':>4s} {'rms':>5s} {'top mm':>6s} {'axis':>5s} {'curve':>5s} "
          f"{'priv':>5s} {'perc':>5s} {'abst':>4s}  stand/tilt/flat  {'hang A':>7s}")
    for v in loop_objects.VARIANTS:
        f = D / f"{a.prefix}{v}.json"
        if not f.exists():
            continue
        p = pick_row(json.load(open(f)))
        h = D / f"{a.prefix.replace('pick', 'hang')}{v}.json"
        hang = "-"
        if h.exists():
            s = [e["A"] for e in json.load(open(h)) if "A" in e]
            hang = f"{sum(x['after'] for x in s)}/{len(s)}"
        s = p["states"]
        print(f"{v:22s} {p['run']:4d} {p['not_found']:3d} {p['unreachable']:3d} {p['restage']:4d} {p['rms_px']:5.2f} "
              f"{p['top_mm']:6.1f} {p['axis_deg']:5.1f} {p['curve_mm']:5.2f} {p['priv']:2d}/{p['run']:<2d} {p['perc']:2d}/{p['run']:<2d} {p['abstain']:4d}"
              f"  {s['stand']:2d}/{s['tilt']:2d}/{s['flat']:2d}        {hang:>7s}")


if __name__ == "__main__":
    main()
