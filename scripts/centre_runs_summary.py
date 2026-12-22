"""Every grasp try (centre, across, flat) of the real runs in one table, with the hang that followed (--hook): per fit the ring's up angle, which way its face looks against the
robot base, the plan (old lean/yaw or aligned theta/psi), the jaw right after the close and after the lift, and a photo
sheet (bottom, closed, after) per run.

    python centre_runs_summary.py 1222_1940 1222_2011 1222_2126 ...
Writes data/centre_grasp/real_runs/summary.json, summary.md and sheet_<run>.jpg.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PICK = ROOT / "real/pick"
OUT = ROOT / "data/centre_grasp/real_runs"
BASE = np.array([0.026, -0.194])                     # the robot base on the desk (real-piper-setup, 1221b)
EMPTY_UM = 500                                       # the empty gripper closes to 0.20-0.30 mm
ALIGNED_FROM = "1222_2126"                           # the first run with aligned_pose (a no-plan fit counts for its design)


def load(p):
    return json.load(open(p)) if p.exists() else None


def hang_of(d, n):
    """The hang try that followed the pick whose after photo is n - 1 (hangtry_NN.json, real_pick --hook)."""
    h = load(d / f"hangtry_{n:02d}.json")
    if h is None:
        return dict(hook=None, hang_stage=None, hung=None, p_hang=None)
    return dict(hook=h["hook"], hang_stage=h["stage"], hung=h["hung"], p_hang=None if not h["info"] else round(h["info"]["p"], 2))


def tries(run):
    d = PICK / run
    rows = []
    for f in sorted(d.glob("fit_*.json")):
        k = int(f.stem[4:])
        F = load(f)
        n = np.asarray(F["n"], float)
        n = n if n[2] >= 0 else -n
        c = np.asarray(F["c"], float)
        b = (BASE - c[:2]) / np.linalg.norm(BASE - c[:2])
        h = n[:2] / max(np.linalg.norm(n[:2]), 1e-9)
        g = load(d / f"plan_{k:02d}.json")
        j = k + 2 if (d / f"{k:02d}_bottom.png").exists() else k   # before the bottom/closed photos (1222_2126) the
        closed, after = load(d / f"closed_{j:02d}.json"), load(d / f"{j:02d}_after_result.json")   # results took the fit's number
        if g is None:
            res = "no plan"
        elif closed is None:
            res = "not run"
        elif closed["jaw_um"] <= EMPTY_UM:
            res = "empty at close"
        elif after and after.get("held_by_jaw"):
            res = "held"
        else:
            res = "lost in lift"
        rows.append(dict(run=run, fit=k, up=round(float(90 - np.degrees(np.arcsin(min(1.0, abs(n[2]))))), 1),
                         face_vs_base=round(float(np.degrees(np.arctan2(b[0] * h[1] - b[1] * h[0], b @ h)))),
                         dist_mm=round(float(np.linalg.norm(c[:2] - BASE) * 1e3)),
                         design=(("aligned" if g.get("aligned") else "old") if g.get("centre") else "flat" if g.get("flat")
                                 else "tip" if g.get("tip") else "across") if g else ("aligned" if run >= ALIGNED_FROM else "old"),
                         plan=None if g is None else g["rim_turn"], floor_mm=None if g is None else round(g["floor"] * 1e3, 1),
                         edge_deg=None if g is None else g.get("edge_deg"),
                         closed_mm=None if closed is None else closed["jaw_um"] / 1000,
                         after_mm=None if after is None else after["jaw_um"] / 1000, result=res, **hang_of(d, j + 1),
                         photos=[f"{k:02d}_bottom.png", f"{k + 1:02d}_closed.png", f"{k + 2:02d}_after.png"] if j > k else []))
    return rows


def sheet(run, rows, w=400):
    out = []
    for r in rows:
        ims = [cv2.imread(str(PICK / run / p)) for p in r["photos"]]
        if not ims or any(i is None for i in ims):
            continue
        ims = [cv2.resize(i, (w, w * 9 // 16)) for i in ims]
        for i, t in zip(ims, ("bottom", "closed", "after")):
            cv2.putText(i, t, (8, 26), 0, 0.7, (0, 255, 255), 2)
        label = np.full((34, 3 * w, 3), 250, np.uint8)
        cv2.putText(label, f"{run} fit_{r['fit']:02d}: up {r['up']:.0f} deg, {r['plan']}, close {r['closed_mm']:.2f} mm, "
                    f"lift {r['after_mm']:.2f} mm -> {r['result']}", (8, 24), 0, 0.6, (20, 20, 20), 1)
        out += [label, np.hstack(ims)]
    if out:
        cv2.imwrite(str(OUT / f"sheet_{run}.jpg"), np.vstack(out), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in sys.argv[1:]:
        rr = tries(run)
        sheet(run, rr)
        rows += rr
    json.dump(rows, open(OUT / "summary.json", "w"), indent=1)
    lines = ["| run | fit | up | face vs base | dist | plan | floor | close | lift | result | hang |", "|" + " --- |" * 11]
    for r in rows:
        lines.append(f"| {r['run']} | {r['fit']} | {r['up']:.0f} | {r['face_vs_base']:+d} | {r['dist_mm']} | {r['plan'] or '-'} | "
                     f"{r['floor_mm'] if r['floor_mm'] is not None else '-'} | {r['closed_mm'] if r['closed_mm'] is not None else '-'} | "
                     f"{r['after_mm'] if r['after_mm'] is not None else '-'} | {r['result']} | "
                     + (f"hook {r['hook']} {r['hang_stage']}, hung {r['hung']}" if r['hang_stage'] else "-") + " |")
    open(OUT / "summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    for design in ("old", "aligned", "across", "flat"):
        for lo, hi in ((0, 30), (30, 60), (60, 91)):
            s = [r for r in rows if lo <= r["up"] < hi and r["design"] == design]
            if s:
                cnt = {k: sum(r["result"] == k for r in s) for k in ("no plan", "empty at close", "lost in lift", "held", "not run")}
                print(f"{design:8s} up {lo}-{hi}: {len(s)} fits ", {k: v for k, v in cnt.items() if v})


if __name__ == "__main__":
    main()
