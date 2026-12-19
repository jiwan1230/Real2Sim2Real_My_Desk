"""Re-stage, truth-free: when the ring cannot be pinched (its fitted axis over FLAT_ELEV above level, or the landmark
net sees too little of it), pick the key by its fob from the top camera's SAM3 mask (straight down, fingers closing
across the housing; the jaw gap confirms it), carry it to STAGE_R from the robot's base on the same bearing,
let it fall from DROP_Z and look again (key_pick_eval.locate), at most MAX_RESTAGE times. A key that falls lands with
its ring standing 40 %, inclined 54 %, flat 6 % of the time (drop-mode scenes), and inclined rings are pinched with
approaches turned toward the vertical (key_pick_eval.choose). The simulator's state only scores the run.

    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 python key_restage.py \\
        --from data/key_kp_drop/eval2_drop_truthfree_calib.json --out data/key_kp_drop/restage.json
"""
import argparse
import json
import multiprocessing as mp
import os
from multiprocessing import Pool

import numpy as np

import key_pick_eval as pe
import key_skill as ks
import perception as pc
import piper_hang_demo as hang
from hang_test import ring_frame

STAGE_R = 0.31                 # drop spot: this far from the base on the key's bearing (mid-workspace)
FOB_OPEN = 0.02                # finger travel each side: a 40 mm gap over the 28 mm wide housing
FOB_Z = 0.009                  # pinch height above the desk (the housing is 14 mm thick; finger ends 4 mm up)
FOB_GAP = (0.012, 0.036)       # jaw gap that means the housing is between the pads: 28 mm across, 14 mm on its
                               # side, up to 36 mm across a corner (restage.json 12-19: 15, 32-41 mm were holds)
DROP_Z = 0.03                  # fob centre above the desk at the release
MAX_RESTAGE = 2


def jaw_gap(d):
    return float(d.qpos[6] - d.qpos[7])


def restage(m, d, arm, k, desk_z, q, base):
    """Fob pick, carry, drop, arm home. Returns (ok, why, jaw gap in mm)."""
    pinch = np.r_[k["c"][:2], desk_z + FOB_Z]
    close = np.cross(ks.Z, k["axis"])
    plans = []
    for sgn in (1, -1):
        Rg = hang.frame(-ks.Z, sgn * close)
        try:
            q_up = arm.reach(pinch + [0, 0, 0.08], Rg, q)
            down = arm.line(pinch + [0, 0, 0.08], Rg, pinch, Rg, q_up)
        except AssertionError:
            continue
        if arm.finger_floor(down[-1]) < desk_z + pe.FLOOR:
            continue
        near = arm.near(np.r_[[q + s * (q_up - q) for s in np.linspace(0, 1, 21)], down])
        plans.append((len(near), sgn, q_up, down, Rg))
    if not plans:
        return False, "no_fob_plan", None
    _, _, q_up, down, Rg = min(plans, key=lambda p: p[:2])
    q = arm.move(np.array([q, q_up]), 2.5, FOB_OPEN)
    q = arm.move(down, 1.2, FOB_OPEN)
    arm.hold(q, 0.6, FOB_OPEN, pe.GRIP)
    arm.hold(q, 0.4, pe.GRIP)
    gap = jaw_gap(d)
    if not FOB_GAP[0] <= gap <= FOB_GAP[1]:
        arm.hold(q, 0.4, pe.GRIP, FOB_OPEN)
        arm.move(np.array([q, arm.home]), 2.0, FOB_OPEN)
        return False, "fob_missed", gap * 1e3
    p, R = arm.tcp()
    q = arm.move(arm.line(p, R, p + [0, 0, 0.08], R, q), 1.2, pe.GRIP)
    r = k["c"][:2] - base[:2]
    spot = np.r_[base[:2] + STAGE_R * r / np.linalg.norm(r), desk_z + DROP_Z]
    try:
        q_s = arm.reach(spot + [0, 0, 0.06], R, q)
        drop = arm.line(spot + [0, 0, 0.06], R, spot, R, q_s)
    except AssertionError:
        return False, "no_stage_plan", gap * 1e3
    q = arm.move(np.array([q, q_s]), 2.0, pe.GRIP)
    q = arm.move(drop, 0.8, pe.GRIP)
    arm.hold(q, 0.3, pe.GRIP, FOB_OPEN)
    p, R = arm.tcp()
    try:
        q = arm.move(arm.line(p, R, p + [0, 0, 0.06], R, q), 0.8, FOB_OPEN)
    except AssertionError:
        pass
    arm.move(np.array([q, arm.home]), 2.0, FOB_OPEN)
    arm.hold(arm.home, 1.0, hang.OPEN)                          # the key settles
    return True, "dropped", gap * 1e3


def episode(args):
    try:
        return _episode(*args)
    except AssertionError as e:                                 # a planner dead end: recorded, the run goes on
        return {"seed": args[0], "rejected": False, "error": str(e)[:120]}


def _episode(seed, calib):
    m, d, arm, base = pe.W["m"], pe.W["d"], pe.W["arm"], pe.W["base"]
    out, est = pe.perceive(seed, calib)
    if est is None:
        return out
    steps = [{"ring_state": out["ring_state"], "elev_fit": round(out["elev_fit"], 1), "restage": out["restage"], "rms_px": round(out["rms_px"], 2)}]
    for i in range(MAX_RESTAGE):
        if not (out["restage"] or out["rms_px"] > pe.ABSTAIN_PX):
            break
        ok, why, gap = restage(m, d, arm, pe.W["key"], est[3], est[4], base)
        steps[-1].update(action=why, fob_gap_mm=gap and round(gap, 1))
        if not ok:
            break
        out2, est = pe.locate(seed, np.random.default_rng(seed + 100 + i), calib)
        if est is None:
            steps.append({k: v for k, v in out2.items() if k in ("not_found", "look_unreachable")})
            break
        out = {**out, **{k: out2[k] for k in ("rms_px", "restage", "ring_state", "elev_fit", "sam_score")}}
        steps.append({"ring_state": out["ring_state"], "elev_fit": round(out["elev_fit"], 1), "restage": out["restage"], "rms_px": round(out["rms_px"], 2)})
    res = {"seed": seed, "rejected": False, "steps": steps, "n_restage": sum(s.get("action") == "dropped" for s in steps)}
    if est is None or out["restage"] or out["rms_px"] > pe.ABSTAIN_PX:
        res.update(picked=False, success=False)
        return res
    ce, ne, c0, desk_z, q, _ = est
    arm.occ = pe.W["occ"].without(ce, ks.RING_R + 0.008)
    z0 = ring_frame(m, d)[0][2]
    ok = pe.pick(arm, ce, ne, q, desk_z)
    res.update(picked=ok, success=bool(ok and pe.held(m, d, arm, z0)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="an eval JSON: its scenes that asked for a re-stage")
    ap.add_argument("--model", default="data/key_kp_drop/model.pt")
    ap.add_argument("--scorer", default=None, help="grasp scorer (grasp_score.py): candidates best first")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = json.load(open(ks.ROOT / args.src))
    seeds = [r["seed"] for r in src if r.get("restage") or (r.get("rms_px") or 0) > pe.ABSTAIN_PX]
    print(f"{len(seeds)} scenes asked for a re-stage in {args.src}")
    sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill")
    ready = mp.Event()
    mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start()
    if not ready.wait(600):
        raise SystemExit("SAM3 server did not start")
    with Pool(args.workers, initializer=pe.init, initargs=(str(ks.ROOT / args.model), None, "wide", "drop", True, sam,
                                                             args.scorer and str(ks.ROOT / args.scorer))) as pool:
        res = pool.map(episode, [(s, True) for s in seeds], chunksize=1)
    json.dump(res, open(ks.ROOT / args.out, "w"), indent=1)
    run = [r for r in res if "steps" in r]
    print(f"planner errors {sum('error' in r for r in res)}")
    print(f"run {len(run)}: picked and held {sum(r['success'] for r in run)}; re-stages used {[sum(r['n_restage'] == n for r in run) for n in range(MAX_RESTAGE + 1)]} (0, 1, 2)")
    print("first re-stage outcome:", {k: sum(r["steps"][0].get("action") == k for r in run) for k in ("dropped", "fob_missed", "no_fob_plan", "no_stage_plan", None)})
    after = [s["ring_state"] for r in run for s in r["steps"][1:] if "ring_state" in s]
    print("ring after a drop:", {k: after.count(k) for k in ("stand", "tilt", "flat")})


if __name__ == "__main__":
    main()
