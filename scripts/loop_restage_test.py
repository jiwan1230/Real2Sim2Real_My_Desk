"""Flat loops: does picking the body and putting it down again expose the opening? Physics only, privileged (the
body's true points, no camera), to choose the re-stage before building its perceived version. For each loop object
(LOOP_VARIANT), drop scenes whose loop lands flat; from the same state, a top-down pinch across the body's narrow
side (generic: centre, narrow axis, width and height from its points), then each way of putting it down:

  drop   lift LIFT_Z, then open with the body DROP_Z above where it lay (key_restage.py, in place)
  place  lift LIFT_Z so the loop hangs, wait, lower until the body rests on the desk, open
  high   open at LIFT_Z: a fall of ~8 cm, a harder landing that turns the loop in its slot more

and the loop's state after it settles (ks.ring_state: stand < 30 deg from level, tilt 30-60, flat).

    python loop_restage_test.py --variants box_heavy cylinder --scan 60 --workers 6 --out data/loops/restage_test.json
"""
import argparse
import json
import os
from multiprocessing import Pool

import mujoco
import numpy as np

import key_skill as ks
import piper_hang_demo as hang
from hang_test import ring_frame

LIFT_Z = 0.08                  # TCP above the pinch after the grasp: the longest loop (carabiner, 64 mm) hangs free
DROP_Z = 0.03                  # body above where it lay at the release (key_restage.DROP_Z)
PAD = 0.008                    # finger opening beyond the body's half width, each side
MAX_OPEN = 0.035               # finger travel each side (joint7 range)
TCP_FLOOR = 0.0075             # TCP above the desk at the pinch: finger ends ~5 mm below it, 2 mm above the desk
W = None


def init():
    global W
    import key_pick_eval as pe
    views = ks.load()
    m = views.m
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    arm = pe.Arm(m, d)
    W = dict(views=views, m=m, d=d, arm=arm, pe=pe, base=d.xpos[m.body("piper/base_link").id].copy())


def body_grasp(P, desk_z):
    """Top-down pinch from body points: centre, closing axis along the narrow side, TCP height, opening."""
    c = np.median(P[:, :2], 0)
    Q = P[:, :2] - c
    _, V = np.linalg.eigh(Q.T @ Q / len(Q))
    narrow = np.r_[V[:, 0], 0]
    w = float(np.ptp(P[:, :2] @ V[:, 0]))
    h = float(P[:, 2].max() - desk_z)
    z = desk_z + max(TCP_FLOOR, h / 2 + 0.002)
    return np.r_[c, z], narrow, min(MAX_OPEN, w / 2 + PAD), w, h


def state(m, d):
    c, n = ring_frame(m, d)
    return ks.ring_state(m, d), round(float(np.degrees(np.arcsin(min(1.0, abs(n[2]))))), 1)


def settle(arm, q, grip, secs=1.0):
    arm.hold(q, secs, grip)


def body_z(m, d):
    return float(d.xpos[m.body("car_key").id][2])


def run(seed):
    m, d, arm, pe = W["m"], W["d"], W["arm"], W["pe"]
    rng = np.random.default_rng(seed)
    if not ks.random_scene(m, d, rng, place="wide", ring="drop"):
        return {"seed": seed, "rejected": True}
    st0 = state(m, d)
    res = {"seed": seed, "state0": st0[0], "elev0": st0[1]}
    if st0[0] != "flat":
        return res
    P = pe.fob_points_true(m, d)
    desk_z = ks.desk_height(m, d, W["views"], ring_frame(m, d)[0])
    pinch, narrow, open_, w, h = body_grasp(P, desk_z)
    res.update(width_mm=round(w * 1e3, 1), height_mm=round(h * 1e3, 1), open_mm=round(open_ * 2e3, 1))
    q = d.qpos[:6].copy()
    plans = []
    for sgn in (1, -1):
        Rg = hang.frame(-ks.Z, sgn * narrow)
        try:
            q_up = arm.reach(pinch + [0, 0, LIFT_Z], Rg, q)
            down = arm.line(pinch + [0, 0, LIFT_Z], Rg, pinch, Rg, q_up)
        except AssertionError:
            continue
        if arm.finger_floor(down[-1]) < desk_z + pe.FLOOR:
            continue
        plans.append((len(arm.near(np.r_[[q + s * (q_up - q) for s in np.linspace(0, 1, 21)], down])), sgn, q_up, down, Rg))
    if not plans:
        res["why"] = "no_body_plan"
        return res
    _, _, q_up, down, Rg = min(plans, key=lambda p: p[:2])
    q = arm.move(np.array([q, q_up]), 2.5, open_)
    q = arm.move(down, 1.2, open_)
    arm.hold(q, 0.6, open_, pe.GRIP)
    arm.hold(q, 0.4, pe.GRIP)
    gap = float(d.qpos[6] - d.qpos[7])
    res["gap_mm"] = round(gap * 1e3, 1)
    z_body = body_z(m, d)
    q = arm.move(down[::-1], 1.5, pe.GRIP)
    arm.hold(q, 1.0, pe.GRIP)                                     # the loop swings out
    lifted = body_z(m, d) > z_body + 0.04
    res["lifted"] = bool(lifted)
    res["gap_ok"] = bool(0.003 < gap < 2 * open_ - 0.003)
    if not lifted:
        return res
    st_air = state(m, d)
    res["air"] = st_air
    saved = mujoco.MjData(m)
    mujoco.mj_copyData(saved, m, d)
    q_air = q.copy()
    for how in ("drop", "place", "high"):
        mujoco.mj_copyData(d, m, saved)
        q = q_air.copy()
        p, R = arm.tcp()
        try:
            if how == "drop":
                q = arm.move(arm.line(p, R, pinch + [0, 0, DROP_Z], R, q), 1.0, pe.GRIP)
            elif how == "place":                                  # down at ~2 cm/s until the body rests
                q = arm.move(arm.line(p, R, pinch + [0, 0, 0.002], R, q), (LIFT_Z / 0.02), pe.GRIP)
            arm.hold(q, 0.3, pe.GRIP, open_)
            p, R = arm.tcp()
            try:                                                  # up and out (from LIFT_Z it may be out of reach)
                q = arm.move(arm.line(p, R, p + [0, 0, 0.06], R, q), 0.8, open_)
            except AssertionError:
                pass
            arm.move(np.array([q, arm.home]), 2.0, open_)
            arm.hold(arm.home, 1.0, hang.OPEN)
        except AssertionError as e:
            res[how] = ("error", str(e)[:60])
            continue
        res[how] = state(m, d)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--seed0", type=int, default=950000)
    ap.add_argument("--scan", type=int, default=60, help="drop scenes per variant (only the flat ones are run)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allres = {}
    for v in a.variants:
        os.environ["LOOP_VARIANT"] = v
        with Pool(a.workers, initializer=init) as pool:
            res = pool.map(run, range(a.seed0, a.seed0 + a.scan), chunksize=1)
        allres[v] = res
        flat = [r for r in res if r.get("state0") == "flat"]
        lifted = [r for r in flat if r.get("lifted")]
        line = f"{v:20s} scenes {sum(not r.get('rejected') for r in res)}, flat {len(flat)}, body lifted {len(lifted)} (gap ok {sum(r.get('gap_ok', False) for r in lifted)})"
        for how in ("drop", "place", "high"):
            s = [r[how][0] for r in lifted if isinstance(r.get(how), (list, tuple)) and r[how][0] != "error"]
            line += f" | {how} stand/tilt/flat {s.count('stand')}/{s.count('tilt')}/{s.count('flat')}"
        print(line, flush=True)
        json.dump(allres, open(ks.ROOT / a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
