"""How much of the generic hang's failure is its fixed insertion (hang_key's numbers, tuned on the key)? Privileged
pick (true curve, fixed candidate order) of a loop object, then from the same held state the hang (branch A: the
loop in the hand measured) with SETS insertion parameter sets: the default and random draws over loop_hang.INSERT's
ranges below. Per object: the default's hang rate, the best set's ("any set hangs"), and each set's rate, so a
learned choice of insertion over the loop's geometry has its ceiling. Rows (loop in the hand, parameters, outcome)
are also the training data for that choice.

    python loop_hang_sweep.py --variant key_big_ring --scenes 30 --sets 8 --workers 6 --out data/loops/sweep_key_big_ring.json
"""
import argparse
import json
import os
from multiprocessing import Pool

import mujoco
import numpy as np

import key_pick_eval as pe
import key_skill as ks
import loop_hang as lh
from hang_test import loop_points, ring_frame

HOOKS = (1, 2, 4, 5, 6)
RANGES = dict(beta=(np.radians(10), np.radians(50)), roll=(np.radians(-30), np.radians(30)), delta=(0.0, 0.010),
              shift=(-0.004, 0.006), gamma=(np.radians(10), np.radians(45)))
SETS = None


def draw(rng):
    return {k: float(rng.uniform(*r)) for k, r in RANGES.items()}


def episode(seed):
    try:
        return _episode(seed)
    except (AssertionError, ValueError) as e:
        return {"seed": seed, "error": str(e)[:120]}


def _episode(seed):
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    body = m.body("car_key").id
    rng = np.random.default_rng(seed)
    if not ks.random_scene(m, d, rng, place="wide", ring="drop", physics=True):
        return {"seed": seed, "rejected": True}
    q = d.qpos[:6].copy()
    ce, ne = ring_frame(m, d)
    out = {"seed": seed, "variant": os.environ.get("LOOP_VARIANT", "key"), "ring_state": ks.ring_state(m, d)}
    desk_z = ks.desk_height(m, d, pe.W["views"], ce)
    plan = pe.choose(arm, ce, ne, q, -1.0, pe.fob_points_true(m, d), loop_points(m, d)[0])
    if plan is None:
        return {**out, "picked": False}
    q = pe.execute(arm, q, *plan)
    out["picked"] = bool(pe.held(m, d, arm, ce[2]))
    if not out["picked"]:
        return out
    hook = HOOKS[seed % len(HOOKS)]
    p, R = arm.tcp()
    P_hand, body_hand = lh.loop_in_hand(loop_points(m, d)[0], p, R), R.T @ (d.xipos[body] - p)
    t, k, u = lh.loop_geometry(P_hand)
    out.update(hook=hook, loop_hand=dict(target_mm=(t * 1e3).round(2).tolist(), axis=k.round(4).tolist(),
                                         perimeter_mm=round(float(np.linalg.norm(np.diff(np.r_[P_hand, P_hand[:1]], axis=0), axis=1).sum()) * 1e3, 1),
                                         body_mm=(body_hand * 1e3).round(1).tolist()))
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    prng = np.random.default_rng(seed + 7)
    sets = [dict(lh.INSERT)] + [draw(prng) for _ in range(SETS - 1)]
    out["tries"] = []
    for ins in sets:
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        arm.reset_counts()
        try:
            r = lh.hang_held(m, d, arm, hook, q, P_hand, body_hand, desk_z, pe.GRIP, ins=ins)
            r = {k: r[k] for k in ("carried", "placed", "after", "lost")}
        except (AssertionError, ValueError) as e:
            r = {"carried": False, "placed": False, "after": False, "plan_failed": str(e)[:60]}
        out["tries"].append({"ins": {k: round(v, 4) for k, v in ins.items()}, **r})
    return out


def main():
    global SETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default="data/key_kp_drop/model.pt")
    ap.add_argument("--seed0", type=int, default=840000)
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--sets", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["LOOP_VARIANT"] = a.variant
    SETS = a.sets
    init = (str(ks.ROOT / a.model), None, "wide", "drop", True, None, None, None, True)
    with Pool(a.workers, initializer=pe.init, initargs=init) as pool:
        res = pool.map(episode, range(a.seed0, a.seed0 + a.scenes), chunksize=1)
    json.dump(res, open(ks.ROOT / a.out, "w"), indent=1)
    held = [r for r in res if r.get("tries")]
    planned = [r for r in held if any("plan_failed" not in t for t in r["tries"])]
    print(f"{a.variant:20s} picked {len(held)} (errors {sum('error' in r for r in res)}): default hung {sum(r['tries'][0]['after'] for r in held)}, "
          f"any of {SETS} sets {sum(any(t['after'] for t in r['tries']) for r in held)}, per-set mean "
          f"{np.mean([t['after'] for r in held for t in r['tries'][1:]]) if held else 0:.2f}; with a carry plan {len(planned)}")


if __name__ == "__main__":
    main()
