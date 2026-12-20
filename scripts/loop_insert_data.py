"""Training data for the insertion scorer (loop_insert_score.py): which insertion hangs a given loop in the hand.
Privileged pick (true curve and body, the grasp scorer if given) of a loop object, then from the same held state:
insertions (loop_hang.INSERT, then draws over loop_hang.RANGES, each with one of the signs hang_frames allows)
planned in turn (IK only, loop_hang.plan_hang) until PLANNED of them have a plan or TRIES were planned, and each
planned one run (the loop in the hand measured, as loop_hang_eval's branch A). Every try is kept, planned or not,
with loop_hang.insert_features; the loop in the hand (32 points) and the body are kept to recompute them
(loop_insert_score.py does, with data/loops/hook_pts.json).

    python loop_insert_data.py --variant key_big_ring --scenes 60 --workers 12 --out data/loops/insert_key_big_ring.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import mujoco
import numpy as np

import key_pick_eval as pe
import key_skill as ks
import loop_hang as lh
from hang_test import loop_points, ring_frame

HOOKS = (1, 2, 4, 5, 6)
PLANNED, TRIES = 6, 20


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
    idx = np.linspace(0, len(P_hand), 32, endpoint=False).astype(int)
    out.update(hook=hook, loop_hand_mm=(P_hand[idx] * 1e3).round(2).tolist(), body_hand_mm=(body_hand * 1e3).round(2).tolist(),
               normal=lh.loop_geometry(P_hand)[1].round(5).tolist())   # the tries' sign is relative to this normal
    signs = [s for _, s in lh.hang_frames(P_hand, body_hand)[3]]
    lifts = lh.lift_paths(arm, q, desk_z)
    H = lh.hook_line(m, d, hook)
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    prng = np.random.default_rng(seed + 11)
    cands = [(dict(lh.INSERT), s) for s in signs] + [(lh.draw(prng), int(prng.choice(signs))) for _ in range(TRIES)]
    out["tries"] = []
    for ins, s in cands[:TRIES]:
        if sum(t["planned"] for t in out["tries"]) >= PLANNED:
            break
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        arm.reset_counts()
        t0 = time.time()
        row = {"ins": {k: round(v, 4) for k, v in ins.items()}, "sign": s,
               "x": np.round(lh.insert_features(P_hand, body_hand, ins, s, hook, H), 4).tolist()}
        try:
            hp = lh.plan_hang(m, d, arm, hook, P_hand, body_hand, lifts, ins, sign=s)
        except AssertionError:
            out["tries"].append({**row, "planned": False, "plan_s": round(time.time() - t0, 1)})
            continue
        row.update(planned=True, plan_s=round(time.time() - t0, 1))
        try:
            r = lh.run_hang(m, d, arm, hook, q, hp, pe.GRIP)
            row.update({k: r[k] for k in ("carried", "placed", "after", "after_thr", "home5", "home5_thr", "lost", "near", "aside", "rise", "body_up")})
        except (AssertionError, ValueError) as e:
            row.update(carried=False, placed=False, after=False, run_failed=str(e)[:60])
        out["tries"].append(row)
    return out


def main():
    global PLANNED, TRIES
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default="data/key_kp_drop/model.pt")
    ap.add_argument("--scorer", default="data/loops/grasp_scorer_loop.pkl", help="grasp scorer for the pick; '' for none")
    ap.add_argument("--seed0", type=int, default=860000)
    ap.add_argument("--scenes", type=int, default=60)
    ap.add_argument("--planned", type=int, default=PLANNED)
    ap.add_argument("--tries", type=int, default=TRIES)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["LOOP_VARIANT"] = a.variant
    PLANNED, TRIES = a.planned, a.tries
    init = (str(ks.ROOT / a.model), None, "wide", "drop", True, None, a.scorer and str(ks.ROOT / a.scorer), None, True)
    with Pool(a.workers, initializer=pe.init, initargs=init) as pool:
        res = pool.map(episode, range(a.seed0, a.seed0 + a.scenes), chunksize=1)
    json.dump(res, open(ks.ROOT / a.out, "w"), indent=1)
    held = [r for r in res if r.get("tries")]
    run = [t for r in held for t in r["tries"] if t["planned"]]
    dflt = [r["tries"][0] for r in held]
    print(f"{a.variant:20s} picked {len(held)} (errors {sum('error' in r for r in res)}): tries {sum(len(r['tries']) for r in held)}, "
          f"planned {len(run)}, hung {sum(t['after'] for t in run)}; default planned {sum(t['planned'] for t in dflt)}, "
          f"hung {sum(t.get('after', False) for t in dflt)}; any hung {sum(any(t.get('after') for t in r['tries']) for r in held)}")


if __name__ == "__main__":
    main()
