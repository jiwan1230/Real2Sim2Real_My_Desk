"""Pick and hang any loop object (loop_objects.py, LOOP_VARIANT): key_pick_eval's --loop pick (curve candidates,
grasp scorer), then loop_hang.hang_held from the same held state in two branches:

    A  the loop in the hand measured (simulator truth, after the lift), hang_key's insertion (loop_hang.INSERT)
    C  the loop curve the pick used, carried into the TCP frame where the fingers closed (no re-measurement)
    F  as A, but when INSERT has no plan, the first of the random insertions that has (fixed order)
    L  as A, the insertion the insertion scorer rates highest among those with a plan (--insert-scorer)

Dropped scenes (ring "drop", place "wide"), hooks 1, 2, 4, 5, 6 by seed, the shelf where the map has it.
Default: privileged pick (true curve and body points, no camera), to test the hang itself; --truth-free: SAM3
"loop" masks and the fitted curve with hand-eye error (key_pick_eval.perceive), and branch C uses that curve.
--branches picks the branches (default A,C).

    python loop_hang_eval.py --variant box_heavy --scenes 20 --workers 6 --out data/loops/hangL_box_heavy.json
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
from multiprocessing import Pool

import mujoco
import numpy as np

import key_pick_eval as pe
import key_skill as ks
import loop_hang as lh
import perception as pc
from hang_test import loop_points, ring_frame

HOOKS = (1, 2, 4, 5, 6)
INS = {}                                                          # the insertion scorer, per worker
BRANCHES = ["A", "C"]


def episode(seed):
    try:
        return _episode(seed)
    except (AssertionError, ValueError) as e:                     # a planner dead end: recorded, the run goes on
        return {"seed": seed, "rejected": False, "error": str(e)[:120]}


def _episode(seed):
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    body = m.body("car_key").id
    if pe.W["sam"] is not None:
        out, est = pe.perceive(seed, True)
        if est is None:
            return out
        ce, ne, c0, desk_z, q, _ = est
        curve = pe.W["curve"]
        if curve is None or out["rms_px"] > pe.LOOP_ABSTAIN_PX:
            return {**out, "abstain": True}
        arm.occ = pe.W["occ"].without(ce, np.linalg.norm(curve - ce, axis=1).max() + 0.008)
        fob, plan_z = "seen", desk_z
        B = pe.fob_points(ce, ne, curve)
        body_w = B.mean(0) if B is not None and len(B) else c0
    else:
        rng = np.random.default_rng(seed)
        if not ks.random_scene(m, d, rng, place="wide", ring="drop", physics=True):
            return {"seed": seed, "rejected": True}
        q = d.qpos[:6].copy()
        ce, ne = ring_frame(m, d)
        curve = loop_points(m, d)[0]
        desk_z = ks.desk_height(m, d, pe.W["views"], ce)
        fob, plan_z = pe.fob_points_true(m, d), -1.0
        body_w = d.xipos[body].copy()
        out = {"seed": seed, "rejected": False, "ring_state": ks.ring_state(m, d)}
    out["variant"] = os.environ.get("LOOP_VARIANT", "key")
    z0 = ring_frame(m, d)[0][2]
    arm.reset_counts()
    plan = pe.choose(arm, ce, ne, q, plan_z, fob, curve)
    if plan is None:
        out.update(planned=False, picked=False)
        return out
    p_c, R_c = arm.pose(plan[1][-1])                              # the TCP where the fingers close (as commanded)
    q = pe.execute(arm, q, *plan)
    out.update(planned=True, picked=bool(pe.held(m, d, arm, z0)), candidate=arm.candidate, rim_turn=arm.rim_turn)
    if not out["picked"]:
        return out
    hook = HOOKS[seed % len(HOOKS)]
    out["hook"] = hook
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    if "L" in BRANCHES and "scorer" not in INS:
        INS["scorer"] = pickle.load(open(os.environ["INSERT_SCORER"], "rb"))
    for name in BRANCHES:
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        arm.reset_counts()
        if name == "C":
            P_hand, body_hand = lh.loop_in_hand(curve, p_c, R_c), R_c.T @ (body_w - p_c)
        else:
            p, R = arm.tcp()
            P_hand, body_hand = lh.loop_in_hand(loop_points(m, d)[0], p, R), R.T @ (d.xipos[body] - p)
        try:
            if name in ("A", "C"):
                r = lh.hang_held(m, d, arm, hook, q, P_hand, body_hand, desk_z, pe.GRIP)
            else:
                lifts = lh.lift_paths(arm, q, desk_z)
                plan, info = lh.choose_insertion(m, d, arm, hook, P_hand, body_hand, lifts, INS.get("scorer") if name == "L" else None, seed=seed)
                r = {**lh.run_hang(m, d, arm, hook, q, plan, pe.GRIP), "choice": info}
        except (AssertionError, ValueError) as e:
            r = {"carried": False, "placed": False, "after": False, "plan_failed": str(e)[:80]}
        r["robot_hit"] = sorted(arm.robot_hit - {"hook_shelf"})
        out[name] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", default="data/key_kp_drop/model.pt")
    ap.add_argument("--scorer", default="data/key_kp_drop/grasp_scorer2.pkl")
    ap.add_argument("--truth-free", action="store_true")
    ap.add_argument("--seed0", type=int, default=820000)
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="these seeds instead of seed0 onwards")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--branches", default="A,C")
    ap.add_argument("--insert-scorer", default="data/loops/insert_scorer.pkl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global BRANCHES
    BRANCHES = a.branches.split(",")
    os.environ["LOOP_VARIANT"] = a.variant
    os.environ["INSERT_SCORER"] = str(ks.ROOT / a.insert_scorer)
    sam = None
    if a.truth_free:
        sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill")
        ready = mp.Event()
        mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start()
        if not ready.wait(600):
            raise SystemExit("SAM3 server did not start")
    init = (str(ks.ROOT / a.model), None, "wide", "drop", True, sam, a.scorer and str(ks.ROOT / a.scorer), None, True)
    with Pool(a.workers, initializer=pe.init, initargs=init) as pool:
        res = pool.map(episode, a.seeds or range(a.seed0, a.seed0 + a.scenes), chunksize=1)
    json.dump(res, open(ks.ROOT / a.out, "w"), indent=1)
    run = [r for r in res if not r.get("rejected") and "error" not in r]
    picked = [r for r in run if r.get("picked")]
    line = f"{a.variant:20s} run {len(run)} (errors {sum('error' in r for r in res)}), picked {len(picked)}"
    for b in BRANCHES:
        g = [r[b] for r in picked if b in r]
        line += f" | {b}: threaded {sum(x['carried'] for x in g)}, placed {sum(x['placed'] for x in g)}, hung 5 s {sum(x['after'] for x in g)}/{len(g)}" \
                f", no plan {sum('plan_failed' in x for x in g)}"
    print(line)


if __name__ == "__main__":
    main()
