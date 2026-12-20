"""Pick and hang any loop object (loop_objects.py, LOOP_VARIANT): key_pick_eval's --loop pick (curve candidates,
grasp scorer), then loop_hang.hang_held from the same held state in two branches:

    A  the loop in the hand measured (simulator truth, after the lift), hang_key's insertion (loop_hang.INSERT)
    C  the loop curve the pick used, carried into the TCP frame where the fingers closed (no re-measurement)
    F  as A, but when INSERT has no plan, the first of the random insertions that has (fixed order)
    L  as A, the insertion the insertion scorer rates highest among those with a plan (--insert-scorer)
    K  as L, from C's loop (no simulator truth in the hand)
    R  K's insertion carried to its start; there the loop in the hand re-measured from the top camera
       (inhand_fit.py, SAM3 "loop", the top camera's calibration error) and the insertion re-chosen from where
       the hand is (loop_hang.replan_here); --truth-free only
    O  as R, re-measured with the simulator's truth there (the most a re-measurement can give)
    T  as R, and once more after the hand turned to the re-chosen insertion (the loop turns again on the way)
    P  as O, the re-chosen insertion planned as a carry from where the hand is (plan_hang: through a lifted
       midpoint, not a straight turn)
    S  as R, re-planned as P
    V  K's loop, lifted, carried to a look stop in front of the hook with the hand turned to show the loop
       face-on to the top camera (inhand_fit.look_poses), re-measured there from the top camera, then L's
       insertion choice planned as a carry from there (where the pick ends the top camera sees the loop at the
       image's edge, 0-70 px, under the gripper)
    W  as V, re-measured with the simulator's truth there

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

import inhand_fit as hf
import key_pick_eval as pe
import loop_fit as lf
import key_skill as ks
import loop_hang as lh
import perception as pc
from hang_test import loop_points, ring_frame
from piper_hang_demo import LIFT

HOOKS = (1, 2, 4, 5, 6)
INS = {}                                                          # the insertion scorer, per worker
BRANCHES = ["A", "C"]


def remeasure(m, d, arm, P_hand, body_hand, seed, oracle=False):
    """The loop in the hand where the hand is now: from one top image (inhand_fit.measure, the top camera's
    calibration error), or the simulator's truth (oracle). Returns (P, body, record); the record compares the
    prior and the re-measured loop with the truth there (diagnostic)."""
    p, R = arm.tcp()
    P_true = lh.loop_in_hand(loop_points(m, d)[0], p, R)
    meas = {"prior": hf.inhand_error(P_hand, P_true)}
    if oracle:
        P1, b1 = P_true, R.T @ (d.xipos[m.body("car_key").id] - p)
    else:
        rgb = pe.W["views"].render(d, "top")[0]
        cam = ks.camera(m, d, "top")
        if pe.W.get("top_err_seed") == seed:                      # the top camera's calibration error (locate's)
            cam = (cam[0], cam[1] @ pe.W["top_err"][0], cam[2] + pe.W["top_err"][1])
        est = hf.measure(pe.W["sam"], rgb, cam, p, R, P_hand, body_hand)
        if est is None:
            P1, b1 = P_hand, body_hand
            meas["found"] = False
        else:
            P1, b1 = est["P"], est["body"]
            meas.update(found=True, fit=hf.inhand_error(est["P_fit"], P_true),
                        **{k: est[k] for k in ("used", "rms_px", "rms_prior_px", "score", "n_px", "turn_deg", "tilt_deg", "shift_mm")})
            r6 = lambda a, k=6: np.round(a, k).tolist()            # to re-fit offline (inhand_fit, other models)
            meas["data"] = dict(Q=r6(est["Q"], 1), K=r6(cam[0]), Rc=r6(cam[1]), tc=r6(cam[2]), p=r6(p), R=r6(R),
                                P0=r6(P_hand), body0=r6(body_hand), P_true=r6(P_true),
                                body_true=r6(R.T @ (d.xipos[m.body("car_key").id] - p)))
    meas["used_err"] = hf.inhand_error(P1, P_true)
    return P1, b1, meas


def at_hook(m, d, arm, hook, q, P_hand, body_hand, desk_z, seed, oracle=False, rounds=1, replan="turn"):
    """Branches R, O and T: K's insertion carried to its start, the loop in the hand re-measured there, the
    insertion re-chosen from there and threaded; rounds 2: the hand turned to the re-chosen insertion's start,
    the loop re-measured and the insertion re-chosen once more. replan "carry" (P, S): the re-chosen insertion
    planned as a carry from there (plan_hang) instead of a straight turn (replan_here). The measure records
    compare the prior and the re-measured loop with the truth there (diagnostic)."""
    plan, info = lh.choose_insertion(m, d, arm, hook, P_hand, body_hand, lh.lift_paths(arm, q, desk_z), INS["scorer"], seed=seed)
    p, R = arm.tcp()
    P_lift = lh.loop_in_hand(loop_points(m, d)[0], p, R)          # diagnostic (truth): how the loop turns in the hand
    lost = []
    q = lh.carry(m, d, arm, q, plan, pe.GRIP, lost)
    arm.hold(q, 0.3, pe.GRIP)                                     # let the swing settle before the picture
    p, R = arm.tcp()
    turned = hf.turn_axis(P_lift, lh.loop_in_hand(loop_points(m, d)[0], p, R))
    if lost:
        return {"carried": False, "placed": False, "after": False, "lost": lost[0], "choice0": info, "turned": turned}
    P1, b1, meas = remeasure(m, d, arm, P_hand, body_hand, seed, oracle)
    meas = [{**meas, "turned": turned}]
    for i in range(rounds):
        try:
            if replan == "carry":
                p, R = arm.pose(q)
                plan1, info1 = lh.choose_insertion(m, d, arm, hook, P1, b1, [(np.array([q]), R, p)], INS["scorer"], seed=seed)
            else:
                plan1, info1 = lh.choose_insertion(m, d, arm, hook, P1, b1, None, INS["scorer"], seed=seed, q_here=q)
        except AssertionError:                                    # nothing new in reach: the last plan from here
            plan1, info1 = {**plan, "rise": np.array([q]), "aside": False, "turn": np.array([q])}, {"replan": "failed"}
        if i == rounds - 1:
            break
        P_turn = lh.loop_in_hand(loop_points(m, d)[0], *arm.tcp())
        q = lh.carry(m, d, arm, q, plan1, pe.GRIP, lost)
        arm.hold(q, 0.3, pe.GRIP)
        turned = hf.turn_axis(P_turn, lh.loop_in_hand(loop_points(m, d)[0], *arm.tcp()))
        if lost:
            return {"carried": False, "placed": False, "after": False, "lost": lost[0], "choice0": info, "measure": meas}
        P1, b1, mi = remeasure(m, d, arm, P1, b1, seed, oracle)
        meas.append({**mi, "turned": turned})
        plan = plan1
    r = lh.run_hang(m, d, arm, hook, q, plan1, pe.GRIP)
    return {**r, "choice0": info, "choice": info1, "measure": meas}


LOOK_BACK, LOOK_DOWN = 0.12, 0.03                                 # the look point from the hook's tip (m)
LOOK_SHIFTS = ((0, 0), (0.04, 0), (0, 0.04), (-0.04, 0))          # and around it: (up, back) m
LOOK_TRIES = 40                                                   # look orientations tried per position


def look_first(m, d, arm, hook, q, P_hand, body_hand, desk_z, seed, oracle=False):
    """Branches V and W: lift, carry to a look point in front of the hook (LOOK_BACK toward the robot from the
    hook's tip, LOOK_DOWN under it, where the top camera sees the loop large) with the hand turned to show the
    loop face-on to the top camera (inhand_fit.look_poses), re-measure the loop in the hand there, then choose
    and plan the insertion from there (L's choice, plan_hang as a carry from there) and run it."""
    rise = lh.lift_paths(arm, q, desk_z)[0][0]
    if len(rise) > 1:
        q = arm.move(rise, 1.5, pe.GRIP)
        arm.hold(q, 0.5, pe.GRIP)
    p, R = arm.tcp()
    P_lift = lh.loop_in_hand(loop_points(m, d)[0], p, R)          # diagnostic (truth)
    c = ks.camera(m, d, "top")[2]
    E, _ = lh.hook_ends(m, d, hook)
    base = d.xpos[m.body("piper/base_link").id]
    back = np.r_[base[:2] - E[:2], 0] / np.linalg.norm(base[:2] - E[:2])
    look = {"found": False, "why": {"ik": 0}}
    for dp in LOOK_SHIFTS:
        p_l = E + (LOOK_BACK + dp[1]) * back + [0, 0, dp[0] - LOOK_DOWN]
        for Rl, vis, tilt, turn in hf.look_poses(P_hand, p_l, R, c)[:LOOK_TRIES]:
            if not lh.reachable(arm, p_l, Rl, q, tries=4, iters=200):
                look["why"]["ik"] += 1
                continue
            try:
                q_l = arm.reach(p_l, Rl, q, tries=8)
                pm, Rm = arm.pose(0.5 * (q + q_l))
                q_m = arm.reach(pm + [0, 0, LIFT], Rm, 0.5 * (q + q_l), tries=8)
            except AssertionError:
                look["why"]["ik"] += 1
                continue
            lerp = lambda q0, q1: [(1 - s) * q0 + s * q1 for s in np.linspace(0, 1, 21)]
            look.update(found=True, visible=round(vis, 2), tilt_deg=tilt, shift=list(dp),
                        near=sorted(str(x) for x in arm.near(np.r_[lerp(q, q_m), lerp(q_m, q_l)])))
            q = arm.move(np.array([q, q_m, q_l]), 6.0, pe.GRIP)   # as a carry (loop_hang.carry)
            arm.hold(q, 0.5, pe.GRIP)
            break
        if look["found"]:
            break
    p, R = arm.tcp()
    look["turned"] = hf.turn_axis(P_lift, lh.loop_in_hand(loop_points(m, d)[0], p, R))
    rgb, _, obj = pe.W["views"].render(d, "top")
    look["loop_px"] = int((obj == "car_key_ring").sum())          # diagnostic (truth)
    if os.environ.get("LOOK_DEBUG"):                              # the top image at the look pose, loop in red
        import cv2
        im = rgb.copy()
        im[obj == "car_key_ring"] = (0.4 * im[obj == "car_key_ring"] + [150, 25, 25]).astype(np.uint8)
        for u, v in lf.project(ks.camera(m, d, "top"), p + P_hand @ R.T).astype(int):
            cv2.circle(im, (u, v), 1, (40, 255, 40), -1)          # the prior, green
        cv2.imwrite(f"{os.environ['LOOK_DEBUG']}/look_{os.environ.get('LOOP_VARIANT')}_{seed}.jpg", im[:, :, ::-1])
    if lh.wire_dist(m, d, p) > 0.008:
        return {"carried": False, "placed": False, "after": False, "lost": "look", "look": look}
    if not look["found"]:
        return {"carried": False, "placed": False, "after": False, "plan_failed": "no look pose", "look": look}
    P1, b1, meas = remeasure(m, d, arm, P_hand, body_hand, seed, oracle)
    plan, info = lh.choose_insertion(m, d, arm, hook, P1, b1, [(np.array([q]), R, p)], INS["scorer"], seed=seed)
    r = lh.run_hang(m, d, arm, hook, q, plan, pe.GRIP)
    return {**r, "choice": info, "measure": [meas], "look": look}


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
    if set("LKROTPSVW") & set(BRANCHES) and "scorer" not in INS:
        INS["scorer"] = pickle.load(open(os.environ["INSERT_SCORER"], "rb"))
    for name in BRANCHES:
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        arm.reset_counts()
        if name in ("C", "K", "R", "O", "T", "P", "S", "V", "W"):
            P_hand, body_hand = lh.loop_in_hand(curve, p_c, R_c), R_c.T @ (body_w - p_c)
        else:
            p, R = arm.tcp()
            P_hand, body_hand = lh.loop_in_hand(loop_points(m, d)[0], p, R), R.T @ (d.xipos[body] - p)
        try:
            if name in ("A", "C"):
                r = lh.hang_held(m, d, arm, hook, q, P_hand, body_hand, desk_z, pe.GRIP)
            elif name in ("V", "W"):
                r = look_first(m, d, arm, hook, q, P_hand, body_hand, desk_z, seed, oracle=name == "W")
            elif name in ("R", "O", "T", "P", "S"):
                r = at_hook(m, d, arm, hook, q, P_hand, body_hand, desk_z, seed, oracle=name in "OP",
                            rounds=2 if name == "T" else 1, replan="carry" if name in "PS" else "turn")
            else:
                lifts = lh.lift_paths(arm, q, desk_z)
                plan, info = lh.choose_insertion(m, d, arm, hook, P_hand, body_hand, lifts, INS.get("scorer") if name in ("L", "K") else None, seed=seed)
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
