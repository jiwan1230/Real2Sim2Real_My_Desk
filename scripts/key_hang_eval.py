"""Hanging error budget (Astra r3, sim/astra/skill_design/r3): the key picked with the perceived ring (key_pick_eval
steps 1-3, hand-eye error on) and hung on a hook, in five branches from the same state after the looks:

    branch  shelf map the robot uses    ring in the hand
    A       truth                       truth (measured after the lift)
    B       registration error          truth
    C       truth                       predicted: the ring estimate carried into the TCP frame at closure
    D       registration error          predicted
    E       registration error          truth, re-measured just before entering the hook
    F       registered from the wrist   truth (as B, but the robot finds the row itself: hook_row.py, Astra r4)

F (--truth-free only): from the last key look the arm goes to a look pose 23 cm in front of the shelf's middle,
takes one wrist RGB-D frame (with the episode's hand-eye error), SAM3 "hook" instances -> hook_row.register_row
(the six-hook row fitted to the depth; index by the map prior when the fit is within 15 mm of the map, else by the
row or tray ends, else ambiguous), and goes back; an ambiguous row or a missing target hook is an abstain. The hang
uses the registered tip and base of the target hook. --reg big moves the shelf 1-2 cm and 1-3 deg (map-prior
index fails past 15 mm; the six hooks are identical, 43 mm apart), so B and D show what a wrong map costs.

The world's shelf is moved by a registration error fixed per episode (1, 2 or 4 mm and 0.2, 0.5 or 1 deg about the
shelf's centre, cycled by seed, random directions); the robot's map keeps the shelf where the scene file has it.
Slip comes from the dynamics: squeeze 6-10 N, ring and finger friction x0.6-1.4, fob mass x0.8-1.2 per episode.
Hooks 1, 2, 4, 5, 6 by seed (3 holds the AirPods case). The vertical pinch only (no tilted candidates).

Reported per branch: threaded before release, hung after the gripper backs out, still hung 5 s later with the arm
home (the pass count), ring error at the hook tip against the real hook, slip during the carry, robot contacts.
Pass (Astra): >= 85 % retained and within 5 points of A, no unintended hard collisions.

    MUJOCO_GL=egl python key_hang_eval.py [--scenes 100] [--workers 6]
"""
import argparse
import json
import os
from multiprocessing import Pool

import mujoco
import numpy as np

import key_pick_eval as pe
import key_skill as ks
import piper_hang_demo as hang
from hang_test import BAR_H, BEND, BEND_X, HOOK_TOP, HOOK_X, TIP_X, inside_loop, ring_frame

SEED0 = 300_000
HOOKS = (1, 2, 4, 5, 6)
REG = ((0.001, 0.2), (0.002, 0.5), (0.004, 1.0))    # shelf registration error: m, deg
REG_BIG = ((0.01, 1.0), (0.015, 2.0), (0.02, 3.0))   # --reg big: the shelf moved off the map (hook_data.py range)
HOOK_LOOK = (0.23, -0.125, 0.345)                    # wrist look at the row: back from the tips, y (middle), z
SHELF_C = np.array([0.655, -0.125, 0.36])            # rotation centre, the shelf's middle
BRANCHES = {"A": (True, None, False), "B": (False, None, False), "C": (True, "closure", False),
            "D": (False, "closure", False), "E": (False, None, True), "F": ("register", None, False)}   # map, o, refresh
H = None


def init(model_path, place="near", ring="stand", physics=False, sam=None, reg=REG):
    global H
    pe.init(model_path, None, place, ring, physics, sam)
    m, d = pe.W["m"], pe.W["d"]
    s = m.body("hook_shelf").id
    hooks = {}
    for k in range(1, 7):
        g = m.geom(f"hook_shelf/hook{k}_base").id
        hooks[k] = (d.geom_xpos[m.geom(f"hook_shelf/hook{k}_end").id].copy(), d.geom_xpos[g] - [m.geom_size[g][0], 0, 0])
    ring = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "car_key_ring"]
    fingers = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in ("piper/link7", "piper/link8")]
    key = m.body("car_key").id
    H = dict(shelf=s, hooks=hooks, fric=ring + fingers, key=key, reg=reg,
             orig=(m.body_pos[s].copy(), m.body_quat[s].copy(), m.geom_friction.copy(), m.body_mass[key], m.body_inertia[key].copy()))


def perturb(m, rng, reg):
    """Move the shelf by the registration error and draw the slip parameters; returns the shelf's rotation and
    position (world from scene-file coordinates) and the squeeze."""
    pos, quat, fric, mass, inertia = H["orig"]
    axis = rng.normal(0, 1, 3)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis / np.linalg.norm(axis), np.radians(reg[1]))
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    t = rng.normal(0, 1, 3)
    t *= reg[0] / np.linalg.norm(t)
    m.body_pos[H["shelf"]] = SHELF_C + t - R @ SHELF_C
    m.body_quat[H["shelf"]] = q
    m.geom_friction[:] = fric
    m.geom_friction[H["fric"], 0] *= rng.uniform(0.6, 1.4)
    s = rng.uniform(0.8, 1.2)
    m.body_mass[H["key"]], m.body_inertia[H["key"]] = mass * s, inertia * s
    return R, m.body_pos[H["shelf"]].copy(), rng.uniform(6.0, 10.0)


def restore(m):
    pos, quat, fric, mass, inertia = H["orig"]
    m.body_pos[H["shelf"]], m.body_quat[H["shelf"]], m.geom_friction[:] = pos, quat, fric
    m.body_mass[H["key"]], m.body_inertia[H["key"]] = mass, inertia


def hung_shelf(m, d, y, R, t):
    """hang_test.hung (the hook through the ring, tip end) in the moved shelf's own coordinates."""
    c, n = ring_frame(m, d)
    c, n = R.T @ (c - t), R.T @ n
    if abs(n[0]) < 0.5 or not (TIP_X < c[0] < HOOK_X):
        return False
    zc = HOOK_TOP - BAR_H / 2 + max(0.0, BEND_X - c[0]) * np.tan(BEND)
    return inside_loop(m, d, R @ np.array([c[0], y, zc]) + t)


def register(m, d, arm, q):
    """Branch F's look at the row: there and back from q; returns hook_row's Row (None if the look is out of reach)."""
    import hook_row
    p = np.array([0.6336 - HOOK_LOOK[0], HOOK_LOOK[1], HOOK_LOOK[2]])
    try:
        q_look = arm.reach(p, hang.frame(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])), q)
    except AssertionError:
        return None
    if q_look is None:
        return None
    arm.move(np.array([q, q_look]), 2.5, hang.OPEN)
    arm.hold(q_look, 0.3, hang.OPEN)
    rgb, depth, _ = pe.W["views"].render(d, "wrist")
    K, Rc, tc = ks.camera(m, d, "wrist")
    dR, dt, f = pe.W["cam_err"]                                  # the episode's hand-eye error
    K, Rc, tc = K * np.r_[f, f, 1, 1], Rc @ dR, tc + Rc @ dt
    inst = pe.W["sam"](rgb, "hook", 0.2)
    masks = np.array([mk for mk, _, _ in inst]) if inst else np.zeros((0,) + depth.shape, bool)
    map_tip = np.array([H["hooks"][k][0] for k in range(1, 7)])
    map_base = np.array([H["hooks"][k][1] for k in range(1, 7)])
    row = hook_row.register_row(rgb, depth, K, Rc, tc, masks, np.array([s for _, s, _ in inst]), map_tip, map_base)
    arm.move(np.array([q_look, q]), 2.5, hang.OPEN)
    arm.hold(q, 0.3, hang.OPEN)
    return row


def episode(seed):
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    out, est = pe.perceive(seed, True)                      # hand-eye error on
    if est is None:
        return out
    ce, ne, c0, desk_z, q, _ = est
    rng = np.random.default_rng(seed + 1_000_000)
    hook, reg = HOOKS[seed % len(HOOKS)], H["reg"][(seed // len(HOOKS)) % len(H["reg"])]
    R, t, squeeze = perturb(m, rng, reg)
    mujoco.mj_forward(m, d)
    y = -0.016 - 0.043 * (hook - 1)
    E_nom, B_nom = H["hooks"][hook]
    out.update(hook=hook, reg_mm=reg[0] * 1e3, reg_deg=reg[1], squeeze=round(squeeze, 2),
               hook_tip_shift_mm=float(np.linalg.norm(R @ E_nom + t - E_nom) * 1e3))
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    for name, (truth_map, o, refresh) in BRANCHES.items():
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        arm.reset_counts()
        hooks = None if truth_map is True else (E_nom, B_nom)
        if truth_map == "register":
            if pe.W["sam"] is None:
                continue
            try:
                row = register(m, d, arm, q)
            except AssertionError:                              # the move to the look pose or back out of reach
                row = None
            got = None if row is None or row.ambiguous else row.hooks.get(hook)
            E_true = R @ E_nom + t
            reg_out = {"look_unreachable": row is None, "ambiguous": bool(row and row.ambiguous), "reason": row and row.reason,
                       "n_detected": row and row.n_detected, "target_seen": got is not None}
            if got is not None:                                  # which real hook the registered target is nearest
                tips = np.array([R @ H["hooks"][k][0] + t for k in range(1, 7)])
                reg_out.update(index_right=bool(np.argmin(np.linalg.norm(tips - got.tip, axis=1)) + 1 == hook),
                               reg_tip_err_mm=float(np.linalg.norm(got.tip - E_true) * 1e3))
            if got is None:                                     # the robot cannot tell a wrong index; it abstains only here
                out[name] = {"carried": False, "placed": False, "after": False, "abstain": True, **reg_out}
                continue
            hooks = (got.tip, got.base)
        try:
            r = hang.hang_key(m, d, arm, hook, q, log=lambda s: None, ring=(ce, ne), fob=c0, o=o,
                              min_top_z=desk_z + pe.FINGER_CLEAR, hooks=hooks,
                              squeeze=squeeze, refresh=refresh, hung_test=lambda m, d: hung_shelf(m, d, y, R, t))
        except (AssertionError, ValueError) as e:              # ValueError: no carry plan at all (hang_key's min())
            r = {"carried": False, "placed": False, "after": False, "plan_failed": str(e)[:80]}
        r["robot_hit"] = sorted(arm.robot_hit - {"hook_shelf"})
        r["robot_shelf_contact_steps"] = int("hook_shelf" in arm.robot_hit)
        if truth_map == "register":
            r.update(reg_out)
        out[name] = r
    restore(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default="data/key_kp/model.pt")
    ap.add_argument("--out", default="data/key_kp/hang_eval.json")
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--place", default="near", choices=["near", "wide"])
    ap.add_argument("--ring", default="stand", choices=["stand", "drop"])
    ap.add_argument("--physics", action="store_true", help="draw the fob mass and slot friction per scene")
    ap.add_argument("--truth-free", action="store_true", help="SAM3 coarse key, depth desk and clearance; adds branch F")
    ap.add_argument("--reg", default="small", choices=["small", "big"])
    ap.add_argument("--branches", default=None, help="run only these branches, e.g. AF")
    ap.add_argument("--variant", default=None, help="another loop object (loop_objects.py)")
    args = ap.parse_args()
    global BRANCHES
    if args.branches:                                            # the workers fork with this
        BRANCHES = {k: BRANCHES[k] for k in args.branches}
    if args.variant:
        os.environ["LOOP_VARIANT"] = args.variant                # read by key_skill.load() in every worker
    sam = None
    if args.truth_free:                                          # one SAM3 on the GPU serves every worker
        import multiprocessing as mp
        import perception as pc
        sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill")
        ready = mp.Event()
        mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start()
        if not ready.wait(600):
            raise SystemExit("SAM3 server did not start")
    reg = REG_BIG if args.reg == "big" else REG
    with Pool(args.workers, initializer=init, initargs=(str(ks.ROOT / args.model), args.place, args.ring, args.physics, sam, reg)) as pool:
        res = pool.map(episode, range(args.seed0, args.seed0 + args.scenes), chunksize=1)
    json.dump(res, open(ks.ROOT / args.out, "w"), indent=1)
    ok = [r for r in res if not r["rejected"] and not r.get("look_unreachable") and not r.get("not_found")]
    print(f"scenes {len(res)}: rejected {sum(r['rejected'] for r in res)}, look unreachable "
          f"{sum(bool(r.get('look_unreachable')) for r in res)}, run {len(ok)}; ring top error {np.median([r['top_err_mm'] for r in ok]):.2f} mm median")
    for name in BRANCHES:
        s = [r[name] for r in ok if name in r]
        if not s:
            continue
        if name == "F":
            print(f"  F registration: ambiguous {sum(bool(x.get('ambiguous')) for x in s)}, look unreachable "
                  f"{sum(bool(x.get('look_unreachable')) for x in s)}, target seen {sum(bool(x.get('target_seen')) for x in s)}, "
                  f"index right {sum(bool(x.get('index_right')) for x in s)}, WRONG {sum(x.get('index_right') is False for x in s)}; "
                  f"reasons {sorted({x.get('reason') for x in s if x.get('reason')})}; tip error "
                  f"{np.median([x['reg_tip_err_mm'] for x in s if 'reg_tip_err_mm' in x] or [np.nan]):.1f} mm median")
        tip = np.array([np.linalg.norm(x["tip_err_mm"]) for x in s if "tip_err_mm" in x])
        slip = np.array([np.linalg.norm(np.subtract(x["o_true_mm"], x["o_used_mm"])) for x in s if "o_used_mm" in x])
        line = (f"  {name}: threaded {sum(x['carried'] for x in s)}, hung {sum(x['placed'] for x in s)}, retained "
                f"{sum(x['after'] for x in s)}/{len(s)}, plan failed {sum('plan_failed' in x for x in s)}; tip error "
                f"{np.median(tip):.1f} median / {np.percentile(tip, 95):.1f} P95 mm; in-hand used vs measured {np.median(slip):.1f} mm median; "
                f"robot hit {sorted({h for x in s for h in x['robot_hit']})}")
        print(line)
        for reg in (REG_BIG if args.reg == "big" else REG):
            sub = [r[name] for r in ok if r["reg_mm"] == reg[0] * 1e3]
            print(f"     registration {reg[0] * 1e3:.0f} mm / {reg[1]} deg: retained {sum(x['after'] for x in sub)}/{len(sub)}")


if __name__ == "__main__":
    main()
