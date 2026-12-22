"""The centre grasp: a side of the ring between the pads' middles, closed (2026-12-22). The user, after the tip pinch
(tip_pinch_bench.py) closed on nothing 3 of 4 times on the real arm (real/pick/1222_1638): the closing axis need not
be aligned with a tilted ring's axis; put one side of the ring deep between the pads and close, and the closing
pads stand the tilted ring up and hold it; rings tilted little keep the old across pinch (real_pick.grasp); but too
deep leaves no hole past the finger ends for the hook.

Realism the tip pinch bench lacked (its 1.5-4.5 mm pinches held in sim): the fingers coupled as on the real gripper
(one motor: the first finger to touch pushes the ring until the other one does), the ring planned from a noisy fit
(kpb.perceived: centre 1 mm, axis 5 deg, radius 0.5 mm) and the hand landing ERR_SD off its target.

A candidate (bench frame, link6's: z the approach, y the closing axis), v2 after Astra (sim/astra/grasp_design/r1) and
a v1 run whose random rim points mostly sat low on the ring: the wire point p at theta from the ring's highest point;
the reference closing axis horizontal and square to the wire there (at the top: the ring axis's horizontal part),
turned yaw about the vertical (the misalignment the user means), square to the approach; the approach leans lean from
straight down toward the robot's base (the arm reaches little straight down); the wire's centre depth from the finger
ends along the approach; the jaws' middle shift toward the ring centre's side (the arc that goes in between the pads
runs that way); the fingers open each side; squeeze F. Kept as tip_pinch_bench keeps its: from above, the finger ends
FLOOR above the desk, clear of the body and desk, reached by the real arm.
Per drop: real_pick's across pinch (as it is), tip_pinch_bench's scorer pick, and `per` random centre grasps, all
under the same realism, each planned on its own noisy fit, the hand landing ERR_SD (one of three) off. Labels: held;
stood (the lifted ring square to the closing axis); hole_mm, how far the ring's inner edge hangs past the finger ends
(the hook threads through there); jaw_mm before the lift; the lifted ring's centre and axis in the hand frame (the
hang planner has to know where a ring that turned in the grasp ended up).

    python centre_grasp_bench.py --one 3            # one drop, print its rows
    python centre_grasp_bench.py --data 300 --per 12   # -> ../data/centre_grasp/rows.json
    python centre_grasp_bench.py --eval 300            # plan_centre vs the across pinch -> ../data/centre_grasp/eval.json
"""
import argparse
import json
import multiprocessing as mp
import pickle
import time

import mujoco
import numpy as np

import flat_pinch_bench as fp
import key_pinch_bench as kpb
import piper_hang_demo as hang
import tip_pinch_bench as tp

OUT = fp.ROOT / "data/centre_grasp"
SPACE = dict(theta=(-40, -20, 0, 20, 40), yaw=(-40, -20, 0, 20, 40), lean=(0, 15, 30, 45), depth=(0.003, 0.005, 0.007, 0.009, 0.011),
             open=(0.006, 0.008, 0.010), shift=(0.0, 0.002, 0.004), F=(5.0, 10.0))
ERR_SD = (0.001, 0.002, 0.003)     # m per axis: where the hand lands, after the 10 mm desk correction (real: 1-2 mm, Astra 1-3)
PLAN = dict(lean=(15, 30, 45), yaw=(0, 20, -20), theta=(0, 20, -20, 40, -40), depth=0.005, open=0.010, shift=0.002, F=10.0)
EVAL_SD = 0.002            # --eval: the hand lands this per axis off
REAL_FLOOR = 0.004         # plan_real: the finger ends this far above the fitted desk (real_pick.FLOOR: sim 2 mm + 2)
GRAV = 0.85                # stood_ring: the lifted ring's centre lies from the wire this far of the way from the approach
                           # toward gravity, the wire STOOD_IN deeper than planned (eval_inhand.json, 110 held and stood:
STOOD_IN = 0.003           # median 3.2 mm off in the pads' plane, 90th 7.4; the across pinch's straight-out model 3.8/2.0)
TCP_TIP = 0.003            # real_pick runs with --tip 3 (the TCP 3 mm nearer the finger ends: the across pinch's wire 2 mm in)
STOOD = 0.75               # |ring axis . closing axis| after the lift: the ring lies flat between the pads


def centre_pose(ring, g, base):
    """Bench hand pose for candidate g, the robot's base at bench point base: (origin, rotation, quat, opening,
    features) or None (the wire near vertical there, a finger end below the floor)."""
    c, n, R, att, body = ring
    Z = np.array([0, 0, 1.0])
    v = Z - (Z @ n) * n                                          # the ring's highest point's way (a lying ring: away from the attachment)
    if np.linalg.norm(v) < 0.1:
        v = c - att
        v -= (v @ n) * n
    v /= np.linalg.norm(v)
    th = np.radians(g["theta"])
    u = np.cos(th) * v + np.sin(th) * np.cross(n, v)
    p = c + R * u
    t = np.cross(n, u)
    if abs(t[2]) > 0.8:
        return None
    ref = np.cross(Z, t)
    ref /= np.linalg.norm(ref)
    close = kpb.rot(Z, np.radians(g["yaw"])) @ ref
    b = (base - p) * [1, 1, 0]                                   # the approach leans lean from straight down, the hand toward the
    b /= np.linalg.norm(b)                                       # base (the arm reaches little straight down: J5 limit)
    a = -np.cos(np.radians(g["lean"])) * Z - np.sin(np.radians(g["lean"])) * b
    close = close - (close @ a) * a
    close /= np.linalg.norm(close)
    Rh = fp.frame(a, close)
    side = np.sign(close @ (c - p)) or 1.0
    org = p + side * g["shift"] * close - Rh @ [0, 0, tp.MESH_TIP - g["depth"]]
    T = tp.tip_points()
    o = g["open"]
    low = min(float((org + (T + [0, o, 0]) @ Rh.T)[:, 2].min()), float((org + (T * [1, -1, 1] - [0, o, 0]) @ Rh.T)[:, 2].min()))
    if low < tp.FLOOR:
        return None
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rh.flatten())
    f = dict(elev=kpb.elev(n), ring_r=R, theta=g["theta"], yaw=g["yaw"], lean=g["lean"], depth=g["depth"], open=o, shift=g["shift"], F=g["F"],
             close_z=float(abs(close[2])),
             p_z=float(p[2]), low_z=low, top_gap=float(tp.ring_curve(c, n, R)[:, 2].max() - p[2]), t_z=float(abs(t[2])),
             n_close=float(abs(n @ close)), att_dist=float(np.linalg.norm(att - p)), body_z=float(body[2] - p[2]))
    return org, Rh, q, o, f


def hole_mm(m, d, key):
    """How far the lifted ring's inner edge reaches past the finger ends (mm, hand frame; negative: inside the pads)."""
    rb, hid = m.body("ring").id, m.body("hand").id
    R, wr = key["ring_r"], key["wire"]
    ph = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    W = d.xpos[rb] + np.c_[-R + R * np.cos(ph), R * np.sin(ph), np.zeros_like(ph)] @ d.xmat[rb].reshape(3, 3).T
    H = (W - d.xpos[hid]) @ d.xmat[hid].reshape(3, 3)
    return round(float(H[:, 2].max() - wr - tp.MESH_TIP) * 1e3, 1)


def in_hand(m, d, key):
    """The lifted ring's centre (mm) and axis, and gravity's direction, in the hand frame."""
    rb, hid = m.body("ring").id, m.body("hand").id
    Rr, Rhd = d.xmat[rb].reshape(3, 3), d.xmat[hid].reshape(3, 3)
    c = d.xpos[rb] + Rr @ [-key["ring_r"], 0, 0]
    return (np.round(Rhd.T @ (c - d.xpos[hid]) * 1e3, 1).tolist(), np.round(Rhd.T @ Rr[:, 2], 3).tolist(),
            np.round(Rhd.T @ [0, 0, -1.0], 4).tolist())


def run(m, d, key, state, org, Rh, q, o, F, rng, sd):
    """The grasp from the settled state, the hand landing sd per axis off: the bench's labels plus stood, hole and the
    ring in the hand."""
    mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m, d)
    err = rng.normal(0, sd, 3)
    try:
        r = kpb.execute(m, d, key, org + err, Rh, q, o, F)
    except Exception as e:
        return dict(held=False, stood=False, hole_mm=None, error=repr(e))
    stood = bool(r["held"] and r["n_dot_close"] > STOOD)
    c_hand, n_hand, g_hand = in_hand(m, d, key) if r["held"] else (None, None, None)
    return dict(r, stood=stood, hole_mm=hole_mm(m, d, key) if r["held"] else None, err_sd=sd, err_mm=np.round(err * 1e3, 2).tolist(),
                c_hand=c_hand, n_hand=n_hand, g_hand=g_hand)


def setup():
    """Once per process: real_pick's planner with the TCP where --tip 3 puts it, the coupled hand."""
    if "pk" not in tp._W:
        hang.TCP += TCP_TIP
        tp.planner()
    kpb.COUPLED = True


def noisy_ring(m, d, key, rng):
    c, n, R, _, _, _ = kpb.perceived(m, d, key, rng)
    body = d.xpos[m.body("key_body").id] + rng.normal(0, 0.003, 3) * [1, 1, 0]
    h = body - c
    h -= (h @ n) * n
    return c, n, R, c + R * h / max(np.linalg.norm(h), 1e-9), body


def data_scene(args):
    i, per = args
    setup()
    pk, rp, kpe = tp.planner(), tp._W["rp"], __import__("key_pick_eval")
    key, m, d, state, ok = kpb.scene(i, seed0=600000)
    if not ok:
        return []
    rng = np.random.default_rng(700000 + i)
    Rz, tr = tp.placement(rng)
    sd = lambda: ERR_SD[rng.integers(len(ERR_SD))]
    base = Rz.T @ (pk.P.base - tr)
    ring = noisy_ring(m, d, key, rng)
    info = tp.info_for(i, key, ok, m, d, tp.seen_ring(m, d, key), Rz, tr)
    rows = []

    # the across pinch (real_pick.grasp; the flat branch is not run here), planned on the noisy fit
    c, n, R, att, body = ring
    cd, nd = Rz @ c + tr, Rz @ n
    kpe.W["key_pts"] = tp.key_points(m, d, Rz, tr)
    pk.q_dry = tp._W["q_ov"]
    g = pk.grasp(dict(c=cd, n=nd, P=tp.ring_curve(cd, nd, R)))
    kpe.W["key_pts"] = None
    if g is None:
        rows.append(dict(info, method="across", planned=False, held=False, stood=False))
    else:
        org, Rh, qq = tp.to_bench(g["down"][-1], Rz, tr, pk.dz)
        rows.append(dict(info, method="across", planned=True, depth=round(rp.REAL_TIP - rp.hang.TCP, 4),   # the wire at the TCP
                         **run(m, d, key, state, org, Rh, qq, rp.hang.OPEN, rp.EFFORT / 100, rng, sd())))

    # the tip pinch the scorer picks (its clear checks on the settled key, not the across run's lifted one)
    mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m, d)
    clf = tp._W.setdefault("clf", pickle.load(open(tp.SCORER, "rb")))
    cands = [(gg, p) for gg in tp.grid() for p in [tp.tip_pose(ring, gg)] if p is not None]
    picked, dead = None, set()
    if cands:
        sc = clf.predict_proba(tp.X([p[4] for _, p in cands], clf.tp_features))[:, 1]
        for k in np.argsort(-sc):
            gg, (org, Rh, qq, o, f) = cands[k]
            way = (gg["theta"], gg["phi"], gg["psi"])
            if way in dead or not kpb.clear(m, d, org, qq, o):
                continue
            if tp.reach(org, Rh, Rz, tr) is not None:
                picked = (gg, org, Rh, qq, o)
                break
            if tp._W["miss"] == "ik":
                dead.add(way)
                if len(dead) >= tp.REACH_TRIES:
                    break
    if picked is None:
        rows.append(dict(info, method="tip", planned=False, held=False, stood=False))
    else:
        gg, org, Rh, qq, o = picked
        rows.append(dict(info, method="tip", planned=True, **gg, **run(m, d, key, state, org, Rh, qq, o, tp.F_TIP, rng, sd())))

    # random centre grasps the arm reaches
    tries, kept = 0, 0
    while sum(r["method"] == "centre" for r in rows) < per and tries < 20 * per:
        tries += 1
        g = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        g = {k: (v.item() if hasattr(v, "item") else v) for k, v in g.items()}
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)   # the last run left the key lifted
        mujoco.mj_forward(m, d)
        ring = noisy_ring(m, d, key, rng)
        p = centre_pose(ring, g, base)
        if p is None or not kpb.clear(m, d, p[0], p[2], p[3]):
            continue
        kept += 1
        org, Rh, qq, o, f = p
        if tp.reach(org, Rh, Rz, tr) is None:
            continue
        rows.append(dict(info, method="centre", planned=True, **{k: round(float(v), 5) for k, v in f.items()},
                         **run(m, d, key, state, org, Rh, qq, o, g["F"], rng, sd())))
    for r in rows:
        r.update(tries=tries, kept=kept)
    return rows


def plan_centre(m, d, ring, base, Rz, tr, depth=PLAN["depth"], ways=None):
    """The rule the rows.json data points to (rings 30+ up: |yaw| 0-20 held 0.78-0.82, 40 0.47; 20 mm open 0.77, 12 mm
    0.52; lean 15 0.71, 45 0.63; theta no matter): the first (lean, yaw, theta) in PLAN's order whose pose is clear of
    the settled key and reached by the arm, as (g, pose), or None."""
    for lean, yaw, th in ways or [(l, y, t) for l in PLAN["lean"] for y in PLAN["yaw"] for t in PLAN["theta"]]:
        g = dict(theta=th, yaw=yaw, lean=lean, depth=depth, open=PLAN["open"], shift=PLAN["shift"], F=PLAN["F"])
        p = centre_pose(ring, g, base)
        if p is not None and kpb.clear(m, d, p[0], p[2], p[3]) and tp.reach(p[0], p[1], Rz, tr) is not None:
            return g, p
    return None


def eval_scene(i):
    """--eval: one new drop, one noisy fit, the hand EVAL_SD off: real_pick's across pinch, and plan_centre at depth 5
    mm (then the same way at 3 and 7 mm)."""
    setup()
    pk, rp, kpe = tp.planner(), tp._W["rp"], __import__("key_pick_eval")
    key, m, d, state, ok = kpb.scene(i, seed0=800000)
    if not ok:
        return []
    rng = np.random.default_rng(900000 + i)
    Rz, tr = tp.placement(rng)
    base = Rz.T @ (pk.P.base - tr)
    ring = noisy_ring(m, d, key, rng)
    info = dict(tp.info_for(i, key, ok, m, d, tp.seen_ring(m, d, key), Rz, tr), fit_up=round(90 - kpb.elev(ring[1]), 1))
    rows = []
    c, n, R, att, body = ring
    cd, nd = Rz @ c + tr, Rz @ n
    kpe.W["key_pts"] = tp.key_points(m, d, Rz, tr)
    pk.q_dry = tp._W["q_ov"]
    g = pk.grasp(dict(c=cd, n=nd, P=tp.ring_curve(cd, nd, R)))
    kpe.W["key_pts"] = None
    if g is None:
        rows.append(dict(info, method="across", planned=False, held=False, stood=False))
    else:
        org, Rh, qq = tp.to_bench(g["down"][-1], Rz, tr, pk.dz)
        rows.append(dict(info, method="across", planned=True, depth=round(rp.REAL_TIP - rp.hang.TCP, 4),
                         **run(m, d, key, state, org, Rh, qq, rp.hang.OPEN, rp.EFFORT / 100, rng, EVAL_SD)))
    way = None
    for dp in (PLAN["depth"], 0.003, 0.007):
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        got = None if dp != PLAN["depth"] and way is None else plan_centre(m, d, ring, base, Rz, tr, dp, way)
        mt = f"centre{dp * 1e3:.0f}"
        if got is None:
            rows.append(dict(info, method=mt, planned=False, held=False, stood=False))
            continue
        gg, (org, Rh, qq, o, f) = got
        way = way or [(gg["lean"], gg["yaw"], gg["theta"])]
        rows.append(dict(info, method=mt, planned=True, **{k: round(float(v), 5) for k, v in f.items()},
                         **run(m, d, key, state, org, Rh, qq, o, gg["F"], rng, EVAL_SD)))
    return rows


# --- a real fit ----------------------------------------------------------------------------------------------------
def plan_real(F, c0, key_pts=None, depths=(PLAN["depth"], 0.003)):
    """plan_centre for a real fit (real_pick's F: c, n, curve P; c0 the key's overview centre; key_pts its overview
    points) on tip_pinch_bench's planner (real_pick's Pick in tp._W["pk"]): the first way in PLAN's order whose finger
    ends stay REAL_FLOOR above the desk, that the real arm reaches, and whose open finger boxes miss the key's points
    off the ring (the bench's clear() needs the true key). A dict like real_pick.grasp's, or None (why: tp._W["why"])."""
    import collections
    import loop_fit as lf
    pk = tp.planner()
    rp, P, arm = tp._W["rp"], pk.P, pk.P.arm
    c, n, curve = (np.asarray(F[k], float) for k in ("c", "n", "P"))
    n = n if n[2] >= 0 else -n
    dv = curve - c
    dv -= np.outer(dv @ n, n)
    R = float(np.median(np.linalg.norm(dv, axis=1)))
    body = np.asarray(c0, float)
    h = body - c
    h -= (h @ n) * n
    ring = (c, n, R, c + R * h / max(np.linalg.norm(h), 1e-9), body)
    key = None if key_pts is None or not len(key_pts) else key_pts[lf.polyline_dist(key_pts, curve) > 0.004] + [0, 0, pk.dz]
    why = tp._W["why"] = collections.Counter()
    ways = [(d, l, y, t) for d in depths for l in PLAN["lean"] for y in PLAN["yaw"] for t in PLAN["theta"]]
    for k, (depth, lean, yaw, th) in enumerate(ways):            # depth 3 mm after 5: as held (eval.json), 2 mm higher
        g = dict(theta=th, yaw=yaw, lean=lean, depth=depth, open=PLAN["open"], shift=PLAN["shift"], F=PLAN["F"])
        p = centre_pose(ring, g, P.base)
        if p is None or p[4]["low_z"] < REAL_FLOOR:
            why["pose/floor"] += 1
            continue
        org, Rh, _, o, f = p
        r = tp.reach(org, Rh, np.eye(3), np.zeros(3))
        if r is None:
            why["reach " + tp._W["miss"]] += 1
            continue
        q_up, down = r
        P.fingers(o)
        boxes = arm.boxes(down[-1], arm.finger_geoms)
        P.fingers(rp.hang.OPEN)
        if key is not None and len(key) and any(np.all(np.abs((key - bc) @ Rb) < hb + 0.001, axis=1).any() for bc, Rb, hb in boxes):
            why["key"] += 1
            continue
        return dict(centre=True, q_up=q_up, down=down, open_um=int(round(2 * o * 1e6)), score=1 - k / len(ways), cand=k, g=g,
                    rim_turn=f"lean {lean} yaw {yaw} theta {th} depth {depth * 1e3:.0f} mm", floor=float(f["low_z"]), ring_r=R,
                    depth=depth, dz=pk.dz)
    return None


def stood_ring(p, Rt, depth, ring_r, tip, k=96):
    """Where a centre grasp leaves the ring after the straight lift, in the frame the TCP (p, Rt) is in: standing
    between the pads (its plane square to the closing axis y), the wire's centre depth inside the finger ends (tip past
    the TCP along z) and STOOD_IN more (the squeeze pushes it in), its centre ring_r past the wire toward u, the
    approach turned GRAV of the way toward gravity within the ring's plane. Returns (curve, centre, normal)."""
    y, z = Rt[:, 1], Rt[:, 2]
    gv = np.array([0, 0, -1.0]) - (np.array([0, 0, -1.0]) @ y) * y
    gv /= max(np.linalg.norm(gv), 1e-9)
    u = (1 - GRAV) * z + GRAV * gv
    u /= np.linalg.norm(u)
    wire = p + (tip - depth - STOOD_IN) * z
    c = wire + ring_r * u
    v = np.cross(y, u)
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return c + ring_r * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v)), c, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=int, default=0)
    ap.add_argument("--per", type=int, default=16)
    ap.add_argument("--one", type=int, default=-1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval", type=int, default=0)
    ap.add_argument("--first", type=int, default=0, help="--eval: drops from this index")
    ap.add_argument("--name", default="", help="output file name in data/centre_grasp")
    a = ap.parse_args()
    kpb.COUPLING = "mix"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.one >= 0:
        for r in data_scene((a.one, a.per)):
            print({k: v for k, v in r.items() if k not in ("half",)})
        return print(f"{time.time() - t0:.1f} s")
    rows, done, out = [], 0, OUT / (a.name or ("eval.json" if a.eval else "rows.json"))
    job, args = (eval_scene, list(range(a.first, a.first + a.eval))) if a.eval else (data_scene, [(i, a.per) for i in range(a.data)])
    with mp.Pool(a.workers) as pool:
        for rs in pool.imap_unordered(job, args):
            rows += rs
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(args)} drops, {len(rows)} rows ({time.time() - t0:.0f} s)", flush=True)
                json.dump(rows, open(out, "w"))
    json.dump(rows, open(out, "w"))
    print(f"done {len(args)} drops in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
