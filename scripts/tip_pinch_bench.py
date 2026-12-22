"""A thin pinch with the finger tips at any wire point the real arm reaches (2026-12-22). The user, after the first
real picks with the desk offset (real/pick/1222_1423: 3 of 4 rings got no plan; r7 stage 0: 6 of 20, rings facing
the robot or lying): the place real_pick pinches is good, but it plans too few ring states; pinching the thin wire
with the tips, the ring tilted or not, then lifting should hold it unless the ring lies stuck to the desk. Learn
that in sim on the variations that failed.

Scene: a key_pinch_bench key (coupling mix: ball, perp = the user's key, par) dropped, then placed in the real
robot's desk frame (real_pick.Planner: desk_v1 with base_link at base_in_desk.json): the ring's centre 0.34-0.45 m
from the base, -10..35 deg right of its forward axis (the real keys: 0-12), turned at random, so rings face the
robot as often as they do on the desk. The planner sees what the real one sees: the ring's centre, axis and radius,
the key's points, and the attachment taken as the wire's point toward the key body's centre (real_pick's c0); not
the wire's radius or coils.

A candidate (bench frame; link6's frame, z the approach, y the closing axis; the bench fingers are the menagerie
mesh, ending at MESH_TIP 140 mm, the real ones at REAL_TIP 135 mm, so a real pose puts its ends where the bench's
are): the pinch point p on the wire at theta from the attachment (all round: a lying ring is highest next to its
body, which props it up); the closing axis turned phi about the wire's tangent from the ring's axis (0: the pads on
the ring's faces, real_pick's standing-ring pinch; 90: radial, one finger inside the ring); the
approach turned psi about the closing axis from the most downward direction square to it; the finger ends d past p
along the approach (thin); p at e along the fingers' width from their middle; the fingers OPEN_TIP each side of p;
squeeze F_TIP (5 N = effort 500). Kept if from above (the approach at least 20 deg below level), the finger ends
FLOOR above the desk, the open fingers clear the body and the desk (kpb.clear), and the real arm reaches it: the
TCP sent dz higher as real_pick sends it (desk_touch.json), IK 6 cm back along the approach and on the straight
line down, encoder limits, links and D455 off the desk, either closing sign.
Physics: kpb.execute (5 cm down along the approach, close, lift 10 cm, hold 1 s): held.

    python tip_pinch_bench.py --one 3                    # eval one held-out scene, print its rows
    python tip_pinch_bench.py --data 300 --per 24        # random kept and reached candidates -> ../data/tip_pinch/cands.json
    python tip_pinch_bench.py --score                    # -> scorer.pkl, first-pick rates held out by drop
    python tip_pinch_bench.py --eval 200                 # real_pick's planner vs the scorer's first reachable -> eval.json
"""
import argparse
import itertools
import json
import multiprocessing as mp
import pickle
import time
from types import SimpleNamespace

import mujoco
import numpy as np

import flat_pinch_bench as fp
import key_pinch_bench as kpb

OUT = fp.ROOT / "data/tip_pinch"
SPACE = dict(theta=tuple(range(0, 331, 30)), phi=(-75, -50, -25, 0, 25, 50, 75, 90), psi=(-50, -25, 0, 25, 50),
             d=(0.0015, 0.003, 0.0045), e=(-0.006, 0.0, 0.006))
MESH_TIP = 0.140                                  # the bench fingers' ends (menagerie mesh), link6 z
F_TIP = 5.0                                       # N per finger (effort 500)
OPEN_TIP = 0.004                                  # each finger's inner face this far from p when open (8 mm gap)
FLOOR = 0.002                                     # the finger ends above the desk (m): the arm's error after dz is ~1-2 mm
MIN_DOWN = np.sin(np.radians(20))                 # the approach at least this far below level
PLACE_R, PLACE_DEG = (0.34, 0.45), (-10.0, 35.0)  # where the ring's centre goes: from the base (m), right of its forward axis
REACH_TRIES = 300                                 # planning: hand directions tried in the scorer's order (a direction IK
                                                  # misses skips its other d, e: they move the hand 6 mm at most)
FEATURES = ("elev", "ring_r", "c_z", "att_z", "theta", "phi", "psi", "d", "e", "tilt", "close_z", "p_z", "low_z", "u_z", "t_z",
            "top_gap", "a_u", "att_a", "att_dist", "body_z", "body_a")
SCORER = OUT / "scorer.pkl"
_W = {}                                           # per process: the real planner, the finger end points


def ring_curve(c, n, R, k=96):
    b1 = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0])
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(n, b1)
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return c + R * (np.outer(np.cos(th), b1) + np.outer(np.sin(th), b2))


def tip_points():
    """The +y finger's mesh points within 2 cm of its end, hand frame (y from its inner face)."""
    if "tips" not in _W:
        P = fp.finger_points()
        _W["tips"] = P[P[:, 2] > MESH_TIP - 0.02]
    return _W["tips"]


def seen_ring(m, d, key):
    """(c, n, R, attachment, body centre) as the real planner gets them: the attachment is the wire's point toward
    the key body's centre."""
    c, n, R, _, _, _ = kpb.perceived(m, d, key)
    body = d.xpos[m.body("key_body").id].copy()
    h = body - c
    h -= (h @ n) * n
    att = c + R * h / max(np.linalg.norm(h), 1e-9)
    return c, n, R, att, body


def tip_pose(ring, g):
    """Bench hand pose for candidate g on ring (seen_ring): (origin, rotation, quat, opening, features) or None (a
    closing axis near vertical, an approach not from above, a finger end below FLOOR)."""
    c, n, R, att, body = ring
    Z = np.array([0, 0, 1.0])
    v = att - c
    v -= (v @ n) * n
    v /= np.linalg.norm(v)
    th = np.radians(g["theta"])
    u = np.cos(th) * v + np.sin(th) * np.cross(n, v)            # radial, out through p
    p = c + R * u
    t = np.cross(n, u)                                           # the wire's tangent at p
    ph = np.radians(g["phi"])
    close = np.cos(ph) * n + np.sin(ph) * u
    a0 = -Z - (-Z @ close) * close
    if np.linalg.norm(a0) < 0.3:
        return None
    a0 /= np.linalg.norm(a0)
    ps = np.radians(g["psi"])
    a = np.cos(ps) * a0 + np.sin(ps) * np.cross(close, a0)
    if a[2] > -MIN_DOWN:
        return None
    Rh = fp.frame(a, close)
    org = p - Rh @ [g["e"], 0, MESH_TIP - g["d"]]
    T = tip_points()
    low = min(float((org + (T + [0, OPEN_TIP, 0]) @ Rh.T)[:, 2].min()),
              float((org + (T * [1, -1, 1] - [0, OPEN_TIP, 0]) @ Rh.T)[:, 2].min()))
    if low < FLOOR:
        return None
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rh.flatten())
    top = ring_curve(c, n, R)[:, 2].max()
    f = dict(elev=kpb.elev(n), ring_r=R, c_z=c[2], att_z=att[2], theta=g["theta"], phi=g["phi"], psi=g["psi"], d=g["d"], e=g["e"],
             tilt=float(np.degrees(np.arccos(-a[2]))), close_z=float(abs(close[2])), p_z=float(p[2]), low_z=low, u_z=float(u[2]),
             t_z=float(abs(t[2])), top_gap=float(top - p[2]), a_u=float(a @ u), att_a=float((att - p) @ a),
             att_dist=float(np.linalg.norm(att - p)), body_z=float(body[2] - p[2]), body_a=float((body - p) @ a))
    return org, Rh, q, OPEN_TIP, f


def grid():
    keys = list(SPACE)
    for vals in itertools.product(*(SPACE[k] for k in keys)):
        yield dict(zip(keys, vals))


def X(rows, names=FEATURES):
    return np.array([[float(r.get(k, 0)) for k in names] for r in rows])


# --- the real arm --------------------------------------------------------------------------------------------------
def planner():
    """real_pick's dry Pick (its Planner: the real base, encoder limits, desk_touch dz), once per process."""
    if "pk" not in _W:
        import real_pick as rp
        a = SimpleNamespace(out=str(OUT / "dry"), dry=True, dry_hang="", air_test=False, hook="", hook_check="", obj="keychain",
                            can="can0", touch="", dz=None, grasp="auto")
        pk = rp.Pick(a)
        q_ov, _ = pk.overview_q()
        pk.q_dry = q_ov
        _W.update(pk=pk, rp=rp, q_ov=q_ov)
    return _W["pk"]


def placement(rng):
    """Bench -> desk frame for one scene: (yaw rotation, translation), the ring's centre put at a spot in reach."""
    P = planner().P
    fwd = P.Rb[:, 0] * [1, 1, 0]
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    ang, r = np.radians(rng.uniform(*PLACE_DEG)), rng.uniform(*PLACE_R)
    spot = P.base + r * (np.cos(ang) * fwd + np.sin(ang) * right)
    return kpb.rot([0, 0, 1], rng.uniform(-np.pi, np.pi)), np.r_[spot[:2], 0.0]


def reach(org, Rh, Rz, tr):
    """real_pick's checks for a bench hand pose put in the desk frame by (Rz, tr): (q_up, down) or None, with
    _W["miss"] "ik" when IK reaches neither closing sign."""
    pk = planner()
    rp, P, arm = _W["rp"], pk.P, pk.P.arm
    P.set_q(_W["q_ov"])
    _W["miss"] = "ik"
    for flip in (np.eye(3), np.diag([-1.0, -1.0, 1.0])):        # the other closing sign: the camera on the other side
        R = Rz @ Rh @ flip
        o6 = Rz @ (org + Rh @ [0, 0, MESH_TIP - rp.REAL_TIP]) + tr
        tcp = o6 + R @ [0, 0, rp.hang.TCP] + [0, 0, pk.dz]
        above = tcp - 0.06 * R[:, 2]
        for s in (_W["q_ov"], arm.home):
            q_up, ok = arm.ik(above, R, s, 1000, check=False)
            if ok:
                break
        else:
            continue
        _W["miss"] = "path"
        try:
            down = arm.line(above, R, tcp, R, q_up)
        except AssertionError:
            continue
        if any(P.check_enc(x)[1] for x in down) or not P.path_ok(list(down), need=0.004, fingers=False)[0]:
            continue
        return q_up, down
    return None


def facing(c, n):
    """How much the ring's axis points at the robot's base (1: the ring faces it), desk frame."""
    out = (c - planner().P.base)[:2]
    return float(abs(n[:2] @ out) / max(np.linalg.norm(n[:2]) * np.linalg.norm(out), 1e-9))


def info_for(i, key, ok, m, d, ring, Rz, tr):
    info = kpb.key_info(i, key, ok, m, d)
    info.pop("mass")                                             # never a feature (the user: overfitting); kept out of the rows too
    info["coupling"] = key.get("coupling", "ball")
    info["facing"] = round(facing(Rz @ ring[0] + tr, Rz @ ring[1]), 3)
    return info


# --- data ----------------------------------------------------------------------------------------------------------
def data_scene(args):
    """Up to `per` random kept candidates the real arm reaches on drop i (placed at random), each run from the
    settled state."""
    i, per = args
    key, m, d, state, ok = kpb.scene(i, seed0=200000)
    if not ok:
        return []
    rng = np.random.default_rng(300000 + i)
    Rz, tr = placement(rng)
    ring = seen_ring(m, d, key)
    info = info_for(i, key, ok, m, d, ring, Rz, tr)
    rows, tries, kept = [], 0, 0
    while len(rows) < per and tries < 40 * per:
        tries += 1
        g = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        g = {k: (v.item() if hasattr(v, "item") else v) for k, v in g.items()}
        p = tip_pose(ring, g)
        if p is None or not kpb.clear(m, d, p[0], p[2], p[3]):
            continue
        kept += 1
        org, Rh, q, o, f = p
        if reach(org, Rh, Rz, tr) is None:
            continue
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        try:
            r = kpb.execute(m, d, key, org, Rh, q, o, F_TIP)
        except Exception as e:                                   # a bad contact config: record it, keep going
            r = dict(held=False, hangs=False, error=repr(e))
        rows.append(dict(info, **{k: round(float(v), 5) for k, v in f.items()}, **r))
    mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    for r in rows:
        r.update(tries=tries, kept=kept)
    return rows


def score(src=OUT / "cands.json", dst=SCORER, label="held"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    rows = [r for r in json.load(open(src)) if "error" not in r]
    y = np.array([r[label] for r in rows], int)
    G = np.array([r["i"] for r in rows])
    Xa = X(rows)
    mk = lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=400, min_samples_leaf=20,
                                                l2_regularization=1.0, random_state=0)
    p = np.zeros(len(rows))
    for tr, te in GroupKFold(5).split(Xa, y, G):
        p[te] = mk().fit(Xa[tr], y[tr]).predict_proba(Xa[te])[:, 1]
    by = {}
    for gi in np.unique(G):
        k = np.where(G == gi)[0]
        cp = rows[k[0]]["coupling"]
        for name, v in (("top", y[k[np.argmax(p[k])]]), ("random", y[k].mean()), ("oracle", y[k].max())):
            by.setdefault(cp, {}).setdefault(name, []).append(v)
            by.setdefault("all", {}).setdefault(name, []).append(v)
    print(f"{len(rows)} candidates on {len(np.unique(G))} drops, {label} {y.mean():.2f}; first pick held out by drop:")
    for cp, v in by.items():
        print(f"  {cp:5s} n {len(v['top']):3d}: scorer top {np.mean(v['top']):.2f}, random {np.mean(v['random']):.2f}, "
              f"oracle {np.mean(v['oracle']):.2f}")
    clf = mk().fit(Xa, y)
    clf.tp_features = FEATURES
    pickle.dump(clf, open(dst, "wb"))
    print("saved", dst)


# --- eval ----------------------------------------------------------------------------------------------------------
def to_bench(q, Rz, tr, dz):
    """A real plan's last joints -> the bench hand's pose (org, Rh, quat) whose finger ends are where the real ones
    land (commanded dz higher, the arm going dz lower)."""
    rp, arm = _W["rp"], _W["pk"].P.arm
    p, R = arm.pose(q)
    o6 = p - R @ [0, 0, rp.hang.TCP] - [0, 0, dz]
    Rh = Rz.T @ R
    org = Rz.T @ (o6 - tr) - Rh @ [0, 0, MESH_TIP - rp.REAL_TIP]
    qq = np.zeros(4)
    mujoco.mju_mat2Quat(qq, Rh.flatten())
    return org, Rh, qq


def key_points(m, d, Rz, tr, step=0.003):
    """The key body's boxes filled with points, desk frame: real_pick's key points from the overview, made exact."""
    kb, out = m.body("key_body").id, []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != kb or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        ax = [np.linspace(-h, h, max(2, int(2 * h / step) + 1)) for h in m.geom_size[g]]
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        out.append(G @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.vstack(out) @ Rz.T + tr


def eval_scene(i, clf=None):
    """One drop placed in front of the real robot: real_pick's planner (the flat branch past FLAT_ELEV, else or after
    it the standing-ring pinch) and the scorer's first reachable tip pinch, each run in the bench."""
    pk = planner()
    rp, kpe = _W["rp"], __import__("key_pick_eval")
    key, m, d, state, ok = kpb.scene(i, seed0=400000)
    if not ok:
        return []
    rng = np.random.default_rng(500000 + i)
    Rz, tr = placement(rng)
    ring = seen_ring(m, d, key)
    c, n, R, att, body = ring
    info = info_for(i, key, ok, m, d, ring, Rz, tr)
    rows = []

    def run(mt, org, Rh, qq, o, F, extra):
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        try:
            r = kpb.execute(m, d, key, org, Rh, qq, o, F)
        except Exception as e:
            r = dict(held=False, hangs=False, error=repr(e))
        rows.append(dict(info, method=mt, planned=True, **extra, **r))

    # real_pick as it is now (it sets kpb.fp.TIP and kpb.FLOOR_Z for its flat branch; this file uses neither)
    t0 = time.time()
    cd, nd = Rz @ c + tr, Rz @ n
    F = dict(c=cd, n=nd, P=ring_curve(cd, nd, R))
    kpe.W["key_pts"] = key_points(m, d, Rz, tr)
    pk.q_dry = _W["q_ov"]
    g = pk.flat_grasp(F, Rz @ body + tr) if kpb.elev(n) >= rp.FLAT_ELEV else None
    branch = "flat" if g else "stand"
    if g is None:
        g = pk.grasp(F)
    kpe.W["key_pts"] = None
    if g is None:
        rows.append(dict(info, method="real_pick", planned=False, held=False, secs=round(time.time() - t0, 1)))
    else:
        org, Rh, qq = to_bench(g["down"][-1], Rz, tr, pk.dz)
        flat = bool(g.get("flat"))
        run("real_pick", org, Rh, qq, g["open_um"] / 2e6 if flat else rp.hang.OPEN, rp.FLAT_F if flat else rp.EFFORT / 100,
            dict(branch=branch, secs=round(time.time() - t0, 1)))

    # the tip pinch: candidates in the scorer's order (random without one), the first kept and reached; clear checked
    # on the settled key (the real_pick run left it lifted; eval.json of 12-22 had this unchecked after a real_pick run)
    mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m, d)
    t0 = time.time()
    cands = [(gg, p) for gg in grid() for p in [tip_pose(ring, gg)] if p is not None]
    tried, picked, dead = 0, None, set()
    if cands:
        sc = clf.predict_proba(X([p[4] for _, p in cands], clf.tp_features))[:, 1] if clf is not None else rng.random(len(cands))
        for k in np.argsort(-sc):
            gg, (org, Rh, qq, o, f) = cands[k]
            way = (gg["theta"], gg["phi"], gg["psi"])
            if way in dead or not kpb.clear(m, d, org, qq, o):
                continue
            tried += 1
            if reach(org, Rh, Rz, tr) is not None:
                picked = (gg, org, Rh, qq, o, float(sc[k]))
                break
            if _W["miss"] == "ik":
                dead.add(way)
                if len(dead) >= REACH_TRIES:
                    break
    if picked is None:
        rows.append(dict(info, method="tip", planned=False, held=False, cands=len(cands), tried=tried, secs=round(time.time() - t0, 1)))
    else:
        gg, org, Rh, qq, o, s = picked
        run("tip", org, Rh, qq, o, F_TIP, dict(**gg, score=round(s, 3), cands=len(cands), tried=tried, secs=round(time.time() - t0, 1)))
    return rows


def eval_job(i):
    clf = pickle.load(open(SCORER, "rb")) if SCORER.exists() else None
    return eval_scene(i, clf)


# --- a real fit ----------------------------------------------------------------------------------------------------
def plan_real(F, c0, key_pts=None, clf=None):
    """The tip pinch for a real fit (real_pick's F: c, n, curve P; c0 the key's overview centre; key_pts its overview
    points): candidates in the scorer's order, the first the real arm reaches whose open finger boxes miss the key's
    points off the ring (the bench's clear() needs the true key). Returns a dict like real_pick.grasp's, or None
    (why: _W["why"])."""
    import collections
    import loop_fit as lf
    pk = planner()
    rp, P, arm = _W["rp"], pk.P, pk.P.arm
    c, n, curve = (np.asarray(F[k], float) for k in ("c", "n", "P"))
    n = n if n[2] >= 0 else -n
    dv = curve - c
    dv -= np.outer(dv @ n, n)
    R = float(np.median(np.linalg.norm(dv, axis=1)))
    body = np.asarray(c0, float)
    h = body - c
    h -= (h @ n) * n
    ring = (c, n, R, c + R * h / max(np.linalg.norm(h), 1e-9), body)
    cands = [(g, p) for g in grid() for p in [tip_pose(ring, g)] if p is not None]
    why = _W["why"] = collections.Counter(cands=len(cands))
    if not cands:
        return None
    sc = clf.predict_proba(X([p[4] for _, p in cands], clf.tp_features))[:, 1] if clf is not None else np.zeros(len(cands))
    key = None if key_pts is None or not len(key_pts) else key_pts[lf.polyline_dist(key_pts, curve) > 0.004] + [0, 0, pk.dz]
    dead = set()
    for k in np.argsort(-sc, kind="stable"):
        g, (org, Rh, _, o, f) = cands[k]
        way = (g["theta"], g["phi"], g["psi"])
        if way in dead:
            continue
        r = reach(org, Rh, np.eye(3), np.zeros(3))
        if r is None:
            why["reach " + _W["miss"]] += 1
            if _W["miss"] == "ik":
                dead.add(way)
                if len(dead) >= REACH_TRIES:
                    break
            continue
        q_up, down = r
        P.fingers(o)
        boxes = arm.boxes(down[-1], arm.finger_geoms)
        P.fingers(rp.hang.OPEN)
        if key is not None and len(key) and any(np.all(np.abs((key - bc) @ Rb) < hb + 0.001, axis=1).any() for bc, Rb, hb in boxes):
            why["key"] += 1
            continue
        return dict(tip=True, q_up=q_up, down=down, open_um=int(round(2 * o * 1e6)), score=float(sc[k]), cand=int(k), g=g,
                    rim_turn=f"theta {g['theta']} phi {g['phi']} psi {g['psi']} d {g['d'] * 1e3:.1f} e {g['e'] * 1e3:.0f}",
                    floor=float(f["low_z"]), ring_r=R, dz=pk.dz)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=int, default=0)
    ap.add_argument("--per", type=int, default=24)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--eval", type=int, default=0)
    ap.add_argument("--one", type=int, default=-1, help="eval one scene, print its rows")
    ap.add_argument("--one-data", type=int, default=-1, help="data on one drop, print its rows")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    kpb.COUPLING = "mix"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.score:
        return score()
    if a.one >= 0 or a.one_data >= 0:
        for r in (eval_job(a.one) if a.one >= 0 else data_scene((a.one_data, a.per))):
            print(r)
        return print(f"{time.time() - t0:.1f} s")
    out, jobs, fn = ((OUT / "cands.json", [(i, a.per) for i in range(a.data)], data_scene) if a.data
                     else (OUT / "eval.json", list(range(a.eval)), eval_job))
    rows, done = [], 0
    with mp.Pool(a.workers) as pool:
        for rs in pool.imap_unordered(fn, jobs):
            rows += rs
            done += 1
            if done % 10 == 0:
                print(f"{done}/{len(jobs)} drops, {len(rows)} rows ({time.time() - t0:.0f} s)", flush=True)
                json.dump(rows, open(out, "w"))
    json.dump(rows, open(out, "w"))
    print(f"done {len(jobs)} drops in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
