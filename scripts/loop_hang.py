"""Hang any loop object already in the hand (key_pick_eval's --loop pick), from what is known of its loop in the
TCP frame: the loop as a closed curve, and where the body is. No ring radius, no "centre RING_R below the pinch",
no closing axis assumed to be the loop's axis (curve candidates pinch at any rim point, turned and tilted).

The insertion is piper_hang_demo.hang_key's (the bent tip enters the loop from below and behind, the loop slides
down the tip past the bend), its geometry taken from the loop instead of the key's ring:
  target  the loop's interior point the hook aims at: the centroid of the curve (in its plane);
  Rh      the hand's orientation at the hook: the loop's normal onto the hang frame's loop axis (BETA from
          vertical, as the key's ring), the pinch-to-target direction onto the way in (a), with the sign that puts
          the body below the loop's plane (either, for a body in it); among the carries, the fewest objects within
          CLEAR, then the one that lifts the body least above the loop's plane on the way.
The insertion's own numbers (hang_key's tip tilt, way in, depth; a roll of the loop about the way in, a target
past the centroid, a turn of the hand about the loop's axis) are ins (INSERT's keys, RANGES for drawing them):
plan_hang plans one (IK only, the threading and the way back out included), run_hang runs a plan, and
insert_features describes one for the insertion scorer (loop_insert_data.py, loop_insert_score.py).

    r = hang_held(m, d, arm, hook, q, P_hand, body_hand, desk_z, grip)   # after a pick, the object held
"""
import numpy as np

from hang_test import _seg_dist, hung, loop_points, ring_frame, wire_dist
from piper_hang_demo import ASIDE, BETA, CLEAR, DELTA, GAMMA, KEY_CLEAR, LIFT, OPEN, RISE_TILT, spin, threaded

INSERT = dict(beta=BETA, gamma=GAMMA, roll=0.0, delta=DELTA, shift=0.0, psi=0.0)   # hang_key's insertion, the default
RANGES = dict(beta=(np.radians(10), np.radians(50)), gamma=(np.radians(10), np.radians(45)),
              roll=(np.radians(-30), np.radians(30)), delta=(0.0, 0.010), shift=(-0.004, 0.006),
              psi=(np.radians(-90), np.radians(90)))
BACK = 0.035                                                      # the way back out of the loop after letting go


def draw(rng):
    return {k: float(rng.uniform(*r)) for k, r in RANGES.items()}


def insertion(beta=BETA, gamma=GAMMA, roll=0.0, **_):
    """The way in along the hook's tip (beta up from level), the loop's way in (gamma down) and the loop's axis
    at the hook (beta from vertical, rolled about the way in by roll), all in the shelf's x-z plane but the roll."""
    a = np.array([np.cos(beta), 0, np.sin(beta)])
    n = np.array([-np.sin(beta), 0, np.cos(beta)])
    n = np.cos(roll) * n + np.sin(roll) * np.cross(a, n)
    return a, np.array([np.cos(gamma), 0, -np.sin(gamma)]), n


A, W_IN, N_HANG = insertion()


def loop_in_hand(P, p, R):
    """World curve P (n x 3) into the frame of the TCP at (p, R)."""
    return (np.asarray(P) - p) @ R


def loop_geometry(P_hand):
    """Target (the curve's centroid by arc length), unit normal and the in-plane pinch-to-target direction, all in
    the TCP frame (the TCP is the pinch)."""
    Q = np.r_[P_hand, P_hand[:1]]
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    mid = 0.5 * (Q[1:] + Q[:-1])
    t = (mid * seg[:, None]).sum(0) / seg.sum()
    k = np.linalg.svd(P_hand - t)[2][2]
    u = t - (t @ k) * k
    return t, k, u / max(np.linalg.norm(u), 1e-9)


def hang_frames(P_hand, body_hand, a=A, n_hang=N_HANG, shift=0.0, psi=0.0):
    """(Rh, sign) for the signs of the loop's axis at the hook (Rh maps the TCP frame to the world), and the loop's
    target and axis in the TCP frame. A body off the loop's plane must end below it (hang_key: on a hinge turning
    in the loop's plane, a body above twists the loop out of the pads), which leaves one sign; a body in the
    plane, both. psi turns the hand about the loop's axis: the pinch-to-target direction onto the way in turned
    by psi (the hand beside the hook instead of behind it)."""
    t, k, u = loop_geometry(P_hand)
    t = t + shift * u                                             # aimed past the centroid, away from the pinch
    f = (body_hand - t) @ k                                       # the body's side of the loop's plane
    Fh = np.c_[u, np.cross(k, u), k]
    a = np.cos(psi) * a + np.sin(psi) * np.cross(n_hang, a)
    out = []
    for s in ((-np.sign(f),) if abs(f) > 0.002 else (1, -1)):
        n = s * n_hang
        out.append((np.c_[a, np.cross(n, a), n] @ Fh.T, int(s)))
    return t, k, f, out


def lift_paths(arm, q, desk_z):
    """Up until the body is well off the desk: straight, tilted outward on the way (as hang_key's RISE_TILT), or
    not at all (the carry's own midpoint lift is all there is). [(joint path, R at the top, TCP at the top)]."""
    p0, R0 = arm.tcp()
    lifted = np.r_[p0[:2], max(p0[2], desk_z + KEY_CLEAR)]
    out = np.r_[p0[:2] - arm.d.xpos[arm.m.body("piper/base_link").id][:2], 0]
    side = np.cross([0, 0, 1.0], out / np.linalg.norm(out))
    rises = []
    for tilt in RISE_TILT:
        R1 = spin(side, -np.radians(tilt)) @ R0
        try:
            rises.append((arm.line(p0, R0, lifted, R1, q), R1, lifted))
            break
        except AssertionError:
            pass
    return rises + [(np.array([q]), R0, p0)]


def hook_ends(m, d, hook, hooks=None):
    """The hook's (tip end, base end): the robot's map's (hooks) or the simulator's."""
    if hooks is not None:
        return hooks
    g = m.geom(f"hook_shelf/hook{hook}_base").id
    return d.geom_xpos[m.geom(f"hook_shelf/hook{hook}_end").id].copy(), d.geom_xpos[g] - [m.geom_size[g][0], 0, 0]


def reachable(arm, pos, R, q0, tries=24, iters=300):
    """A quick IK check before arm.reach's full one: any of q0 and random seeds converges."""
    rng = np.random.default_rng(1)
    return any(arm.ik(pos, R, s, iters, check=False)[1] for s in [q0] + [rng.uniform(arm.lo, arm.hi) for _ in range(tries)])


def plan_hang(m, d, arm, hook, P_hand, body_hand, lifts, ins=None, sign=None, hooks=None):
    """One insertion's plan from the held state (lifts: lift_paths'): the carry, and the threading and the way
    back out checked for IK from where the carry ends. sign: only that sign of the loop's axis at the hook.
    Raises AssertionError when nothing is in reach."""
    ins = {**INSERT, **(ins or {})}
    A, W_IN, n_hang = insertion(**ins)
    delta = ins["delta"]
    E, B = hook_ends(m, d, hook, hooks)
    o, k, f, frames = hang_frames(P_hand, body_hand, A, n_hang, ins["shift"], ins["psi"])
    frames = [(Rh, s) for Rh, s in frames if sign is None or s == sign]
    way = [E - delta * A - 0.03 * W_IN - 0.04 * A,                # below and behind, clear of the shelf
           E - delta * A - 0.03 * W_IN,                           # 3 cm out along the way in
           E - delta * A,                                         # the tip's end in the loop, near its far wire
           B - delta * A + [0.002, 0, 0]]                         # down the tip, just past the bend
    lerp = lambda q0, q1: [(1 - s) * q0 + s * q1 for s in np.linspace(0, 1, 21)]
    f_side = float(np.sign(f)) if abs(f) > 0.002 else 0.0
    u = loop_geometry(P_hand)[2]
    frames = [(Rh, s, [p - Rh @ o for p in way], Rh @ u) for Rh, s in frames]   # back: the pinch-to-target direction
    frames = [fr for fr in frames if reachable(arm, fr[2][0], fr[0], lifts[0][0][-1])]   # at the hook
    plans = []
    for rise, R1, top in lifts:
        for Rh, s, tcp, back in frames:
            for aside in (False, True):
                try:
                    slide = arm.line(top, R1, top + [0, ASIDE - top[1], 0], R1, rise[-1]) if aside else rise[-1:]
                    q_h = arm.reach(tcp[0], Rh, slide[-1], tries=24)
                    pm, Rm = arm.pose(0.5 * (slide[-1] + q_h))
                    q_m = arm.reach(pm + [0, 0, LIFT], Rm, 0.5 * (slide[-1] + q_h), tries=24)
                    qq = q_h
                    for p_from, p_to in zip(tcp, tcp[1:]):
                        qq = arm.line(p_from, Rh, p_to, Rh, qq)[-1]
                    arm.line(tcp[-1], Rh, tcp[-1] - BACK * back, Rh, qq)
                except AssertionError:
                    continue
                path = np.r_[rise, slide, lerp(slide[-1], q_m), lerp(q_m, q_h)]
                body_z = (Rh @ body_hand)[2]                       # at the hook: the body under the pinch (< 0)
                up = max(f_side * (arm.pose(qq)[1] @ k)[2] for qq in path[::3])   # the body above the loop's plane
                plans.append((len(arm.near(path)), len(rise) == 1, round(up, 1), body_z, s, aside, Rh, rise, slide, q_m, q_h, back))
        if plans:                                                 # the highest rise that has a carry
            break
    assert plans, "no hang plan in reach"
    near, _, up, body_z, s, aside, Rh, rise, slide, q_m, q_h, back = min(plans, key=lambda p: p[:4])
    return dict(ins=ins, o=o, k=k, f=f, way=way, near=near, up=up, body_z=body_z, sign=s, aside=aside, Rh=Rh,
                rise=rise, slide=slide, q_m=q_m, q_h=q_h, back=back)


def carry(m, d, arm, q, plan, grip, lost):
    """plan's lift, slide aside and carry to the insertion's start (replan_here's plans: the turn there), from
    joint config q. lost collects the first phase after which the wire is off the TCP (diagnostic, truth)."""
    check = lambda phase: lost or (wire_dist(m, d, arm.tcp()[0]) > 0.008 and lost.append(phase))
    if len(plan["rise"]) > 1:
        q = arm.move(plan["rise"], 1.5, grip)
        arm.hold(q, 0.5, grip)
    check("rise")
    if plan["aside"]:
        q = arm.move(plan["slide"], 1.5, grip)
        check("aside")
    if "turn" in plan:
        q = arm.move(plan["turn"], 1.5, grip)
    else:
        q = arm.move(np.array([q, plan["q_m"], plan["q_h"]]), 6.0, grip)
    check("carry")
    return q


def run_hang(m, d, arm, hook, q, plan, grip, hung_test=None, log=lambda s: None):
    """Run plan_hang's plan from joint config q (the held state it was planned from): lift, carry, thread the hook
    through the loop, let go, back out, home."""
    y = -0.016 - 0.043 * (hook - 1)
    hung_test = hung_test or (lambda m, d: hung(m, d, y, False))
    o, k, Rh, way = plan["o"], plan["k"], plan["Rh"], plan["way"]
    log(f"hang plan: axis sign {plan['sign']:+d}, {'slide aside, ' if plan['aside'] else ''}body "
        f"{plan['body_z'] * 1e3:.0f} mm below the pinch, near {plan['near']}")
    lost = []
    check = lambda phase: lost or (wire_dist(m, d, arm.tcp()[0]) > 0.008 and lost.append(phase))
    tcp_of = lambda pc: pc - Rh @ o
    q = carry(m, d, arm, q, plan, grip, lost)
    p, R = arm.tcp()                                              # the loop in the hand now (diagnostic, truth)
    o_now, k_now, _ = loop_geometry(loop_in_hand(loop_points(m, d)[0], p, R))
    drift = (float(np.linalg.norm(o_now - o) * 1e3), float(np.degrees(np.arccos(min(1.0, abs(k_now @ k))))))
    bz = lambda: round(float(d.xipos[m.body("car_key").id][2] - ring_frame(m, d)[0][2]) * 1e3, 1)   # body above the loop
    body_dz = [bz()]
    for i, (p_from, p_to) in enumerate(zip(way, way[1:])):
        q = arm.move(arm.line(tcp_of(p_from), Rh, tcp_of(p_to), Rh, q), 1.5, grip)
        check(f"way{i + 1}")
        body_dz.append(bz())
    arm.hold(q, 0.5, grip)
    carried = threaded(m, d, hook)
    arm.hold(q, 0.5, grip, OPEN)                                  # let go
    arm.hold(q, 0.5, OPEN)
    p, _ = arm.tcp()
    q = arm.move(arm.line(p, Rh, p - BACK * plan["back"], Rh, q), 1.2, OPEN)   # straight back out of the loop
    arm.hold(q, 1.0, OPEN)
    placed = hung_test(m, d)
    q = arm.move(np.array([q, m.key("home").qpos[:6]]), 3.0, OPEN)
    arm.hold(q, 2.0, OPEN)
    after, thr = hung_test(m, d), threaded(m, d, hook)
    arm.hold(q, 3.0, OPEN)                                        # 5 s at home: hung, and threaded() (any loop pose)
    return {"carried": bool(carried), "placed": bool(placed), "after": bool(after), "after_thr": bool(thr),
            "home5": bool(hung_test(m, d)), "home5_thr": bool(threaded(m, d, hook)), "sign": plan["sign"],
            "aside": plan["aside"], "rise": len(plan["rise"]) > 1, "body_side_mm": round(float(plan["f"]) * 1e3, 1),
            "body_up": plan["up"], "lost": lost[0] if lost else None, "drift_mm_deg": [round(drift[0], 1), round(drift[1], 1)],
            "body_dz_mm": body_dz, "near": plan["near"], "body_below_mm": round(float(-plan["body_z"]) * 1e3, 1),
            "target_mm": (o * 1e3).round(1).tolist(), "loop_c": ring_frame(m, d)[0].round(4).tolist()}


def hang_held(m, d, arm, hook, q, P_hand, body_hand, desk_z, grip, hooks=None, hung_test=None, log=lambda s: None, ins=None):
    """From joint config q with the object held: lift, carry, thread the hook through the loop, let go, back out.
    P_hand: the loop's curve in the TCP frame; body_hand: the body's centre in the TCP frame. hooks: the hook's
    (tip end, base end) from the robot's map (default: the simulator's). Raises AssertionError or ValueError when
    no carry is in reach. ins: insertion parameters (INSERT's keys) instead of hang_key's."""
    plan = plan_hang(m, d, arm, hook, P_hand, body_hand, lift_paths(arm, q, desk_z), ins, hooks=hooks)
    return run_hang(m, d, arm, hook, q, plan, grip, hung_test, log)


def replan_here(m, d, arm, hook, q, P_hand, body_hand, ins=None, sign=None, hooks=None):
    """plan_hang's plan for the loop as re-measured at the hook (inhand_fit.py), from joint config q where a carry
    ended (at its insertion's start): the hand turns along a straight TCP line to this insertion's start, then
    threads as run_hang. The turn may bring the arm near nothing it is not already near. Raises AssertionError
    when this insertion is out of reach."""
    ins = {**INSERT, **(ins or {})}
    A, W_IN, n_hang = insertion(**ins)
    delta = ins["delta"]
    E, B = hook_ends(m, d, hook, hooks)
    o, k, f, frames = hang_frames(P_hand, body_hand, A, n_hang, ins["shift"], ins["psi"])
    frames = [(Rh, s) for Rh, s in frames if sign is None or s == sign]
    way = [E - delta * A - 0.03 * W_IN - 0.04 * A, E - delta * A - 0.03 * W_IN, E - delta * A, B - delta * A + [0.002, 0, 0]]
    u = loop_geometry(P_hand)[2]
    p0, R0 = arm.pose(q)
    here = arm.near([q])
    for Rh, s in frames:
        tcp = [p - Rh @ o for p in way]
        try:
            turn = arm.line(p0, R0, tcp[0], Rh, q)
            assert arm.near(turn) <= here, "the turn comes near something"
            qq = turn[-1]
            for p_from, p_to in zip(tcp, tcp[1:]):
                qq = arm.line(p_from, Rh, p_to, Rh, qq)[-1]
            arm.line(tcp[-1], Rh, tcp[-1] - BACK * (Rh @ u), Rh, qq)
        except AssertionError:
            continue
        return dict(ins=ins, o=o, k=k, f=f, way=way, near=len(here), up=0.0, body_z=(Rh @ body_hand)[2], sign=s,
                    aside=False, Rh=Rh, rise=np.array([q]), slide=np.array([q]), turn=turn, q_h=turn[-1], back=Rh @ u)
    raise AssertionError("no re-planned insertion in reach")


def choose_insertion(m, d, arm, hook, P_hand, body_hand, lifts, scorer=None, n=48, seed=0, max_plans=24, hooks=None, q_here=None):
    """The insertion to run and its plan. Candidates: INSERT with each sign hang_frames allows, and n draws over
    RANGES with one of those signs. With the scorer (loop_insert_score.py): in its order of P(hang), planned in
    turn until one has a plan (at most max_plans). Without: INSERT as hang_held plans it (either sign), then the
    draws as drawn (the fixed fallback). q_here: plan with replan_here from there (at the hook) instead of
    plan_hang (lifts unused). Returns (plan, info)."""
    signs = [s for _, s in hang_frames(P_hand, body_hand)[3]]
    rng = np.random.default_rng(seed)
    draws = [(draw(rng), int(rng.choice(signs))) for _ in range(n)]
    if scorer is None:
        cands, p = [(dict(INSERT), None)] + draws, np.full(n + 1, np.nan)
    else:
        cands = [(dict(INSERT), s) for s in signs] + draws
        H = hook_line(m, d, hook, hooks)
        p = scorer.predict_proba(np.array([insert_features(P_hand, body_hand, ins, s, hook, H) for ins, s in cands]))[:, 1]
    order = np.argsort(-p, kind="stable") if scorer is not None else np.arange(len(cands))
    for rank, i in enumerate(order[:max_plans]):
        ins, s = cands[i]
        try:
            if q_here is not None:
                plan = replan_here(m, d, arm, hook, q_here, P_hand, body_hand, ins, sign=s, hooks=hooks)
            else:
                plan = plan_hang(m, d, arm, hook, P_hand, body_hand, lifts, ins, sign=s, hooks=hooks)
        except AssertionError:
            continue
        return plan, {"rank": rank, "p": round(float(p[i]), 3), "p_top": round(float(p[order[0]]), 3),
                      "default": bool(i < len(cands) - n), "ins": {k: round(v, 4) for k, v in ins.items()}, "sign": plan["sign"]}
    raise AssertionError(f"no insertion in reach among {min(max_plans, len(cands))}")


def hook_line(m, d, hook, hooks=None):
    """The hook's centreline as threaded() takes it: tip end, bend, back plate (world, 3 x 3)."""
    E, B = hook_ends(m, d, hook, hooks)
    g = m.geom(f"hook_shelf/hook{hook}_base").id
    return np.array([E, B, B + [2 * m.geom_size[g][0], 0, 0]])


def ray_to_curve(P2, o2, v):
    """In the loop's plane (2-D points): how far from o2 along unit v the closed curve P2 is first crossed."""
    best = np.inf
    for p0, p1 in zip(P2, np.r_[P2[1:], P2[:1]]):
        e = p1 - p0
        M = np.c_[v, -e]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        s, w = np.linalg.solve(M, p0 - o2)
        if s > 0 and 0 <= w <= 1:
            best = min(best, s)
    return best if np.isfinite(best) else 0.0


def crossing_clearance(P2, B2, c, k, H):
    """Where the polyline H (TCP frame) crosses the loop's plane (through c, normal k, in-plane basis B2): its
    distance to the curve P2 (2-D in that basis), + inside the loop, - outside; -0.05 if it does not cross."""
    s = (H - c) @ k
    s[np.abs(s) < 1e-7] = 0                                       # a point on the plane (the tip end at way point 3)
    for h0, h1, s0, s1 in zip(H, H[1:], s, s[1:]):
        if s0 * s1 <= 0 and s0 != s1:
            x = (h0 + (h1 - h0) * s0 / (s0 - s1) - c) @ B2
            a, b = P2, np.roll(P2, -1, 0)
            cross = (a[:, 1] > x[1]) != (b[:, 1] > x[1])
            xs = a[cross, 0] + (x[1] - a[cross, 1]) * (b[cross, 0] - a[cross, 0]) / (b[cross, 1] - a[cross, 1])
            return (1 if (xs > x[0]).sum() % 2 else -1) * _seg_dist(P2, x)
    return -0.05


INSERT_FEATURES = ("beta", "gamma", "roll", "delta", "shift", "psi", "body_side", "perimeter", "pinch_target",
                   "radius_max", "radius_min", "far_wire", "near_wire", "side_wire_pos", "side_wire_neg",
                   "normal_closing", "normal_approach", "target_x", "target_y", "target_z", "body_curve",
                   "body_dist", "body_hook_x", "body_hook_y", "body_hook_z", "approach_x", "approach_y", "approach_z",
                   "closing_x", "closing_y", "closing_z", "tcp_hook_x", "tcp_hook_y", "tcp_hook_z", "hook_y",
                   "clear_tip", "clear_bend")


def insert_features(P_hand, body_hand, ins, sign, hook, H):
    """The insertion scorer's inputs for one (insertion, sign) from the loop in the hand: the insertion's numbers,
    the loop's size and room around the target (in its plane), how the loop sits in the hand, where the body,
    the hand and the TCP are at the hook (world directions from Rh), and how far inside the loop the hook's
    centreline (H, hook_line) crosses it with the tip end in the loop and past the bend. Nothing that flips with
    the curve normal's arbitrary sign (sign alone, k), and no object name, mass, joint or ring radius. None if
    the sign is not one hang_frames allows."""
    ins = {**INSERT, **ins}
    A, _, n_hang = insertion(**ins)
    o, k, f, frames = hang_frames(P_hand, body_hand, A, n_hang, ins["shift"], ins["psi"])
    Rh = next((R for R, s in frames if s == sign), None)
    if Rh is None:
        return None
    t, _, u = loop_geometry(P_hand)
    w = np.cross(sign * k, u)                                     # sign * k: the same side whichever way k points
    P2 = np.c_[(P_hand - o) @ u, (P_hand - o) @ w]                # the loop in its plane, the target at 0
    r = np.linalg.norm(P2, axis=1)
    Q = np.r_[P_hand, P_hand[:1]]
    rays = [ray_to_curve(P2, np.zeros(2), v) for v in ([1, 0], [-1, 0], [0, 1], [0, -1])]
    bh = Rh @ (body_hand - o)
    delta = ins["delta"]
    clear = []
    for p_hook in (H[0] - delta * A, H[1] - delta * A + [0.002, 0, 0]):   # plan_hang's way points 3 and 4
        tcp = p_hook - Rh @ o
        clear.append(crossing_clearance(P2, np.c_[u, w], o, k, (H - tcp) @ Rh))
    return np.r_[[ins[x] for x in ("beta", "gamma", "roll", "delta", "shift", "psi")], sign * f * 1e3,
                 np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() * 1e3, np.linalg.norm(o) * 1e3, r.max() * 1e3,
                 r.min() * 1e3, [x * 1e3 for x in rays], abs(k[1]), abs(k[2]), o * 1e3,
                 _seg_dist(P_hand, body_hand) * 1e3, np.linalg.norm(body_hand) * 1e3, bh * 1e3, Rh[:, 2], Rh[:, 1],
                 -Rh @ o * 1e3, -0.016 - 0.043 * (hook - 1), [x * 1e3 for x in clear]]
