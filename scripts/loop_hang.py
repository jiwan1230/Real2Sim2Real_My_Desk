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
past the centroid) are hang_held's ins, for sweeping them per object (privileged sim: loop_hang_eval.py).

    r = hang_held(m, d, arm, hook, q, P_hand, body_hand, desk_z)   # after a pick, the object held
"""
import numpy as np

from hang_test import hung, loop_points, ring_frame, wire_dist
from piper_hang_demo import ASIDE, BETA, CLEAR, DELTA, GAMMA, KEY_CLEAR, LIFT, OPEN, RISE_TILT, spin, threaded

INSERT = dict(beta=BETA, gamma=GAMMA, roll=0.0, delta=DELTA, shift=0.0)   # hang_key's insertion, the default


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


def hang_frames(P_hand, body_hand, a=A, n_hang=N_HANG, shift=0.0):
    """(Rh, sign) for the signs of the loop's axis at the hook (Rh maps the TCP frame to the world), and the loop's
    target and axis in the TCP frame. A body off the loop's plane must end below it (hang_key: on a hinge turning
    in the loop's plane, a body above twists the loop out of the pads), which leaves one sign; a body in the
    plane, both."""
    t, k, u = loop_geometry(P_hand)
    t = t + shift * u                                             # aimed past the centroid, away from the pinch
    f = (body_hand - t) @ k                                       # the body's side of the loop's plane
    Fh = np.c_[u, np.cross(k, u), k]
    out = []
    for s in ((-np.sign(f),) if abs(f) > 0.002 else (1, -1)):
        n = s * n_hang
        out.append((np.c_[a, np.cross(n, a), n] @ Fh.T, int(s)))
    return t, k, f, out


def hang_held(m, d, arm, hook, q, P_hand, body_hand, desk_z, grip, hooks=None, hung_test=None, log=lambda s: None, ins=None):
    """From joint config q with the object held: lift, carry, thread the hook through the loop, let go, back out.
    P_hand: the loop's curve in the TCP frame; body_hand: the body's centre in the TCP frame. hooks: the hook's
    (tip end, base end) from the robot's map (default: the simulator's). Raises AssertionError or ValueError when
    no carry is in reach. ins: insertion parameters (INSERT's keys) instead of hang_key's."""
    ins = {**INSERT, **(ins or {})}
    A, W_IN, n_hang = insertion(**ins)
    DELTA = ins["delta"]
    y = -0.016 - 0.043 * (hook - 1)
    hung_test = hung_test or (lambda m, d: hung(m, d, y, False))
    E_true = d.geom_xpos[m.geom(f"hook_shelf/hook{hook}_end").id].copy()
    g = m.geom(f"hook_shelf/hook{hook}_base").id
    E, B = hooks if hooks is not None else (E_true, d.geom_xpos[g] - [m.geom_size[g][0], 0, 0])
    o, k, f, frames = hang_frames(P_hand, body_hand, A, n_hang, ins["shift"])
    start = lambda Rh: E - DELTA * A - 0.03 * W_IN - 0.04 * A - Rh @ o   # the TCP at the first loop way point
    lerp = lambda q0, q1: [(1 - s) * q0 + s * q1 for s in np.linspace(0, 1, 21)]

    p0, R0 = arm.tcp()                                            # up until the body is well off the desk: straight,
    lifted = np.r_[p0[:2], max(p0[2], desk_z + KEY_CLEAR)]        # tilted outward on the way (as hang_key's RISE_TILT),
    out = np.r_[p0[:2] - arm.d.xpos[arm.m.body("piper/base_link").id][:2], 0]   # or not at all (the carry's own
    side = np.cross([0, 0, 1.0], out / np.linalg.norm(out))      # midpoint lift is all there is)
    rises = []
    for tilt in RISE_TILT:
        R1 = spin(side, -np.radians(tilt)) @ R0
        try:
            rises.append((arm.line(p0, R0, lifted, R1, q), R1, lifted))
            break
        except AssertionError:
            pass
    rises.append((np.array([q]), R0, p0))
    # on the way too, the carry that lifts the body least above the loop's plane (hang_key's fob_up)
    f_side = float(np.sign(f)) if abs(f) > 0.002 else 0.0
    plans = []
    for rise, R1, top in rises:
        for Rh, s in frames:
            for aside in (False, True):
                try:
                    slide = arm.line(top, R1, top + [0, ASIDE - top[1], 0], R1, rise[-1]) if aside else rise[-1:]
                    q_h = arm.reach(start(Rh), Rh, slide[-1])
                    pm, Rm = arm.pose(0.5 * (slide[-1] + q_h))
                    q_m = arm.reach(pm + [0, 0, LIFT], Rm, 0.5 * (slide[-1] + q_h))
                except AssertionError:
                    continue
                path = np.r_[rise, slide, lerp(slide[-1], q_m), lerp(q_m, q_h)]
                body_z = (Rh @ body_hand)[2]                       # at the hook: the body under the pinch (< 0)
                up = max(f_side * (arm.pose(qq)[1] @ k)[2] for qq in path[::3])   # the body above the loop's plane
                plans.append((len(arm.near(path)), len(rise) == 1, round(up, 1), body_z, s, aside, Rh, rise, slide, q_m, q_h))
        if plans:                                                 # the highest rise that has a carry
            break
    near, _, up, body_z, s, aside, Rh, rise, slide, q_m, q_h = min(plans, key=lambda p: p[:4])
    log(f"hang plan: axis sign {s:+d}, {'slide aside, ' if aside else ''}body {body_z * 1e3:.0f} mm below the pinch, near {near}")
    lost = []
    check = lambda phase: lost or (wire_dist(m, d, arm.tcp()[0]) > 0.008 and lost.append(phase))
    if len(rise) > 1:
        q = arm.move(rise, 1.5, grip)
        arm.hold(q, 0.5, grip)
    check("rise")
    if aside:
        q = arm.move(slide, 1.5, grip)
        check("aside")
    tcp_of = lambda pc: pc - Rh @ o
    way = [E - DELTA * A - 0.03 * W_IN - 0.04 * A,               # below and behind, clear of the shelf
           E - DELTA * A - 0.03 * W_IN,                           # 3 cm out along the way in
           E - DELTA * A,                                         # the tip's end in the loop, near its far wire
           B - DELTA * A + [0.002, 0, 0]]                         # down the tip, just past the bend
    q = arm.move(np.array([q, q_m, q_h]), 6.0, grip)
    check("carry")
    p, R = arm.tcp()                                              # the loop in the hand now (diagnostic, truth)
    Pn = loop_in_hand(loop_points(m, d)[0], p, R)
    o_now, k_now, _ = loop_geometry(Pn)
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
    q = arm.move(arm.line(p, Rh, p - 0.035 * A, Rh, q), 1.2, OPEN)  # straight back out of the loop
    arm.hold(q, 1.0, OPEN)
    placed = hung_test(m, d)
    q = arm.move(np.array([q, m.key("home").qpos[:6]]), 3.0, OPEN)
    arm.hold(q, 2.0, OPEN)
    return {"carried": bool(carried), "placed": bool(placed), "after": bool(hung_test(m, d)), "sign": s, "aside": aside, "rise": len(rise) > 1,
            "body_side_mm": round(float(f) * 1e3, 1), "body_up": up, "lost": lost[0] if lost else None, "drift_mm_deg": [round(drift[0], 1), round(drift[1], 1)], "body_dz_mm": body_dz,
            "near": near, "body_below_mm": round(float(-body_z) * 1e3, 1), "target_mm": (o * 1e3).round(1).tolist(),
            "loop_c": ring_frame(m, d)[0].round(4).tolist()}
