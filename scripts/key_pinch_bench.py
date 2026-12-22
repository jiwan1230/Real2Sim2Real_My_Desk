"""Keys dropped on the desk as they really land, picked by the ring so that it ends up hanging in the fingers
(2026-12-22). The user: a ring lying exactly flat is close to impossible, the key's body props it up or turns it,
so take what the flat bench (flat_pinch_bench.py) taught and find a pick that works over those variations.

A key: a box body (size and mass drawn from ranges spanning the sim's loop objects: the light tag, the car key's
fob, the heavy box), a split ring of 1-2 coils on a ball joint 1.5 mm off the body's end at mid-height (the slot
friction drawn as key_skill draws it). Dropped as key_skill.random_scene(ring="drop") drops the car key: held 3-8 cm
up and tilted, the ring tipped about the slot and left to hang 0.5 s, let go, settled 1.5 s.

A pinch candidate, in the ring's frame (centre c, axis n, radius R, attachment a toward the body), as the flat
bench parametrised it: the pinch point theta from the attachment; the closing axis radial in the ring's plane
("ring": the approach -n) or its level part ("level": the approach straight down); the hand turned alpha about the
closing axis so one finger corner goes in first, the tip centre s_c along the wire from that corner; the tip centre
dr outside the flat bench's radial rule; the low corner depth past the ring's far face; the squeeze F per finger
(2 N; 5 N = 0.5 N m effort, the least the official piper_ros node sends; 15 N = real_pick's EFFORT 1500).
Success: lifted 10 cm and held 1 s with the ring between the fingers and the body off the desk; "hangs": also the
ring standing (axis < 40 deg from level) with its plane along the pads (|n . close| > 0.75), as threading wants it.

As grasp_data.py / grasp_score.py did for the standing ring: random candidates per drop (--data), a scorer on what
perception gives (--score, scenes held out), then new drops picked by the scorer's top candidate against the fixed
rules (--eval), also with the perceived ring off by 1 mm, 5 deg and 0.5 mm radius (1 sigma, "_noisy"). "robust":
the scorer trained on candidates each planned on its own noisy draw of the ring (--noisy). "_relax": after the lift
the squeeze eased to RELAX for 0.6 s, so that a light body still turns the ring, then back.

    python key_pinch_bench.py --data 200 --per 30        # -> ../data/flat_pinch/key_cands.json
    python key_pinch_bench.py --score                     # -> key_scorer.pkl, cross-validated first-pick rates
    python key_pinch_bench.py --data 240 --per 30 --noisy && python key_pinch_bench.py --score --noisy   # robust
    python key_pinch_bench.py --eval 150                  # -> key_eval.json
    python key_pinch_bench.py --one 7 --method scorer_5N --video out.mp4
"""
import argparse
import itertools
import json
import multiprocessing as mp
import pickle
import time

import mujoco
import numpy as np

import flat_pinch_bench as fp

OUT = fp.OUT
BODY_HALF = ((0.012, 0.030), (0.008, 0.016), (0.003, 0.009))   # box half sizes (m): x (the ring's end), y, z
BODY_MASS = (0.010, 0.120)                                      # kg: light tag 12 g, car key fob 45 g, heavy box 120 g
RING_R = (0.008, 0.0145)                                        # centreline radius (m): the sim's 8-15 mm loops, real 10-11.5
WIRE = (0.0006, 0.0009)                                         # wire radius (m)
SLOT_FRICTION = (1e-5, 1e-3)                                    # ring-in-slot frictionloss (N m), log-uniform (key_skill)
DROP_H, DROP_TILT, DROP_FLIP = (0.03, 0.08), np.radians(20), np.radians(60)
N_SEG = 20
COUPLING = "ball"   # how the ring hangs from its body (--coupling): "ball" any way (as the sim's car key); or threaded, free,
                    # through a hole in bars at the body's end: "perp" the hole across the body's thickness (the Chevrolet flip
                    # key: the ring stands up from a body lying flat as far as the hole lets it), "par" the hole along the
                    # body's width (a leather case's strap loop: the ring in the body's plane); "mix" one of the three per key
HOLE_GAP = (0.0005, 0.002)   # the hole's half width past the coils' half thickness (m)
HOLE_BAR = (0.0015, 0.003)   # width of the bars round it (m)
HOLE_LEN = (0.0008, 0.004)   # its half length (m), the bars' half thickness: up to the body's (perp), 2 mm (par)
SPACE = dict(theta=(90, 120, 150, 180, 210, 240, 270), mode=("level", "ring", "across"), alpha=(-45, -30, -15, 0, 15, 30, 45),
             s_c=(-0.008, -0.006, -0.004, -0.002, 0.0), dr=(-0.001, 0.0, 0.0015, 0.003), depth=(-0.0005, 0.0003, 0.001),
             F=(2.0, 5.0, 15.0))
RULE = dict(mode=("level", "ring"), alpha=(30, -30), s_c=-0.006, dr=0.0015, depth=0.0003)   # the flat bench's best
FEATURES_V1 = ("elev", "ring_r", "wire", "coils", "c_z", "att_z", "body_hz", "theta", "is_ring", "alpha", "s_c", "dr", "depth",
               "F", "tilt", "close_z", "p_z", "low_z")      # the ball keys' scorers (no "across")
FEATURES = FEATURES_V1 + ("is_across",)
COUPLED = False       # the fingers on one motor, as the real gripper (flat_pinch_bench.add_hand)
FLOOR_Z = 0.0003      # the finger ends kept this far above the desk (real_pick keeps 4 mm for the arm's error)
SCORER = OUT / "key_scorer.pkl"
SCORER_NOISY = OUT / "key_scorer_noisy.pkl"           # trained on candidates planned on a noisy perceived ring
SCORER_MIX = OUT / "key_scorer_mix.pkl"               # on ball, perp and par keys, with "across"


def draw_key(rng):
    return dict(half=[float(rng.uniform(*r)) for r in BODY_HALF], mass=float(rng.uniform(*BODY_MASS)),
                ring_r=float(rng.uniform(*RING_R)), wire=float(rng.uniform(*WIRE)), coils=int(rng.integers(1, 3)),
                slot_f=float(np.exp(rng.uniform(*np.log(SLOT_FRICTION)))))


def build(key, F=2.0):
    """Desk, the key (free body "key_body", its ring "ring" on a ball joint), the bench's hand."""
    s = mujoco.MjSpec()
    s.option.timestep, s.option.integrator = fp.DT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone, s.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    s.default.geom.solref = [fp.SOLREF, 1]
    w = s.worldbody
    w.add_geom(name="desk", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.25, 0.25, 0.01], pos=[0, 0, -0.01], friction=[0.3, 0.002, 0.0001],
               rgba=[0.85, 0.85, 0.83, 1])
    w.add_light(pos=[0, -0.3, 0.6], dir=[0, 0.5, -1])
    hx, hy, hz = key["half"]
    R, wr, nc = key["ring_r"], key["wire"], key["coils"]
    kb = w.add_body(name="key_body", pos=[0, 0, hz])
    kb.add_freejoint()
    kb.add_geom(name="key_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], mass=key["mass"], condim=4,
                friction=[0.4, 0.002, 0.0001], rgba=[0.08, 0.09, 0.1, 1])
    # the ring: its origin on the wire (ball: the attachment, 1.5 mm off the box end), centre at -R x, coils along z
    cp = key.get("coupling", "ball")
    if cp == "ball":
        rb = kb.add_body(name="ring", pos=[-hx - 0.0015 - wr, 0, 0])
        rb.add_joint(name="slot", type=mujoco.mjtJoint.mjJNT_BALL, damping=2e-6, armature=2e-6, frictionloss=key["slot_f"])
    else:                                                        # bars round a hole at the body's end (axis z: perp, y: par)
        hw, bw, hl = key["hole"]
        for name, pos, size in (("bar_far", [-hx - 2 * hw - bw / 2, 0, 0], [bw / 2, hw + bw, hl]),
                                ("bar_l", [-hx - hw - bw / 2, hw + bw / 2, 0], [hw + bw / 2, bw / 2, hl]),
                                ("bar_r", [-hx - hw - bw / 2, -hw - bw / 2, 0], [hw + bw / 2, bw / 2, hl])):
            if cp == "par":
                pos, size = [pos[0], pos[2], pos[1]], [size[0], size[2], size[1]]
            kb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, mass=0.0005, condim=3,
                        friction=[0.4, 0.002, 0.0001], rgba=[0.08, 0.09, 0.1, 1])
        rb = w.add_body(name="ring")                             # free; drop() threads it through the hole
        rb.add_freejoint()
    ph = np.linspace(0, 2 * np.pi, N_SEG + 1)
    m_ring = 0.0025 * (R / 0.0108) * (wr / 0.0006) ** 2 * nc / 2
    for c in range(nc):
        z = (2 * c - (nc - 1)) * wr
        P = np.c_[-R + R * np.cos(ph), R * np.sin(ph), np.full(N_SEG + 1, z)]
        for i in range(N_SEG):
            g = rb.add_geom(name=f"ring_{c}_{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[wr, 0, 0], fromto=np.r_[P[i], P[i + 1]],
                            mass=m_ring / (nc * N_SEG), condim=4, friction=[0.3, 0.0005, 0.0001], rgba=[0.72, 0.73, 0.75, 1])
            mid = (ph[i] + ph[i + 1]) / 2
            if cp == "ball" and min(mid, 2 * np.pi - mid) > np.radians(40):   # the wire away from the slot may meet its body
                s.add_pair(geomname1=g.name, geomname2="key_body", condim=3, friction=[0.4, 0.4, 0.005, 0.0001, 0.0001])
    fp.add_hand(s, F, coupled=COUPLED)
    for name, pos in (("side", [0.10, -0.13, 0.07]), ("front", [-0.15, -0.06, 0.06])):
        w.add_camera(name=name, pos=pos, mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody="key_body", fovy=40)
    m = s.compile()
    return m, mujoco.MjData(m)


def hole_centre(key):
    return np.array([-key["half"][0] - key["hole"][0], 0, 0])


def ring_pose(m, d, key):
    """Ring centre, axis (pointing up), attachment point (world; threaded: the wire's point nearest the hole)."""
    rb = m.body("ring").id
    Rr = d.xmat[rb].reshape(3, 3)
    c = d.xpos[rb] + Rr @ [-key["ring_r"], 0, 0]
    n = Rr[:, 2]
    n = n * (1 if n[2] >= 0 else -1)
    att = d.xpos[rb].copy()
    if key.get("coupling", "ball") != "ball":
        kb = m.body("key_body").id
        h = d.xpos[kb] + d.xmat[kb].reshape(3, 3) @ hole_centre(key) - c
        h -= (h @ n) * n
        att = c + key["ring_r"] * h / np.linalg.norm(h)
    return c, n, att


def elev(n):
    return float(np.degrees(np.arcsin(min(1.0, abs(n[2])))))


def drop(m, d, rng, key=None):
    """Drop the key; False if it is still moving, left the desk or (threaded) the ring came out of its hole."""
    kb = m.body("key_body").id
    a, fd = m.jnt_qposadr[m.body_jntadr[kb]], m.jnt_dofadr[m.body_jntadr[kb]]
    ra = m.jnt_qposadr[m.body_jntadr[m.body("ring").id]]
    hq = m.jnt_qposadr[m.body_jntadr[m.body("hand").id]]
    d.qpos[hq:hq + 3] = [0, 0, 0.3]
    d.qpos[a + 2] += rng.uniform(*DROP_H)
    q, q1, q2 = np.zeros(4), np.zeros(4), np.zeros(4)
    ax = rng.normal(0, 1, 2)
    mujoco.mju_axisAngle2Quat(q, np.r_[ax / np.linalg.norm(ax), 0], rng.uniform(0, DROP_TILT))
    yaw = np.zeros(4)
    mujoco.mju_axisAngle2Quat(yaw, [0, 0, 1], rng.uniform(-np.pi, np.pi))
    mujoco.mju_mulQuat(d.qpos[a + 3:a + 7], yaw, q)
    cp = (key or {}).get("coupling", "ball")
    for k in range(30):                                          # tip the ring about the slot, clear of its body
        if cp != "ball":                                         # threaded: turned about the hole's axis, leaning in it
            Rk = np.zeros(9)
            mujoco.mju_quat2Mat(Rk, d.qpos[a + 3:a + 7])
            Rk = Rk.reshape(3, 3)
            ax = np.eye(3)[2 if cp == "perp" else 1]
            R0 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]) if cp == "perp" else np.eye(3)   # the wire along the hole
            lean = 0.0 if k == 29 else 0.3
            Rr = rot(ax, rng.uniform(-np.pi / 2, np.pi / 2)) @ R0 @ rot([1, 0, 0], rng.uniform(-lean, lean)) @ rot([0, 0, 1], rng.uniform(-lean, lean))
            d.qpos[ra:ra + 3] = d.qpos[a:a + 3] + Rk @ hole_centre(key)
            mujoco.mju_mat2Quat(d.qpos[ra + 3:ra + 7], (Rk @ Rr).flatten())
        else:
            mujoco.mju_axisAngle2Quat(q1, [1, 0, 0], rng.uniform(-DROP_FLIP, DROP_FLIP))
            mujoco.mju_axisAngle2Quat(q2, [0, 0, 1], rng.uniform(-np.pi / 2, np.pi / 2))
            mujoco.mju_mulQuat(d.qpos[ra:ra + 4], q1, q2)
        mujoco.mj_forward(m, d)
        if not any(c.dist < -0.0003 for c in d.contact[:d.ncon]):
            break
    held = d.qpos[a:a + 7].copy()
    for _ in range(int(0.5 / m.opt.timestep)):                   # the ring hangs from the held body
        mujoco.mj_step(m, d)
        d.qpos[a:a + 7], d.qvel[fd:fd + 6] = held, 0
    for _ in range(int(1.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    ok = bool(np.abs(d.cvel[kb]).max() < 0.02 and -0.002 < d.xpos[kb][2] < 0.03)
    return ok and (cp == "ball" or threaded(m, d, key))


def rot(axis, ang):
    q, M = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), ang)
    mujoco.mju_quat2Mat(M, q)
    return M.reshape(3, 3)


def threaded(m, d, key):
    """The ring's centreline still passes through its hole."""
    kb, rb = m.body("key_body").id, m.body("ring").id
    Rr = d.xmat[rb].reshape(3, 3)
    c, n = d.xpos[rb] + Rr @ [-key["ring_r"], 0, 0], Rr[:, 2]
    h = d.xpos[kb] + d.xmat[kb].reshape(3, 3) @ hole_centre(key) - c
    hw, bw, hl = key["hole"]
    return bool(np.hypot(h @ n, np.linalg.norm(h - (h @ n) * n) - key["ring_r"]) < np.hypot(hw, hl) + 0.0005)


def pose(ring, g):
    """Hand pose for candidate g on the perceived ring (c, n, R, wire, coils, attachment): (origin, rotation, quat,
    opening, features) or None when it cannot be (no level closing axis, an approach from below, a finger end into
    the desk)."""
    c, n, R, wr, nc, att = ring
    Z = np.array([0, 0, 1.0])
    v = att - c
    v -= (v @ n) * n
    v /= np.linalg.norm(v)
    th = np.radians(g["theta"])
    u = np.cos(th) * v + np.sin(th) * np.cross(n, v)            # radial, out through the pinch point
    across = g["mode"] == "across"
    if across:                                                   # the pads on the ring's faces (real_pick's standing-ring
        close = n - (n @ Z) * Z                                  # pinch): closing along the ring's level axis, from above
        if np.linalg.norm(close) < 0.5:                          # a ring lying near flat
            return None
        close, down = close / np.linalg.norm(close), -Z
    elif g["mode"] == "level":
        close = u - (u @ Z) * Z
        if np.linalg.norm(close) < 0.5:                          # a standing ring's top or bottom: no level axis
            return None
        close, down = close / np.linalg.norm(close), -Z
    else:
        close, down = u, -n
    t = np.cross(-down, close)
    al = np.radians(g["alpha"])
    ap = np.cos(al) * down + np.sin(al) * t
    if ap[2] > -0.35:                                            # from below or nearly level: not with an arm on a desk
        return None
    Rh = fp.frame(ap, close)
    if across:                                                   # the finger ends 2.5-5.5 mm below the wire at theta
        o = nc * wr + 0.004
        x_low = min((-0.010, 0.010), key=lambda x: (Rh @ [x, 0, fp.TIP])[2])
        org = c + R * u + g["dr"] * u - (0.0035 + 2 * g["depth"]) * Z - Rh @ [0, 0, fp.TIP]
        return finish(org, Rh, o, x_low, c, n, R, wr, nc, att, u, g, ap, close)
    half = 0.0112 + 0.0003
    r_p = np.sqrt(max(0.0, (R - wr) ** 2 - half ** 2))          # the flat bench's radial rule
    o = max(0.006, (R + wr + 0.001 - r_p) / 2)
    r_h = (r_p + R + wr + 0.001) / 2 + g["dr"]
    x_low = min((-0.010, 0.010), key=lambda x: (Rh @ [x, 0, fp.TIP]) @ n)
    t_low = Rh @ [np.sign(x_low), 0, 0]
    t_low -= (t_low @ n) * n
    t_low /= np.linalg.norm(t_low)
    tipc = c + r_h * u + (g["s_c"] * t_low if g["alpha"] else 0)
    org = tipc - Rh @ [0, 0, fp.TIP]
    low = org + Rh @ [x_low, 0, fp.TIP]
    org += ((-(nc * wr) + g["depth"]) - (low - c) @ n) * n      # the low corner depth past the ring's far face
    return finish(org, Rh, o, x_low, c, n, R, wr, nc, att, u, g, ap, close)


def finish(org, Rh, o, x_low, c, n, R, wr, nc, att, u, g, ap, close):
    P = np.array([org + Rh @ [x, y, fp.TIP] for x in (-0.011, 0.011) for y in (-o - 0.005, o + 0.005)])
    if P[:, 2].min() < -0.0007:                                  # a finger end would have to go into the desk
        return None
    org[2] += max(0.0, FLOOR_Z - P[:, 2].min())
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rh.flatten())
    p = c + R * u
    f = dict(elev=elev(n), ring_r=R, wire=wr, coils=nc, c_z=c[2], att_z=att[2], theta=g["theta"], is_ring=int(g["mode"] == "ring"),
             alpha=g["alpha"], s_c=g["s_c"], dr=g["dr"], depth=g["depth"], F=g["F"], tilt=float(np.degrees(np.arccos(-ap[2]))),
             close_z=float(abs(close[2])), p_z=float(p[2]), low_z=float((org + Rh @ [x_low, 0, fp.TIP])[2]),
             is_across=int(g["mode"] == "across"))
    return org, Rh, q, o, f


def clear(m, d, org, q, o):
    """The open fingers at the pinch pose clear the key's body and the desk."""
    hq = m.jnt_qposadr[m.body_jntadr[m.body("hand").id]]
    sl = [m.joint("slide+1").qposadr[0], m.joint("slide-1").qposadr[0]]
    fingers = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("finger")}
    blockers = {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("key_body").id} | {m.geom("desk").id}
    keep = d.qpos.copy()
    d.qpos[hq:hq + 3], d.qpos[hq + 3:hq + 7], d.qpos[sl] = org, q, o
    mujoco.mj_forward(m, d)
    hit = any(c.dist < -0.0005 and ({c.geom1, c.geom2} & fingers) and ({c.geom1, c.geom2} & blockers) for c in d.contact[:d.ncon])
    d.qpos[:] = keep
    mujoco.mj_forward(m, d)
    return not hit


def execute(m, d, key, org, Rh, q, o, F, video=None, relax=0.0):
    """Descend 5 cm along the approach, close with F per finger, lift 10 cm, hold 1 s. relax: after the lift, the
    squeeze eased to this for 0.6 s (the ring turns under its body's weight), then back to F."""
    m.actuator_forcerange[:] = [-F, F]
    rid, kb, hid = m.body("ring").id, m.body("key_body").id, m.body("hand").id
    mid = m.body_mocapid[m.body("target").id]
    hq = m.jnt_qposadr[m.body_jntadr[hid]]
    sl = [m.joint("slide+1").qposadr[0], m.joint("slide-1").qposadr[0]]
    act = [m.actuator("grip+1").id, m.actuator("grip-1").id]
    ap = Rh[:, 2]
    frames, rend = [], (mujoco.Renderer(m, 480, 640) if video else None)

    def run(secs, target=None, grip=None, every=0.02):
        p0 = d.mocap_pos[mid].copy()
        n_, k_snap = int(secs / m.opt.timestep), max(1, int(every / m.opt.timestep))
        for k in range(n_):
            if target is not None:
                s_ = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / n_)
                d.mocap_pos[mid] = p0 + s_ * (np.asarray(target) - p0)
            if grip is not None:
                d.ctrl[act] = grip
            mujoco.mj_step(m, d)
            if rend is not None and k % k_snap == 0:
                views = []
                for cam in ("side", "front", "hand_x"):
                    rend.update_scene(d, camera=cam)
                    views.append(rend.render().copy())
                frames.append(np.hstack(views))

    above = org - 0.05 * ap
    d.mocap_pos[mid], d.mocap_quat[mid] = above, q
    d.qpos[hq:hq + 3], d.qpos[hq + 3:hq + 7] = above, q
    d.qvel[m.jnt_dofadr[m.body_jntadr[hid]]:][:6] = 0
    d.qpos[sl], d.ctrl[act] = o, o
    mujoco.mj_forward(m, d)
    run(0.15, grip=o)
    run(1.0, org, grip=o)
    run(0.6, grip=-0.001)
    jaw = float(d.qpos[sl].sum())
    run(1.5, org + [0, 0, 0.10], grip=-0.001)
    if relax:
        m.actuator_forcerange[:] = [-relax, relax]
        run(0.6, grip=-0.001)
        m.actuator_forcerange[:] = [-F, F]
    run(1.0, grip=-0.001)
    n1 = d.xmat[rid].reshape(3, 3)[:, 2]
    close = d.xmat[hid].reshape(3, 3)[:, 1]
    touch = sum(1 for i in range(d.ncon) if {m.body(m.geom_bodyid[g]).name for g in (d.contact[i].geom1, d.contact[i].geom2)} & {"ring"}
                and any(m.body(m.geom_bodyid[g]).name.startswith("finger") for g in (d.contact[i].geom1, d.contact[i].geom2)))
    held = bool(touch > 0 and d.xpos[kb][2] > 0.03)
    stand = elev(n1) < 40 and abs(n1 @ close) > 0.75
    if video and frames:
        from loop_video import mp4
        mp4(frames, video)
    return dict(held=held, hangs=bool(held and stand), elev_end=round(elev(n1), 1), n_dot_close=round(float(abs(n1 @ close)), 3),
                jaw_mm=round(jaw * 1e3, 2), body_z_mm=round(float(d.xpos[kb][2]) * 1e3, 1))


def scene(i, seed0=1000):
    """Key i drawn, built and dropped; (key, model, data, state, ok)."""
    rng = np.random.default_rng(seed0 + i)
    key = draw_key(rng)
    if COUPLING != "ball":                                       # its own draws, so the keys stay the ball ones
        r2 = np.random.default_rng(seed0 + i + 333333)
        cp = key["coupling"] = ("ball", "perp", "par")[r2.integers(3)] if COUPLING == "mix" else COUPLING
        hl = r2.uniform(HOLE_LEN[0], min(HOLE_LEN[1], key["half"][2]) if cp == "perp" else 0.002)
        key["hole"] = [key["coils"] * key["wire"] + float(r2.uniform(*HOLE_GAP)), float(r2.uniform(*HOLE_BAR)), float(hl)]
    m, d = build(key)
    ok = drop(m, d, rng, key)
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    return key, m, d, state, ok


def perceived(m, d, key, noise=None):
    c, n, att = ring_pose(m, d, key)
    R = key["ring_r"]
    if noise is not None:
        c = c + noise.normal(0, 0.001, 3)
        ax = np.cross(n, noise.normal(0, 1, 3))
        q, n2 = np.zeros(4), np.zeros(3)
        mujoco.mju_axisAngle2Quat(q, ax / np.linalg.norm(ax), np.radians(noise.normal(0, 5)))
        mujoco.mju_rotVecQuat(n2, n, q)
        n, R = n2 * np.sign(n2[2] or 1), R + noise.normal(0, 0.0005)
    return c, n, R, key["wire"], key["coils"], att


def key_info(i, key, ok, m, d):
    c, n, att = ring_pose(m, d, key)
    return dict(i=i, mass=round(key["mass"], 4), half=np.round(key["half"], 4).tolist(), body_hz=round(key["half"][2], 4),
                ring_r=round(key["ring_r"], 4), wire=round(key["wire"], 5), coils=key["coils"], dropped=ok, rest_elev=round(elev(n), 1),
                c_z_mm=round(float(c[2]) * 1e3, 1), att_z_mm=round(float(att[2]) * 1e3, 1))


def data_scene(args):
    """--data: up to `per` random clear candidates on drop i, each run from the settled state; noisy: each one
    planned on its own noisy draw of the perceived ring (the features from that draw too)."""
    i, per, noisy = args
    key, m, d, state, ok = scene(i)
    info = key_info(i, key, ok, m, d)
    if not ok:
        return []
    rng = np.random.default_rng(7000 + i)
    ring = perceived(m, d, key)
    rows, tries = [], 0
    while len(rows) < per and tries < 40 * per:
        tries += 1
        if noisy:
            ring = perceived(m, d, key, rng)
        g = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        g = {k: (v.item() if hasattr(v, "item") else v) for k, v in g.items()}
        if g["mode"] == "across":
            g["s_c"] = 0.0
        p = pose(ring, g)
        if p is None or not clear(m, d, p[0], p[2], p[3]):
            continue
        org, Rh, q, o, f = p
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        try:
            r = execute(m, d, key, org, Rh, q, o, g["F"])
        except Exception as e:                                   # a bad contact config: record it, keep going
            r = dict(held=False, hangs=False, error=repr(e))
        rows.append(dict(info, **{k: round(float(v), 5) for k, v in f.items()}, mode=g["mode"], **r))
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
    return rows


def X(rows, names=FEATURES):
    return np.array([[float(r.get(k, 0)) for k in names] for r in rows])


def rule_cands(F=2.0, vertical=False):
    """The fixed orders: the flat bench's rule (level, then ring; alpha +-30) or straight down, opposite the
    attachment first."""
    if vertical:
        return [dict(theta=th, mode="level", alpha=0, s_c=0.0, dr=0.0, depth=0.0003, F=F) for th in (180, 150, 210, 120, 240, 90, 270)]
    return [dict(theta=th, mode=md, alpha=al, s_c=RULE["s_c"], dr=RULE["dr"], depth=RULE["depth"], F=F)
            for th in (180, 150, 210, 120, 240, 90, 270) for md in RULE["mode"] for al in RULE["alpha"]]


def grid(F=None, modes=SPACE["mode"]):
    keys = [k for k in SPACE if k != "F"]
    for vals in itertools.product(*(SPACE[k] for k in keys)):
        g = dict(zip(keys, vals))
        if (g["alpha"] == 0 or g["mode"] == "across") and g["s_c"] != 0.0 or g["mode"] not in modes:
            continue
        for f in ((F,) if F else SPACE["F"]):
            yield dict(g, F=f)


METHODS = ("vertical_15N", "vertical_5N", "rule_5N", "rule_2N", "scorer_5N", "scorer_2N", "scorer_5N_noisy", "robust_5N",
           "robust_5N_noisy", "robust_15N_noisy", "scorer_5N_relax", "robust_5N_relax_noisy")
METHODS_MIX = ("vertical_15N", "rule_5N", "across_15N", "across_5N", "scorer_5N", "mix_5N", "mix_15N", "mix_5N_relax",
               "scorer_5N_noisy", "mix_5N_noisy")      # --coupling: "across" = the standing-ring pinch on the highest wire
RELAX = 2.0                                                     # N per finger while the lifted ring turns ("_relax")


def choose(method, m, d, ring, clfs, body_hz):
    """The first clear candidate in the method's order: a fixed order, or a scorer's ranking of the grid
    ("scorer": trained on the exact ring, "robust": on noisy draws of it)."""
    F = 5.0 if "_5N" in method else 2.0 if "_2N" in method else 15.0
    if method.startswith("vertical"):
        order = rule_cands(F, vertical=True)
    elif method.startswith("rule"):
        order = rule_cands(F)
    elif method.startswith("across"):                            # straight down on the highest point of the wire
        order = [dict(theta=th, mode="across", alpha=0, s_c=0.0, dr=0.0, depth=0.0003, F=F) for th in SPACE["theta"]]
        order.sort(key=lambda g: -(pose(ring, g) or [0] * 4 + [dict(p_z=-1)])[4]["p_z"])
    else:
        clf = clfs[method.split("_")[0]]
        names = getattr(clf, "kp_features", FEATURES_V1)
        cands, feats = [], []
        for g in grid(F, SPACE["mode"] if "is_across" in names else ("level", "ring")):
            p = pose(ring, g)
            if p is not None:
                cands.append(g)
                feats.append(dict(p[4], body_hz=body_hz))
        if not cands:
            return None
        sc = clf.predict_proba(X(feats, names))[:, 1]
        order = [cands[k] for k in np.argsort(-sc)]
    for g in order[:400]:
        p = pose(ring, g)
        if p is not None and clear(m, d, p[0], p[2], p[3]):
            return g, p
    return None


def eval_scene(i, methods=METHODS, video=None):
    clfs = {k: pickle.load(open(f, "rb")) for k, f in (("scorer", SCORER), ("robust", SCORER_NOISY), ("mix", SCORER_MIX))
            if any(mt.startswith(k) for mt in methods)}
    key, m, d, state, ok = scene(i, seed0=50000)
    info = key_info(i, key, ok, m, d)
    rows = []
    for mt in methods:
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        if not ok:
            rows.append(dict(info, method=mt, planned=False, held=False, hangs=False))
            continue
        ring = perceived(m, d, key, np.random.default_rng(90000 + i) if mt.endswith("noisy") else None)
        ch = choose(mt, m, d, ring, clfs, key["half"][2])
        if ch is None:
            rows.append(dict(info, method=mt, planned=False, held=False, hangs=False))
            continue
        g, (org, Rh, q, o, f) = ch
        try:
            r = execute(m, d, key, org, Rh, q, o, g["F"], video, RELAX if "_relax" in mt else 0.0)
        except Exception as e:
            r = dict(held=False, hangs=False, error=repr(e))
        rows.append(dict(info, method=mt, planned=True, **{k: g[k] for k in ("theta", "mode", "alpha", "s_c", "dr", "depth", "F")},
                         tilt=round(f["tilt"], 1), **r))
    return rows


def eval_job(args):
    return eval_scene(*args)


def score(src, dst, label="hangs"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    rows = [r for r in json.load(open(src)) if "error" not in r]
    y = np.array([r[label] for r in rows], int)
    G = np.array([r["i"] for r in rows])
    Xa = X(rows)
    mk = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20,
                                                l2_regularization=1.0, random_state=0)
    p = np.zeros(len(rows))
    for tr, te in GroupKFold(5).split(Xa, y, G):
        p[te] = mk().fit(Xa[tr], y[tr]).predict_proba(Xa[te])[:, 1]
    top, rand, orac = [], [], []
    for gi in np.unique(G):
        k = np.where(G == gi)[0]
        top.append(y[k[np.argmax(p[k])]])
        rand.append(y[k].mean())
        orac.append(y[k].max())
    print(f"{len(rows)} candidates on {len(np.unique(G))} drops, {label} rate {y.mean():.2f}; first pick held out by drop: "
          f"scorer top {np.mean(top):.2f}, random {np.mean(rand):.2f}, oracle {np.mean(orac):.2f}")
    clf = mk().fit(Xa, y)
    clf.kp_features = FEATURES
    pickle.dump(clf, open(dst, "wb"))
    print("saved", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=int, default=0)
    ap.add_argument("--per", type=int, default=30)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--noisy", action="store_true", help="--data / --score: the noisy-perception set")
    ap.add_argument("--eval", type=int, default=0)
    ap.add_argument("--one", type=int, default=-1)
    ap.add_argument("--method", default="scorer_5N")
    ap.add_argument("--video", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--coupling", default="ball", choices=("ball", "perp", "par", "mix"))
    ap.add_argument("--methods", default="", help='--eval: "mix" for METHODS_MIX on any coupling, or a comma list')
    a = ap.parse_args()
    global COUPLING
    COUPLING = a.coupling
    sfx = "" if a.coupling == "ball" else "_" + a.coupling
    t0 = time.time()
    if a.score:
        score(OUT / f"key_cands{'_noisy' * a.noisy}{sfx}.json", SCORER_MIX if sfx else SCORER_NOISY if a.noisy else SCORER)
        return
    if a.one >= 0:
        for r in eval_scene(a.one, (a.method,), a.video or None):
            print(r)
        print(f"{time.time() - t0:.1f} s")
        return
    methods = (METHODS_MIX if a.methods == "mix" or (sfx and not a.methods) else tuple(a.methods.split(",")) if a.methods else METHODS)
    tag = "" if not a.methods or (sfx and a.methods == "mix") else "_mixm" if a.methods == "mix" else "_custom"
    out, jobs, fn = ((OUT / f"key_cands{'_noisy' * a.noisy}{sfx}.json", [(i, a.per, a.noisy) for i in range(a.data)], data_scene) if a.data
                     else (OUT / f"key_eval{sfx}{tag}.json", [(i, methods) for i in range(a.eval)], eval_job))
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
