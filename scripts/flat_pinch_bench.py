"""A flat ring picked by pinching its wire at the rim and lifting, so that it swings up to hang in the fingers
(the user's sketch, 2026-12-22): a PiPER hand over a desk with a keychain lying flat (split ring of two coils, a
tag on a ball joint at the attachment). The fingers' collision shape is cut from the menagerie finger mesh, which
matches the real stock fingers in the wrist photos (1221_1928/04_after.png): 20 mm wide at the end, 22 mm 2 mm up,
5 mm thick; the plain sim's finger boxes stop 5 mm short of the tips (link6 z 0.135 vs 0.140). The hand frame is
link6's: z the approach, y the closing axis (radial, out of the ring), the finger ends at z = 0.140.

One trial: the pinch point on the ring's centreline at angle theta from the attachment; the hand turned alpha about
the closing axis (0: fingers vertical; otherwise one finger corner goes lowest); the tip centre (between the
finger ends) at radial distance r_h from the ring centre and s_c along the wire's tangent (toward the low corner);
the lowest finger corner h above the desk; the fingers open o each side. Descend 5 cm along the approach, close with
force F per finger, lift 10 cm, hold 1 s. Result: held, the ring's axis elevation (90 flat, 0 standing), |ring
normal . closing axis| (1: the ring between the pads), the jaw gap, contacts with the desk.

    python flat_pinch_bench.py --sweep              # the grid in main(), 6 processes -> ../data/flat_pinch/sweep.json
    python flat_pinch_bench.py --one --alpha 0 --ring_r 12.5 --F 0.5 --video out.mp4
"""
import argparse
import itertools
import json
import multiprocessing as mp
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE = ROOT / "sim/third_party/mujoco_menagerie/agilex_piper/piper.xml"
OUT = ROOT / "data/flat_pinch"
TCP, TIP = 0.130, 0.140                     # link6 z: the pinch point the planner uses, the real finger ends
RING_R, WIRE, COILS = 0.0108, 0.0006, 2      # split ring: centreline radius (the real SAM3 fits: 10-11.5 mm), wire radius, turns
TAG = (0.021, 0.011, 0.0025)                 # tag box half sizes (m), its mass, its end at the attachment
TAG_MASS = 0.010
RING_MASS = 0.0025
OPEN = 0.010                                 # finger travel each side when open (20 mm gap)
N_SEG = 24
DT, SOLREF, NOSLIP = 0.00025, 0.0005, 0


def finger_points():
    """The menagerie finger mesh vertices in the hand frame for the +y finger: x its width, y from its inner face
    (0 when closed) out, z along the approach."""
    spec = mujoco.MjSpec.from_file(str(MENAGERIE))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    l6, l7 = m.body("link6").id, m.body("link7").id
    R6 = d.xmat[l6].reshape(3, 3)
    P = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == l7 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
            W = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            P.append((W - d.xpos[l6]) @ R6)
    P = np.vstack(P)
    P[:, 1] -= P[:, 1].max()                 # inner face at y = 0 (closed), the finger toward -y in link6
    P[:, 1] *= -1                            # this finger toward +y
    return P


def finger_shape(tip_w=None, tip_len=0.008, z_cut=0.124, step=0.004, z0=0.096):
    """One finger (+y) as collision pieces in the hand frame: ("box", centre, half sizes) slices from z0 to z_cut and
    ("mesh", vertices) for the convex end below z_cut, so the taper of the last 2 mm (20 -> 22 mm wide) is smooth.
    tip_w: a narrow printed tip instead (tip_w wide, 5 mm thick, the last tip_len), the stock finger above it."""
    P = finger_points()
    end = (TIP - tip_len) if tip_w else z_cut
    parts = []
    for z in np.arange(z0, end - 1e-9, step):
        z1 = min(z + step, end)
        s = (P[:, 2] >= z - 1e-4) & (P[:, 2] <= z1 + 1e-4)
        if s.any():
            hx, y1 = np.abs(P[s, 0]).max(), P[s, 1].max()
            parts.append(("box", (0.0, y1 / 2, (z + z1) / 2), (hx, y1 / 2, (z1 - z) / 2)))
    if tip_w:
        parts.append(("box", (0.0, 0.0025, TIP - tip_len / 2), (tip_w / 2, 0.0025, tip_len / 2)))
    else:
        parts.append(("mesh", P[P[:, 2] >= z_cut - 1e-4]))
    return parts


def add_hand(s, F=3.0, mu_f=1.0, mu_t=0.0005, tip_w=None, coupled=False):
    """The hand on spec s: link6's frame as a free body "hand" welded to the mocap body "target", two fingers on
    force-limited slides (actuators grip+1, grip-1, F per finger). coupled: the slides kept equal (the real gripper's
    one motor moves both fingers alike, so the first finger to touch pushes until the other one does)."""
    w = s.worldbody
    # hand: link6's frame, a free body pulled by a weld to a mocap target (a teleported mocap hand has no velocity, so
    # its fingers' friction would not carry anything); fingers on slides along its y (+1 the outer one)
    target = w.add_body(name="target", mocap=True, pos=[0, 0, 0.3])
    hand = w.add_body(name="hand", pos=[0, 0, 0.3], gravcomp=1)
    hand.add_freejoint()
    hand.add_geom(name="palm", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.035, 0.01], pos=[0, 0, 0.085], mass=0.3,
                  contype=0, conaffinity=0, rgba=[0.2, 0.2, 0.22, 0.25])
    hand.add_camera(name="hand_x", pos=[0.075, 0, 0.128], xyaxes=[0, -1, 0, 0, 0, -1])     # along the fingers' width
    hand.add_camera(name="hand_y", pos=[0.012, -0.07, 0.125], xyaxes=[1, 0, 0, 0, 0, -1], fovy=35)  # along the closing axis
    parts = finger_shape(tip_w)
    for side in (1, -1):
        for k, pt in enumerate(parts):
            if pt[0] == "mesh":
                s.add_mesh(name=f"ftip{side:+d}", uservert=(pt[1] * [1, side, 1]).flatten().tolist())
        f = hand.add_body(name=f"finger{side:+d}", pos=[0, 0, 0], gravcomp=1)
        f.add_joint(name=f"slide{side:+d}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, side, 0], range=[-0.001, 0.035], damping=20.0,
                    armature=0.005)
        for k, pt in enumerate(parts):
            kw = dict(name=f"f{side:+d}_{k}", mass=0.02 / len(parts), condim=4, friction=[mu_f, mu_t, 0.0001], rgba=[0.25, 0.25, 0.28, 1])
            if pt[0] == "box":
                f.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(pt[2]), pos=[pt[1][0], side * pt[1][1], pt[1][2]], **kw)
            else:
                f.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"ftip{side:+d}", **kw)
        a = s.add_actuator(name=f"grip{side:+d}", target=f"slide{side:+d}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = 2000.0, -2000.0, -20.0
        a.forcelimited, a.forcerange = 1, [-F, F]
    s.add_exclude(bodyname1="finger+1", bodyname2="finger-1")
    if coupled:
        eq = s.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="slide+1", name2="slide-1", objtype=mujoco.mjtObj.mjOBJ_JOINT)
        eq.data[:5] = [0, 1, 0, 0, 0]
        eq.solref = [0.002, 1]
    weld = s.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="target", name2="hand", objtype=mujoco.mjtObj.mjOBJ_BODY)
    weld.solref = [0.004, 1]


def build(mu_f=1.0, mu_t=0.0005, F=3.0, ring_r=RING_R, tip_w=None, dt=DT, solref=SOLREF):
    """The bench: desk, keychain (free), hand (a mocap body) with two fingers on force-limited slides."""
    s = mujoco.MjSpec()
    s.option.timestep, s.option.integrator = dt, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone, s.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    s.option.noslip_iterations = NOSLIP
    s.default.geom.solref = [solref, 1]                          # stiff: the ring weighs grams, a soft contact lets the pads pass through
    w = s.worldbody
    w.add_geom(name="desk", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.01], pos=[0, 0, -0.01], friction=[0.3, 0.002, 0.0001],
               rgba=[0.85, 0.85, 0.83, 1])
    w.add_light(pos=[0, -0.3, 0.6], dir=[0, 0.5, -1])
    # keychain: the ring's attachment at the origin of its body, the ring in the xy plane toward +x, coils stacked in z
    ring = w.add_body(name="ring", pos=[0, 0, WIRE * COILS + 0.0002])
    ring.add_freejoint()
    th = np.linspace(0, 2 * np.pi, N_SEG + 1)
    for c in range(COILS):
        z = (2 * c - (COILS - 1)) * WIRE
        pts = np.c_[ring_r - ring_r * np.cos(th), ring_r * np.sin(th), np.full(len(th), z)]
        for i in range(N_SEG):
            ring.add_geom(name=f"ring_{c}_{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[WIRE, 0, 0],
                          fromto=np.r_[pts[i], pts[i + 1]], mass=RING_MASS / (COILS * N_SEG), condim=4,
                          friction=[0.3, mu_t, 0.0001], rgba=[0.72, 0.73, 0.75, 1])
    tag = ring.add_body(name="tag", pos=[0, 0, 0])
    tag.add_joint(name="tag_ball", type=mujoco.mjtJoint.mjJNT_BALL, damping=2e-6, armature=2e-6, frictionloss=1e-4)
    tag.add_geom(name="tag", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(TAG), pos=[-TAG[0] - 0.002, 0, -WIRE * COILS + TAG[2]],
                 mass=TAG_MASS, condim=4, friction=[0.4, 0.002, 0.0001], rgba=[0.06, 0.06, 0.07, 1])
    add_hand(s, F, mu_f, mu_t, tip_w)
    w.add_camera(name="side", pos=[0.02, -0.11, 0.06], xyaxes=[1, 0, 0, 0, 0.45, 0.89])
    w.add_camera(name="end", pos=[0.13, 0.0, 0.06], xyaxes=[0, 1, 0, -0.45, 0, 0.89])
    m = s.compile()
    return m, mujoco.MjData(m)


def frame(a, c):
    a = a / np.linalg.norm(a)
    c = c - a * (a @ c)
    c /= np.linalg.norm(c)
    return np.c_[np.cross(c, a), c, a]


def ring_normal(d, m):
    return d.xmat[m.body("ring").id].reshape(3, 3)[:, 2].copy()


def trial(alpha=0.0, s_c=0.0, h=0.0003, F=1.0, theta=180.0, mu_t=0.0005, mu_f=1.0, o=0.006, r_h=None, ring_r=RING_R,
          tip_w=None, video=None, cam="side", settle=0.4):
    """One pinch-and-lift (see the module doc). Lengths in m, angles in deg, F in N per finger. r_h None: the tip
    centre midway between the inner pad at the largest chord that fits the finger and the outer pad 1 mm off the wire."""
    m, d = build(mu_f, mu_t, F, ring_r, tip_w)
    rid, mid, hid = m.body("ring").id, m.body_mocapid[m.body("target").id], m.body("hand").id
    hq = m.jnt_qposadr[m.body_jntadr[hid]]
    sl = [m.joint("slide+1").qposadr[0], m.joint("slide-1").qposadr[0]]
    act = [m.actuator("grip+1").id, m.actuator("grip-1").id]
    frames, rend = [], (mujoco.Renderer(m, 480, 640) if video else None)
    cams = cam.split(",")

    def snap():
        if rend is not None:
            views = []
            for c_ in cams:
                rend.update_scene(d, camera=c_)
                views.append(rend.render().copy())
            frames.append(np.hstack(views))

    def run(secs, target=None, grip=None, every=0.02):
        p0 = d.mocap_pos[mid].copy()
        n, k_snap = int(secs / m.opt.timestep), max(1, int(every / m.opt.timestep))
        for k in range(n):
            if target is not None:
                s_ = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / n)
                d.mocap_pos[mid] = p0 + s_ * (np.asarray(target) - p0)
            if grip is not None:
                d.ctrl[act] = grip
            mujoco.mj_step(m, d)
            if k % k_snap == 0:
                snap()

    def touching(prefix):
        return [i for i in range(d.ncon) if any(m.geom(g).name.startswith(prefix) for g in (d.contact[i].geom1, d.contact[i].geom2))
                and any(m.geom(g).name.startswith("ring") for g in (d.contact[i].geom1, d.contact[i].geom2))]

    d.qpos[sl] = o
    d.ctrl[act] = o
    mujoco.mj_forward(m, d)
    run(settle)
    Rr = d.xmat[rid].reshape(3, 3)
    th = np.radians(theta)
    c = d.xpos[rid] + Rr @ [ring_r, 0, 0]                        # ring centre; the attachment at the body origin
    u = Rr @ [-np.cos(th), np.sin(th), 0]                       # radial, out through the pinch point
    t = np.cross(Rr[:, 2], u)
    ap = np.cos(np.radians(alpha)) * -Rr[:, 2] + np.sin(np.radians(alpha)) * t
    R = frame(ap, u)
    xs = (-0.010, 0.010)
    x_low = min(xs, key=lambda x: ((R @ [x, 0, TIP])[2], x))
    t_low = R @ [np.sign(x_low), 0, 0]
    t_low[2] = 0
    t_low /= np.linalg.norm(t_low)
    if r_h is None:
        half = (tip_w / 2 if tip_w else 0.0112) + 0.0003
        r_p = np.sqrt(max(0.0, (ring_r - WIRE) ** 2 - half ** 2))   # inner pad face at the widest chord the finger end fits
        r_h = (r_p + ring_r + WIRE + 0.001) / 2
        o = max(o, (ring_r + WIRE + 0.001 - r_p) / 2)
    tipc = c + r_h * u + s_c * t_low
    org = tipc - R @ [0, 0, TIP]
    org[2] = h - (R @ [x_low, 0, TIP])[2]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    d.qpos[sl] = o
    d.ctrl[act] = o
    above = org - 0.05 * ap
    d.mocap_pos[mid], d.mocap_quat[mid] = above, quat
    d.qpos[hq:hq + 3], d.qpos[hq + 3:hq + 7] = above, quat
    d.qvel[m.jnt_dofadr[m.body_jntadr[hid]]:][:6] = 0
    mujoco.mj_forward(m, d)
    run(0.15, grip=o)
    run(1.0, org, grip=o)
    landed = len(touching("f")) > 0                              # a finger on the ring before closing: it did not go in
    run(0.6, grip=-0.001)                                        # close past contact; the force limit sets the squeeze
    jaw = float(d.qpos[sl].sum())
    desk_f = 0.0
    for i in range(d.ncon):
        g1, g2 = m.geom(d.contact[i].geom1).name, m.geom(d.contact[i].geom2).name
        if "desk" in (g1, g2) and (g1.startswith("f") or g2.startswith("f")):
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f6)
            desk_f += abs(f6[0])
    n0 = ring_normal(d, m)
    run(1.5, org + [0, 0, 0.10], grip=-0.001)
    run(1.0, grip=-0.001)
    lifted = bool(d.xpos[rid][2] > 0.05)
    n1, Rh = ring_normal(d, m), d.xmat[hid].reshape(3, 3)
    out = dict(alpha=alpha, s_c_mm=round(s_c * 1e3, 1), h_mm=round(h * 1e3, 1), F=F, theta=theta, mu_t=mu_t, mu_f=mu_f,
               o_mm=round(float(o) * 1e3, 1), r_h_mm=round(float(r_h) * 1e3, 1), ring_r_mm=round(ring_r * 1e3, 1),
               tip_w_mm=round(tip_w * 1e3, 1) if tip_w else None, landed=landed,
               held=lifted and len(touching("f")) > 0,
               elev0=round(float(np.degrees(np.arcsin(min(1, abs(n0[2]))))), 1),
               elev=round(float(np.degrees(np.arcsin(min(1, abs(n1[2]))))), 1),
               n_dot_close=round(float(abs(n1 @ Rh[:, 1])), 3), jaw_mm=round(jaw * 1e3, 2), desk_N=round(desk_f, 2),
               jaw_end_mm=round(float(d.qpos[sl].sum()) * 1e3, 2))
    if video and frames:
        from loop_video import mp4
        mp4(frames, video)
    return out


def worker(kw):
    try:
        return trial(**kw)
    except Exception as e:                                       # a bad contact config: record it, keep going
        return dict(kw, error=repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--one", action="store_true")
    for k, v in dict(alpha=0.0, s_c=0.0, h=0.3, F=1.0, theta=180.0, mu_t=0.0005, mu_f=1.0, o=6.0, r_h=-1.0, ring_r=RING_R * 1e3,
                     tip_w=0.0).items():
        ap.add_argument(f"--{k}", type=float, default=v)          # lengths in mm
    ap.add_argument("--video", default="")
    ap.add_argument("--cam", default="side")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(OUT / "sweep.json"))
    a = ap.parse_args()
    if a.one:
        t0 = time.time()
        print(trial(a.alpha, a.s_c / 1e3, a.h / 1e3, a.F, a.theta, a.mu_t, a.mu_f, a.o / 1e3, None if a.r_h < 0 else a.r_h / 1e3,
                    a.ring_r / 1e3, a.tip_w / 1e3 or None, video=a.video or None, cam=a.cam), f"{time.time() - t0:.1f} s")
        return
    grid = []
    for ring_r, F, theta, mu_f, h in itertools.product((0.0108, 0.0115, 0.0125), (0.3, 0.6, 1.0, 2.0, 4.0), (90, 180, 270), (1.0, 0.5),
                                                       (0.0003, 0.001)):
        for alpha, s_c in [(0, 0.0)] + [(al, sc) for al in (15, 30, 45, -30) for sc in (-0.008, -0.006, -0.004, -0.002)]:
            grid.append(dict(alpha=alpha, s_c=s_c, h=h, F=F, theta=theta, mu_f=mu_f, ring_r=ring_r))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    with mp.Pool(a.workers) as pool:
        for r in pool.imap_unordered(worker, grid, chunksize=4):
            rows.append(r)
            if len(rows) % 100 == 0:
                print(f"{len(rows)}/{len(grid)} ({time.time() - t0:.0f} s)", flush=True)
                json.dump(rows, open(a.out, "w"))
    json.dump(rows, open(a.out, "w"))
    print(f"done {len(rows)} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
