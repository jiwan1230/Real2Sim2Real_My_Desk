"""Shared parts of the camera-based car-key pick (steps 1-3 of the skill pipeline, design with Astra in
sim/astra/skill_design/r1-r2): a randomised key scene, the ring's landmarks, wrist look poses, the two-view ring
fit and the landmark network.

Ring landmarks are defined by gravity, not by the slot (the ring swings in its own plane about the slot, so the
slot is not opposite the top): with c the ring centre, n its axis and up the vertical projected into the ring's
plane, TOP = c + R up (where the expert pinches), BOTTOM = c - R up and the lateral pair c +- R (n x up), which
has no fixed order between views. fit_ring() finds c and n (radius known) from any views' 2-D landmarks.
"""
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

import camera_rig
import loop_objects
import piper_hang_demo as hang
from hang_test import RING_R, ring_frame

ROOT = Path(__file__).resolve().parents[1]
KP = ["top", "bottom", "lat_a", "lat_b"]
CROP, OUT = 640, 384                          # source crop (px at 1280 x 720) and network input: the crop is
                                              # centred on the whole key, the ring sits up to ~210 px off at one end
LOOK_DIST, LOOK_ELEV = 0.15, np.radians(45)   # TCP to the key, gripper axis below horizontal
KEY_XY, KEY_YAW = 0.025, np.radians(30)       # randomisation around the measured key pose
HINGE = (-0.10, 0.08)                         # ring="stand": ring swung in its own plane about the slot (rad); past
                                              # +0.1 the tag digs into the desk
DROP_H = (0.03, 0.08)                         # ring="drop": the key falls from this high (m), fob tilted up to
DROP_TILT = np.radians(20)                    # DROP_TILT, its ring tipped about the slot up to DROP_FLIP, after
DROP_FLIP = np.radians(60)                    # 0.5 s held there (the ring and tag hang as the slot friction lets them)
FOB_MASS = (0.035, 0.055)                     # physics=True: fob mass (kg); Chevrolet 4-button flip key, 45-48 g
                                              # with the blade in retail listings, not weighed yet
SLOT_FRICTION = (1e-5, 1e-3)                  # physics=True: ring-in-slot frictionloss (N m), log-uniform (Astra r4);
                                              # the ring's own weight gives at most 3.4e-4 N m about the slot
_NOMINAL = {}
WIDE_BOX = ((0.06, 0.38), (-0.15, 0.05))      # place="wide": key anywhere in this x, y box (m) on the desk,
WIDE_R = (0.27, 0.36)                         # this far from the arm base (the top-down pinch reaches 0.33-0.35 m,
                                              # a look pair 9 cm apart 0.27 m at 12 cm, 0.30 m at 15 cm away),
                                              # 4 cm in from the desk's front edge
Z = np.array([0, 0, 1.0])


def load(xml=None):
    """camera_rig.Views (RGB, depth, segmentation renders) of the demo's PiPER model with the D435i rig; .m is the model.
    xml: default sim/desk_v1.xml, or the loop object named by LOOP_VARIANT (loop_objects.py), whose mass then
    replaces FOB_MASS (within 20 %)."""
    global FOB_MASS
    name, v = loop_objects.variant()
    if xml is None:
        xml = loop_objects.path(name) if name else ROOT / "sim/desk_v1.xml"
    if v and "mass" in v:
        FOB_MASS = (0.8 * v["mass"], 1.2 * v["mass"])
    spec = hang.make_spec(xml)
    camera_rig.add_cameras(spec)
    views = camera_rig.Views(spec)
    views.roots[views.ms.body("car_key_ring").id] = "car_key_ring"      # the ring apart from the fob
    return views


def ring_local(m):
    """The ring's centre and axis in its body frame (origin at the slot), from its capsules."""
    b = m.body("car_key_ring").id
    P = m.geom_pos[[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom(g).name.startswith("car_key_ring/ring_")]]
    c = P.mean(0)
    return c, np.linalg.svd(P - c)[2][2]


def ring_state(m, d):
    """How the ring rests, by its axis's elevation: "stand" (< 30 deg from level), "tilt" (30-60) or "flat"."""
    _, n = ring_frame(m, d)
    e = np.degrees(np.arcsin(min(1.0, abs(n[2]))))
    return "stand" if e < 30 else "tilt" if e < 60 else "flat"


def random_scene(m, d, rng, settle=0.8, place="near", ring="stand", physics=False):
    """Key moved by up to KEY_XY / KEY_YAW (place "near") or put anywhere in WIDE_BOX / WIDE_R at any yaw and
    dropped from where it clears what is there ("wide": raised in 5 mm steps, up to 5 cm), then settled with the
    arm at home and the gripper open. ring="stand": the ring swung in its own plane (HINGE); False if the key
    starts inside something or the ring does not end up standing. ring="drop": the key held DROP_H up, tilted,
    its ring tipped and swung at random until the ring and tag hang, then let fall, so the ring rests as it lands
    (standing, inclined or flat, ring_state()); False if it starts inside something, leaves the desk or still
    moves. physics=True also draws the fob mass (FOB_MASS) and the slot friction (SLOT_FRICTION)."""
    mujoco.mj_resetDataKeyframe(m, d, 0)
    kb = m.body("car_key").id
    a = m.jnt_qposadr[m.body_jntadr[kb]]
    rb = m.body("car_key_ring").id
    ball = m.body_jntnum[rb] > 0                                  # a rigid loop (loop_objects) has no joint
    ra, rd = m.jnt_qposadr[m.body_jntadr[rb]], m.jnt_dofadr[m.body_jntadr[rb]]
    q = np.zeros(4)
    if place == "wide":
        mujoco.mj_kinematics(m, d)
        base = d.xpos[m.body("piper/base_link").id]
        while True:
            p = np.array([rng.uniform(*WIDE_BOX[0]), rng.uniform(*WIDE_BOX[1])])
            if WIDE_R[0] < np.linalg.norm(p - base[:2]) < WIDE_R[1] and p[1] > -0.1643 - 0.0701 * p[0] + 0.04:
                break
        d.qpos[a:a + 2] = p
        mujoco.mju_axisAngle2Quat(q, Z, rng.uniform(-np.pi, np.pi))
    else:
        d.qpos[a:a + 2] += rng.uniform(-KEY_XY, KEY_XY, 2)
        mujoco.mju_axisAngle2Quat(q, Z, rng.uniform(-KEY_YAW, KEY_YAW))
    mujoco.mju_mulQuat(d.qpos[a + 3:a + 7], q, d.qpos[a + 3:a + 7].copy())
    c_l, n_l = ring_local(m)
    if ball:
        mujoco.mju_axisAngle2Quat(d.qpos[ra:ra + 4], n_l, rng.uniform(*HINGE))
    d.qpos[6:8] = hang.OPEN, -hang.OPEN
    d.ctrl[6] = hang.OPEN
    if physics:
        nom = _NOMINAL.setdefault(id(m), (m.body_mass[kb], m.body_inertia[kb].copy()))
        s = rng.uniform(*FOB_MASS) / nom[0]
        m.body_mass[kb], m.body_inertia[kb] = nom[0] * s, nom[1] * s
        if ball:
            m.dof_frictionloss[rd:rd + 3] = np.exp(rng.uniform(*np.log(SLOT_FRICTION)))
    key = {m.body(b).name for b in range(m.nbody) if m.body(m.body_rootid[b]).name == "car_key"}

    def inside(tol=-0.002):                                       # (the tag disc may start a few mm in; it settles)
        mujoco.mj_forward(m, d)
        return any(c.dist < tol and (names := {m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)}) & (key - {"car_key_tag"})
                   and not names <= key for c in d.contact[:d.ncon])
    if ring == "drop":
        d.qpos[a + 2] += rng.uniform(*DROP_H)
        ax = rng.normal(0, 1, 2)
        mujoco.mju_axisAngle2Quat(q, np.r_[ax / np.linalg.norm(ax), 0], rng.uniform(0, DROP_TILT))
        mujoco.mju_mulQuat(d.qpos[a + 3:a + 7], q, d.qpos[a + 3:a + 7].copy())
        r_hat = c_l / np.linalg.norm(c_l)
        for _ in range(20 if ball else 0):                        # tip the ring about the slot, clear of the fob
            q1, q2 = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(q1, r_hat, rng.uniform(-DROP_FLIP, DROP_FLIP))
            mujoco.mju_axisAngle2Quat(q2, n_l, rng.uniform(-np.pi / 2, np.pi / 2))
            mujoco.mju_mulQuat(d.qpos[ra:ra + 4], q1, q2)
            mujoco.mj_forward(m, d)
            if not any(c.dist < -0.0005 and {m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)} <= key
                       for c in d.contact[:d.ncon]):
                break
        else:
            if ball:
                return False
    for _ in range(10 if place == "wide" or ring == "drop" else 0):
        if not inside():
            break
        d.qpos[a + 2] += 0.005
    if inside():
        return False
    if ring == "drop":
        held = d.qpos[a:a + 7].copy()
        fd = m.jnt_dofadr[m.body_jntadr[kb]]
        for _ in range(int(0.5 / m.opt.timestep)):                # hold the fob; the ring and tag hang
            mujoco.mj_step(m, d)
            d.qpos[a:a + 7], d.qvel[fd:fd + 6] = held, 0
        settle = max(settle, 1.5)
    for _ in range(int(settle / m.opt.timestep)):
        mujoco.mj_step(m, d)
    if np.abs(d.cvel[kb]).max() > 0.02:                            # still moving
        return False
    if ring == "drop":
        return bool(-0.005 < d.xpos[kb][2] < 0.03)                  # on the desk, not on something else or the floor
    c, n = ring_frame(m, d)
    return abs(n[2]) < 0.3 and c[2] > 0.008


def landmarks(c, n):
    """TOP, BOTTOM, LAT_A, LAT_B (world, 4 x 3) of a ring with centre c and axis n."""
    up = Z - (Z @ n) * n
    up /= np.linalg.norm(up)
    lat = np.cross(n, up)
    return np.array([c + RING_R * up, c - RING_R * up, c + RING_R * lat, c - RING_R * lat])


def camera(m, d, name):
    """K (fx, fy, cx, cy) and the OpenCV camera's world rotation and centre."""
    i = m.camera(name).id
    K = camera_rig.WRIST_K if name == "wrist" else camera_rig.TOP_K
    return np.array(K), d.cam_xmat[i].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), d.cam_xpos[i].copy()


def project(cam, P):
    K, R, t = cam
    p = (np.atleast_2d(P) - t) @ R
    return np.c_[K[0] * p[:, 0] / p[:, 2] + K[2], K[1] * p[:, 1] / p[:, 2] + K[3]], p[:, 2]


def coarse_key(m, d, views, rng, noise=0.003):
    """Step 1 stand-in: the key's 3-D centroid from the top camera's mask and depth (GT mask for now), plus noise."""
    _, depth, obj = views.render(d, "top")
    K, R, t = camera(m, d, "top")
    v, u = np.nonzero(obj == "car_key")
    z = depth[v, u]
    P = np.c_[(u - K[2]) / K[0] * z, (v - K[3]) / K[1] * z, z] @ R.T + t
    return P.mean(0) + rng.normal(0, noise, 3)


def desk_height(m, d, views, c0, r=(0.04, 0.10)):
    """Desk surface z near the key from the top camera's depth: median height of the non-key pixels r[0]-r[1] m
    (horizontally) from c0. Anything lying there (the lens cloth) only raises it, which is the safe side."""
    _, depth, obj = views.render(d, "top")
    K, R, t = camera(m, d, "top")
    v, u = np.nonzero(~np.isin(obj, ["car_key", "car_key_ring"]) & (depth > 0))
    z = depth[v, u]
    P = np.c_[(u - K[2]) / K[0] * z, (v - K[3]) / K[1] * z, z] @ R.T + t
    h = np.linalg.norm(P[:, :2] - c0[:2], axis=1)
    return float(np.median(P[(h > r[0]) & (h < r[1]), 2]))


def look_poses(c0, base, baseline, h=None, dist=LOOK_DIST, elev=LOOK_ELEV):
    """Two TCP poses `dist` from c0 with the gripper axis `elev` down at it, looking along h (horizontal; default
    from the robot's base, the only way PiPER's wrist reaches with the closing axis level: +-30 deg for one pose,
    less for a pair), their TCPs `baseline` apart across the line of sight. Rotations: gripper closing axis
    horizontal."""
    if h is None:
        h = np.r_[c0[:2] - base[:2], 0]
    h = h / np.linalg.norm(h)
    side = np.cross(Z, h)
    a = np.cos(elev) * h - np.sin(elev) * Z
    out = []
    for s in (-0.5, 0.5):
        p = c0 - dist * a + s * baseline * side
        out.append((p, hang.frame(c0 - p, side)))
    return out


def ik(arm, pos, R, q0, w_rot=0.1):
    """TCP IK as bounded least squares (joint limits as bounds, analytic Jacobian, ~3 ms): finds look poses that
    the demo's clipped damped least squares (Arm.ik) misses from the same seeds. Returns q, ok."""
    m, k, sid = arm.m, arm.k, arm.sid

    def err(q):
        k.qpos[:6] = q
        mujoco.mj_kinematics(m, k)
        Rc = k.site_xmat[sid].reshape(3, 3)
        return np.r_[pos - k.site_xpos[sid], w_rot * 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))]

    def jac(q):
        k.qpos[:6] = q
        mujoco.mj_kinematics(m, k)
        mujoco.mj_comPos(m, k)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, k, jp, jr, sid)
        return -np.r_[jp, w_rot * jr][:, :6]
    sol = least_squares(err, np.clip(q0, arm.lo + 1e-6, arm.hi - 1e-6), jac=jac, bounds=(arm.lo, arm.hi),
                        xtol=1e-10, ftol=1e-12, max_nfev=200)
    e = err(sol.x)
    return sol.x, bool(np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) / w_rot < 5e-3)


def solve_look(arm, poses, seeds, restarts=8):
    """Joint solutions for the look poses (ik() from each seed, then the previous pose's solution, then random
    restarts); None if one has no solution."""
    rng = np.random.default_rng(0)
    extra = [rng.uniform(arm.lo, arm.hi) for _ in range(restarts)]
    out = []
    for p, R in poses:
        for s in list(seeds) + out[-1:] + extra:
            q, ok = ik(arm, p, R, s)
            if ok:
                out.append(q)
                break
        else:
            return None
    return out


def rot(rng, deg):
    """A random rotation, Gaussian angle of `deg` sigma about a random axis."""
    w = rng.normal(0, 1, 3)
    Q, q = np.zeros(9), np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, w / np.linalg.norm(w), np.radians(rng.normal(0, deg)))
    mujoco.mju_quat2Mat(Q, q)
    return Q.reshape(3, 3)


def jitter(R, rng, deg):
    w = rng.normal(0, 1, 3)
    w *= np.radians(deg) * rng.uniform() / np.linalg.norm(w)
    Q = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, w / np.linalg.norm(w), np.linalg.norm(w))
    mujoco.mju_quat2Mat(Q, q)
    return Q.reshape(3, 3) @ R


def visible(cam, P, depth, obj, tol=0.003):
    """Per landmark: in the image, on the ring and nothing in front of it (wire radius 0.9 mm + tol)."""
    uv, z = project(cam, P)
    out = np.zeros(len(P), bool)
    H, W = depth.shape
    for i, ((u, v), zi) in enumerate(zip(uv, z)):
        x, y = int(round(u)), int(round(v))
        if 0 <= x < W and 0 <= y < H:
            out[i] = obj[y, x] == "car_key_ring" and depth[y, x] > zi - 0.0009 - tol
    return out


def crop_affine(centre, rng=None, jitter_frac=0.10, scale_jit=0.10):
    """2 x 3 affine from the 1280 x 720 image to the OUT x OUT network crop around `centre`."""
    size, c = CROP, np.asarray(centre, float)
    if rng is not None:
        size *= rng.uniform(1 - scale_jit, 1 + scale_jit)
        c = c + rng.uniform(-jitter_frac, jitter_frac, 2) * size
    s = OUT / size
    return np.array([[s, 0, OUT / 2 - s * c[0]], [0, s, OUT / 2 - s * c[1]]])


def apply_affine(A, uv):
    return np.c_[uv, np.ones(len(uv))] @ A.T


def warp(img, A):
    return cv2.warpAffine(img, A, (OUT, OUT), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)


def fit_ring(obs, c0=None, n0=None):
    """Ring centre and axis from views [(cam, uv (4 x 2), weight (4,))] with the radius known: Huber
    reprojection fit, the lateral pair's order chosen per view. Returns c, n, rms px."""
    if c0 is None:
        c0, n0 = triangulate_init(obs)

    def unpack(x):
        th, ph = x[3:]
        return x[:3], np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])

    def res(x, orders):
        c, n = unpack(x)
        L = landmarks(c, n)
        r = []
        for (cam, uv, w), o in zip(obs, orders):
            p, _ = project(cam, L[o])
            r.append(((p - uv) * np.sqrt(w)[:, None]).ravel())
        return np.concatenate(r)

    th, ph = np.arccos(np.clip(n0[2], -1, 1)), np.arctan2(n0[1], n0[0])
    x0 = np.r_[c0, th, ph]
    L0 = landmarks(*unpack(x0))
    orders = []
    for cam, uv, w in obs:                                       # lateral order per view from the initial ring
        p, _ = project(cam, L0)
        swap = np.linalg.norm(p[2] - uv[3]) + np.linalg.norm(p[3] - uv[2]) < np.linalg.norm(p[2] - uv[2]) + np.linalg.norm(p[3] - uv[3])
        orders.append([0, 1, 3, 2] if swap else [0, 1, 2, 3])
    sol = least_squares(res, x0, args=(orders,), loss="huber", f_scale=2.0)
    c, n = unpack(sol.x)
    w = np.concatenate([np.repeat(o[2], 2) for o in obs])
    return c, n, float(np.sqrt(np.sum(sol.fun ** 2) / max(w.sum(), 1e-9)))


def triangulate(cams, uvs):
    """DLT point from >= 2 views."""
    A = []
    for (K, R, t), (u, v) in zip(cams, uvs):
        P = np.diag([K[0], K[1], 1.0]) @ np.c_[R.T, -R.T @ t]
        P[0] += K[2] * P[2]
        P[1] += K[3] * P[2]
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def triangulate_init(obs):
    cams = [o[0] for o in obs]
    top = triangulate(cams, [o[1][0] for o in obs])
    bot = triangulate(cams, [o[1][1] for o in obs])
    best = None
    for swap in (False, True):                                   # lateral pair: same or crossed order in view 2
        a = triangulate(cams, [obs[0][1][2], obs[1][1][3 if swap else 2]])
        b = triangulate(cams, [obs[0][1][3], obs[1][1][2 if swap else 3]])
        err = abs(np.linalg.norm(a - b) - 2 * RING_R)
        if best is None or err < best[0]:
            best = (err, a, b)
    _, a, b = best
    c = (top + bot + a + b) / 4
    n = np.cross(top - bot, a - b)
    return c, n / np.linalg.norm(n)


def axis_error(n, n_true):
    return np.degrees(np.arccos(min(1.0, abs(n @ n_true))))
