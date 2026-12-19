"""PiPER picks the car key up by its ring and hangs it on the hook shelf: the robot version of hang_test.py.

Grasp: the ring stands upright at the fob's end (key_assembly), so the gripper comes straight down and
pinches the ring's top wire flat between its pads, closing along the ring's axis. The fob and the tag then
hang from the ring on their joints.
Carry: planned before the grasp (which way the fingers close, whether to slide the key toward the robot
first) so the arm stays CLEAR of the scene and the fob stays below the ring's plane; see run().
Hang: PiPER reaches the hooks only with the gripper pointing +x, tilted up by BETA at most 40 deg (joint 5).
With the ring held flat its axis is the closing axis, BETA from vertical, so 90 - BETA - 50 off the hook's
raised tip. The shelf's tray hangs 7 mm over the tip's end, so the ring comes in more level than the tip
(GAMMA below horizontal) with the hook close to its far wire (DELTA), which keeps that wire under the
tray's front edge; then it slides down the tip to the bend, is let go, and the gripper backs out.
The script reads the ring's pose from the simulator (no perception).

The joints follow IK targets through the menagerie position servos made ARM_GAIN times stiffer (kv by its
square root): at the menagerie gains joint frictionloss 0.3 N m leaves the TCP 3-7 mm off, and an integral
term instead fell into stick-slip cycles. The menagerie gripper (kp 40) squeezes a 1.8 mm wire with 0.04 N,
so the gripper servo is stiffened and driven past closed to squeeze with SQUEEZE newtons.

Reported: carried (the hook through the ring while still held), placed (hung, hang_test's test, after the
gripper backed out), after (hung 5 s later with the arm home), touched (objects the arm or key touched
besides the desk, shelf and partition) and moved (free objects displaced over 3 mm).

    MUJOCO_GL=egl python piper_hang_demo.py [--hook 5] [--video ../sim/render_v1/piper_hang.mp4]
"""
import argparse
import copy
from pathlib import Path

import mujoco
import numpy as np

from hang_test import RING_R, hung, inside_loop, ring_frame

ROOT = Path(__file__).resolve().parents[1]
TCP = 0.130                                   # pinch point on link6's axis, 5 mm in from the finger ends
BETA, GAMMA, DELTA = np.radians(30), np.radians(30), 0.005
SQUEEZE, GRIP_KP = 10.0, 300.0                # the menagerie finger's forcerange
FINGER_STOP = True                             # hard finger limits (make_spec)
OPEN = 0.010                                  # finger travel each side when open (2 cm gap)
ARM_GAIN = 8.0                                # 0.3 mm TCP error 0.2 s after a move stops, 3 mm lag while moving
ASIDE, LIFT, CLEAR = -0.12, 0.08, 0.01        # carry: slide-aside y, midpoint lift, arm clearance (m)
KEY_CLEAR = 0.13                              # straight up after the grasp: the 45 g fob hangs ~9 cm under the pinch,
                                              # so at 6 cm it still dragged on the desk when the carry began, turning
                                              # the ring in the pads or pulling it out (hang_diag.py, 2026-12-19);
                                              # pointing down that high near the base is past joint 5, so the approach
                                              # tilts outward (away from the base) on the way up, as little as reach
                                              # allows (RISE_TILT, deg)
RISE_TILT = (0, 20, 40)


def make_spec(xml):
    spec = mujoco.MjSpec.from_file(str(xml))
    next(b for b in spec.bodies if b.name == "piper/link6").add_site(name="tcp", pos=[0, 0, TCP])
    g = next(a for a in spec.actuators if a.name == "piper/gripper")
    g.gainprm[0], g.biasprm[1] = GRIP_KP, -GRIP_KP
    g.inheritrange = 0                        # else the compiler resets ctrlrange to the joint's range
    g.ctrlrange = [-SQUEEZE / GRIP_KP, 0.035]
    # the fingers share one rack (joint8 = -joint7); at the default solref 0.02 the lower finger gave way
    # by 2 mm under the swinging fob and the ring fell out on the way to the hook
    next(e for e in spec.equalities if e.name1 == "piper/joint8").solref = [0.002, 1]
    # finger travel stops: at the default soft limit a 10 N squeeze that lost its object (a fob end slipping out)
    # drove both fingers ~5 mm past closed, where they crossed and stayed locked (jaw gap -9.7 mm, 2026-12-19)
    if FINGER_STOP:
        for j in spec.joints:
            if j.name in ("piper/joint7", "piper/joint8"):
                j.solref_limit = [0.002, 1]
                j.solimp_limit = [0.99, 0.999, 0.0005, 0.5, 2]
    for a in spec.actuators:
        if a.name.startswith("piper/joint"):
            a.gainprm[0] *= ARM_GAIN
            a.biasprm[1] *= ARM_GAIN
            a.biasprm[2] *= np.sqrt(ARM_GAIN)
    return spec


def build(xml):
    m = make_spec(xml).compile()
    return m, mujoco.MjData(m)


def frame(a, c):
    """Gripper orientation from its approach a and closing axis c: link6 x, y (closing), z (approach)."""
    a = a / np.linalg.norm(a)
    c = c - a * (a @ c)
    c /= np.linalg.norm(c)
    return np.c_[np.cross(c, a), c, a]


class Arm:
    def __init__(self, m, d):
        self.m, self.d, self.k = m, d, mujoco.MjData(m)   # k: a scratch copy for IK
        self.robot = {b for b in range(m.nbody) if m.body(b).name.startswith("piper/")}
        self.mc = copy.deepcopy(m)                 # for clearance checks: robot geoms report contacts within CLEAR
        self.mc.geom_margin[[g for g in range(m.ngeom) if m.geom_bodyid[g] in self.robot]] = CLEAR
        self.kc = mujoco.MjData(self.mc)
        self.touched = set()
        self.sid = m.site("tcp").id
        self.lo, self.hi = m.jnt_range[:6, 0], m.jnt_range[:6, 1]
        self.frames, self.renderer, self.cams = [], None, []

    def ik(self, pos, R, q0, iters=400, check=True):
        m, k, q = self.m, self.k, q0.copy()
        for _ in range(iters):
            k.qpos[:6] = q
            mujoco.mj_kinematics(m, k)
            mujoco.mj_comPos(m, k)
            Rc = k.site_xmat[self.sid].reshape(3, 3)
            e = np.r_[pos - k.site_xpos[self.sid], 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))]
            if np.linalg.norm(e[:3]) < 2e-5 and np.linalg.norm(e[3:]) < 2e-4:
                break
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, k, jp, jr, self.sid)
            J = np.r_[jp, jr][:, :6]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + dq * min(1, 0.1 / max(np.abs(dq).max(), 1e-12)), self.lo, self.hi)
        ok = np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < 5e-3
        assert ok or not check, f"IK failed at {pos.round(4)}: {e.round(4)}"
        return q if check else (q, ok)

    def reach(self, pos, R, q0, tries=60):
        """IK for a free move: the seed first, then random restarts; the solution nearest the seed."""
        rng = np.random.default_rng(0)
        sols = []
        for s in [q0] + [rng.uniform(self.lo, self.hi) for _ in range(tries)]:
            q, ok = self.ik(pos, R, s, 1000, check=False)
            if ok:
                sols.append(q)
        assert sols, f"no IK solution at {pos.round(4)}"
        return min(sols, key=lambda q: np.abs(q - q0).sum())

    def line(self, p0, R0, p1, R1, q0, step=0.002):
        """Joint targets along a straight TCP line, turning from R0 to R1 on the way."""
        q0_, q1_ = np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(q0_, R0.flatten())
        mujoco.mju_mat2Quat(q1_, R1.flatten())
        dq = np.zeros(3)
        mujoco.mju_subQuat(dq, q1_, q0_)
        n = max(2, int(max(np.linalg.norm(p1 - p0) / step, np.linalg.norm(dq) / 0.03)) + 1)
        path, q = [], q0
        for s in np.linspace(0, 1, n):
            qs, Rs = q0_.copy(), np.zeros(9)
            mujoco.mju_quatIntegrate(qs, dq, s)
            mujoco.mju_quat2Mat(Rs, qs)
            q = self.ik(p0 + s * (p1 - p0), Rs.reshape(3, 3), q)
            path.append(q)
        return np.array(path)

    def tcp(self):
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def pose(self, q):
        self.k.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.k)
        return self.k.site_xpos[self.sid].copy(), self.k.site_xmat[self.sid].reshape(3, 3).copy()

    def near(self, path):
        """Scene bodies other than the key that the arm comes within CLEAR of along a joint path (kinematic)."""
        m, k, out = self.mc, self.kc, set()
        for q in path:
            k.qpos[:] = self.d.qpos
            k.qpos[:6] = q
            mujoco.mj_kinematics(m, k)
            mujoco.mj_collision(m, k)
            for c in k.contact[:k.ncon]:
                b1, b2 = (m.geom_bodyid[g] for g in (c.geom1, c.geom2))
                if (b1 in self.robot) != (b2 in self.robot):
                    other = m.body(m.body_rootid[b2 if b1 in self.robot else b1]).name
                    if other != "car_key":
                        out.add(other)
        return out

    def step(self, q_ref, grip):
        m, d = self.m, self.d
        d.ctrl[:6] = q_ref
        d.ctrl[6] = grip
        mujoco.mj_step(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = (m.body_rootid[m.geom_bodyid[g]] for g in (c.geom1, c.geom2))
            r1, r2 = (m.body(b).name for b in (b1, b2))
            if {r1, r2} & {"piper_mount", "car_key"} and not {r1, r2} <= {"piper_mount", "car_key"}:
                self.touched.add(r2 if r1 in ("piper_mount", "car_key") else r1)
        if self.renderer and d.time * 30 >= len(self.frames):
            views = []
            for cam in self.cams:
                self.renderer.update_scene(d, camera=cam)
                views.append(self.renderer.render().copy())
            self.frames.append(np.concatenate(views, axis=1))

    def move(self, path, secs, grip):
        path = np.atleast_2d(path)
        n = int(secs / self.m.opt.timestep)
        for i in range(n):
            s = (i + 1) / n
            s = (3 * s * s - 2 * s ** 3) * (len(path) - 1)
            j = min(int(s), len(path) - 2) if len(path) > 1 else 0
            f = s - j
            q_ref = path[j] if len(path) == 1 else (1 - f) * path[j] + f * path[j + 1]
            self.step(q_ref, grip)
        return path[-1]

    def hold(self, q, secs, grip0, grip1=None):
        n = int(secs / self.m.opt.timestep)
        for i in range(n):
            g = grip0 if grip1 is None else grip0 + (grip1 - grip0) * (i + 1) / n
            self.step(q, g)


def threaded(m, d, hook):
    """The hook passes through the ring: where its centreline (tip end, bend, back plate) crosses the ring's
    plane lies inside the ring."""
    c, n = ring_frame(m, d)
    g = m.geom(f"hook_shelf/hook{hook}_base").id
    base = d.geom_xpos[g]
    pts = [d.geom_xpos[m.geom(f"hook_shelf/hook{hook}_end").id], base - [m.geom_size[g][0], 0, 0], base + [m.geom_size[g][0], 0, 0]]
    for p0, p1 in zip(pts, pts[1:]):
        s0, s1 = (p0 - c) @ n, (p1 - c) @ n
        if s0 * s1 <= 0 and s0 != s1:
            x = p0 + (p1 - p0) * s0 / (s0 - s1)
            if inside_loop(m, d, x):
                return True
    return False


def in_hand(m, d, arm):
    """Ring centre, ring axis and the fob's centre of mass in the TCP frame."""
    p, R = arm.tcp()
    c, n = ring_frame(m, d)
    return R.T @ (c - p), R.T @ n, R.T @ (d.xipos[m.body("car_key").id] - p)


def run(xml, hook, video=None, log=print):
    m, d = build(xml)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    arm = Arm(m, d)
    y = -0.016 - 0.043 * (hook - 1)
    if video:                                                    # wide, and the hook's profile from the robot's side
        arm.renderer = mujoco.Renderer(m, 720, 640)
        for lookat, dist, az, el in (([0.33, -0.12, 0.17], 0.95, 62, -20), ([0.632, y, 0.342], 0.15, 100, -15)):
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, dist, az, el
            arm.cams.append(cam)
    q = d.qpos[:6].copy()
    arm.hold(q, 0.5, OPEN)                                       # let the key settle
    free = [b for b in range(m.nbody) if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
    pos0 = {b: d.xpos[b].copy() for b in free}
    arm.touched.clear()
    res = hang_key(m, d, arm, hook, q, log)
    moved = [m.body(b).name for b in free if m.body(b).name != "car_key" and
             np.linalg.norm(d.xpos[b] - pos0[b]) > 0.003]
    res.update({"touched": sorted(arm.touched - {"car_key", "desk_top", "hook_shelf", "right_partition"}), "moved": moved})
    if video:
        import cv2
        wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, arm.frames[0].shape[1::-1])
        for f in arm.frames:
            wr.write(f[:, :, ::-1])
        wr.release()
        arm.renderer.close()
        res["video"] = f"{video} ({len(arm.frames)} frames)"
    return res


def spin(k, ang):
    """Rotation by ang about the unit axis k (Rodrigues)."""
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def hang_key(m, d, arm, hook, q, log=print, ring=None, fob=None, o=None, min_top_z=-np.inf, hooks=None,
             squeeze=SQUEEZE, refresh=False, hung_test=None):
    """Pick the key up by its ring and hang it on `hook`, from joint config q. What the robot knows defaults to the
    simulator's truth; key_hang_eval.py passes estimates instead:
    ring = (centre, axis); fob = the fob's centre (which side of the ring's plane it hangs);
    o = the ring centre in the TCP frame after the grasp, or "closure": the ring estimate carried into the TCP
    frame where the fingers close (with o given, the hang orientation is the one planned before the grasp);
    hooks = the hook's (tip end, base end) from the robot's map; refresh: re-measure the ring in the hand (truth)
    just before entering the hook. min_top_z: lowest pinch point (desk guard). hung_test(m, d): the hang check
    (default hang_test.hung for an unmoved shelf). Raises AssertionError when no grasp or carry is in reach."""
    y = -0.016 - 0.043 * (hook - 1)
    hung_test = hung_test or (lambda m, d: hung(m, d, y, False))
    # hook geometry; the gripper ends tilted up by BETA with its closing axis on the ring's axis
    E_true = d.geom_xpos[m.geom(f"hook_shelf/hook{hook}_end").id].copy()
    g = m.geom(f"hook_shelf/hook{hook}_base").id
    E, B = hooks if hooks is not None else (E_true, d.geom_xpos[g] - [m.geom_size[g][0], 0, 0])
    a = np.array([np.cos(BETA), 0, np.sin(BETA)])
    w = np.array([np.cos(GAMMA), 0, -np.sin(GAMMA)])             # the ring's way in, more level than the tip
    start = lambda o, Rh: E - DELTA * a - 0.03 * w - 0.04 * a - Rh @ o   # TCP below and behind, clear of the shelf

    # grasp: straight down onto the ring's top wire, pads parallel to the ring
    c, n = ring_frame(m, d) if ring is None else ring
    up = np.array([0, 0, 1.0]) - n[2] * n
    top = c + RING_R * up / np.linalg.norm(up)
    top[2] = max(top[2], min_top_z)
    above = top + [0, 0, 0.06]                                   # higher up, pointing down is past joint 5
    lifted = top + [0, 0, KEY_CLEAR]                             # the whole key off the desk before the carry
    out = top - d.xpos[m.body("piper/base_link").id]
    side = np.cross([0, 0, 1.0], [out[0], out[1], 0]) / np.hypot(out[0], out[1])   # tilting about it turns the
                                                                 # approach outward for a negative angle
    # Plan the carry to the hook before the grasp, over two choices:
    # - which way the fingers close. The fob hangs off the ring's plane (its slot is 22 deg off the ring) and
    #   the ring's hinge in the slot turns only in that plane, so once the closing axis tilts, the fob's weight
    #   twists the ring about the pinch. With the fob above the ring's plane that pried the ring out of the
    #   pads even at 10 N; below it the fob leans on the lower finger and the ring stays put. At the hook the
    #   fob is below; the closing direction at the grasp decides which way the wrist turns to get there.
    # - whether to slide the key toward the robot first: going straight over, the gripper swept through the
    #   tumbler 8 cm past the key for the hooks on the robot's side.
    # Take a path that keeps the arm CLEAR of everything, then the one that lets the fob rise least. The path
    # includes the way down to the grasp: checking only the carry, the wrist swept the tumbler next to the key on
    # the way to the top wire for one closing sign and the pads closed on nothing (9 of 12 hang_big2 failures).
    f_n = ((d.xipos[m.body("car_key").id] if fob is None else fob) - c) @ n   # fob's side of the ring's plane
    hang_frame = lambda fob_c: frame(a, -np.sign(fob_c) * np.array([-np.sin(BETA), 0, np.cos(BETA)]))
    lerp = lambda q0, q1: [(1 - s) * q0 + s * q1 for s in np.linspace(0, 1, 21)]
    plans = []
    for sgn in (1, -1):
        Rg, Rh = frame(np.array([0, 0, -1.0]), sgn * n), hang_frame(sgn * f_n)
        q_up = arm.reach(above, Rg, q)
        try:
            down = arm.line(above, Rg, top, Rg, q_up)
        except AssertionError:
            continue
        q_top = down[-1]
        for tilt in RISE_TILT:
            R1 = spin(side, -np.radians(tilt)) @ Rg
            try:
                q_hi = arm.line(top, Rg, lifted, R1, q_top)[-1]
                break
            except AssertionError:
                pass
        else:
            continue
        for aside in (False, True):
            try:
                slide = arm.line(lifted, R1, lifted + [0, ASIDE - lifted[1], 0], R1, q_hi) if aside else np.array([q_hi])
                q_h = arm.reach(start(np.array([0, 0, RING_R]), Rh), Rh, slide[-1])
                pm, Rm = arm.pose(0.5 * (slide[-1] + q_h))
                q_m = arm.reach(pm + [0, 0, LIFT], Rm, 0.5 * (slide[-1] + q_h))
            except AssertionError:
                continue
            path = np.r_[slide, lerp(slide[-1], q_m), lerp(q_m, q_h)]
            fob_up = max(np.sign(sgn * f_n) * arm.pose(qq)[1][2, 1] for qq in path)
            plans.append((len(arm.near(np.r_[lerp(q, q_up), down, path])), fob_up, sgn, aside, Rg, q_up, R1, slide, q_m))
    near, fob_up, sgn, aside, Rg, q_up, R1, slide, q_m = min(plans, key=lambda p: p[:2])
    log(f"carry plan: fingers close along {sgn:+d} x ring axis, {'slide toward the robot first, ' if aside else ''}"
        f"fob rises at most {fob_up:.2f} g along the closing axis" + (f"; WARNING: arm within {CLEAR} m of {near} objects" if near else ""))
    grip = -squeeze / GRIP_KP
    q = arm.move(np.array([q, q_up]), 2.5, OPEN)
    q = arm.move(arm.line(above, Rg, top, Rg, q), 1.2, OPEN)
    arm.hold(q, 0.6, OPEN, grip)
    arm.hold(q, 0.4, grip)
    gap = d.qpos[6] - d.qpos[7]                                  # under key_monitor's 0.6 mm: closed on nothing
    assert gap > 0.0006, f"grasp missed: jaw gap {gap * 1e3:.2f} mm"
    if isinstance(o, str):                                       # "closure": where the fingers closed
        p, R = arm.tcp()
        o = R.T @ (c - p)
    q = arm.move(arm.line(top, Rg, lifted, R1, q), 2.5, grip)
    arm.hold(q, 0.8, grip)
    o_true, k, fob_h = in_hand(m, d, arm)
    log(f"grasped: ring centre in the TCP frame {(o_true * 1000).round(1)} mm, axis {k.round(3)}, fob {(fob_h * 1000).round(1)} mm")

    # hang: ring centre path in world
    if o is None:
        o, Rh = o_true, hang_frame(fob_h[1])
    else:
        Rh = hang_frame(sgn * f_n)
    tcp_of = lambda pc: pc - Rh @ o
    ring_way = [start(np.zeros(3), Rh),                           # below and behind, clear of the shelf
                E - DELTA * a - 0.03 * w,                         # 3 cm out along the way in
                E - DELTA * a,                                    # the tip's end in the ring, near its far wire
                B - DELTA * a + [0.002, 0, 0]]                    # down the tip, just past the bend
    log("ring way (m): " + "  ".join(str(p.round(4)) for p in ring_way))
    if aside:
        q = arm.move(slide, 1.5, grip)
    q = arm.move(np.array([q, q_m, arm.reach(tcp_of(ring_way[0]), Rh, q_m)]), 6.0, grip)
    if refresh:                                                  # the ring where it is in the hand now
        p0 = tcp_of(ring_way[0])
        o = in_hand(m, d, arm)[0]
        q = arm.move(arm.line(p0, Rh, tcp_of(ring_way[0]), Rh, q), 0.8, grip)
    tip_err = None
    for i, (p_from, p_to, secs) in enumerate(zip(ring_way, ring_way[1:], (1.5, 1.5, 1.5))):
        q = arm.move(arm.line(tcp_of(p_from), Rh, tcp_of(p_to), Rh, q), secs, grip)
        cc, _ = ring_frame(m, d)
        log(f"  ring centre {cc.round(4)} (aimed at {p_to.round(4)}, off {np.linalg.norm(cc - p_to) * 1000:.1f} mm)")
        if i == 1:                                               # at the tip: off where it should be on the real hook
            tip_err = cc - (E_true - DELTA * a)
    log(f"  in hand now {(in_hand(m, d, arm)[0] * 1000).round(1)} mm")
    arm.hold(q, 0.5, grip)
    carried = threaded(m, d, hook)
    arm.hold(q, 0.5, grip, OPEN)                                 # let go
    arm.hold(q, 0.5, OPEN)
    p, _ = arm.tcp()
    back = p - 0.035 * a                                         # straight out of the ring, then away
    q = arm.move(arm.line(p, Rh, back, Rh, q), 1.2, OPEN)
    arm.hold(q, 1.0, OPEN)
    placed = hung_test(m, d)                                     # the open pads no longer box the ring in
    q = arm.move(np.array([q, m.key("home").qpos[:6]]), 3.0, OPEN)
    arm.hold(q, 2.0, OPEN)
    return {"carried": bool(carried), "placed": bool(placed), "after": bool(hung_test(m, d)),
            "ring": ring_frame(m, d)[0].round(4).tolist(), "fob_z": round(float(d.xpos[m.body("car_key").id][2]), 4),
            "tip_err_mm": (tip_err * 1000).round(2).tolist(), "o_used_mm": (np.asarray(o) * 1000).round(2).tolist(),
            "o_true_mm": (o_true * 1000).round(2).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=Path, default=ROOT / "sim/desk_v1.xml")
    ap.add_argument("--hook", type=int, default=5, help="hook 1-6 from the window end; 3 holds the AirPods case")
    ap.add_argument("--video", type=Path, help="record a wide view and a close-up of the hook side by side")
    args = ap.parse_args()
    print(run(args.xml, args.hook, args.video))


if __name__ == "__main__":
    main()
