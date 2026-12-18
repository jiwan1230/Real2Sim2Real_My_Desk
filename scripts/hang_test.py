"""Hang test for the car key on the partition hook shelf: can the key ring be put on a hook, and does
the hook's raised tip keep it there?

A mocap "hand" welded to the key ring (as a gripper pinching the ring's rim would hold it) picks the key
up by its ring, turns the ring's axis along the hook, threads it over the hook's tip, sets it down on the
level base and lets go; the fob and the tag hang from the ring on their joints. Then the hung key is
disturbed:
    pull   0.3 N outward on the fob for 0.5 s
    kick   the key set moving 0.5 m/s outward and 0.2 m/s up (a brush of the hand)
    shove  1.0 m/s outward and 0.3 m/s up (a hard knock)
Each case runs with the real hook and with the same hook cut off at the bend (no raised tip), which shows
what the tip does. The key counts as hung while the hook still passes through the ring.

    MUJOCO_GL=egl python hang_test.py [--hook 5] [--video ../sim/render_v1/hang_test.mp4]
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOOK_X, HOOK_TOP, BAR_H = 0.665, 0.342, 0.0062  # make_scene_v1: back plate face, base top, bar height
BEND_X, TIP_X, BEND = HOOK_X - 0.0203, HOOK_X - 0.0345, np.radians(50)
RING_R, RING_WIRE = 0.0115, 0.0009  # make_scene_v1.key_assembly


def build(xml, hook, straight):
    spec = mujoco.MjSpec.from_file(str(xml))
    hand = spec.worldbody.add_body(name="hand", mocap=True)
    hand.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.003, 0, 0], contype=0, conaffinity=0, rgba=[1, 0.3, 0.2, 0.6], group=4)
    eq = spec.add_equality(name="grip", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="hand", name2="car_key_ring")
    eq.data[0:11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]  # anchor at the ring origin, ring frame on the hand frame
    eq.solref = [0.004, 1]
    if straight:  # cut the hook off at the bend: no raised tip
        for g in spec.geoms:
            if g.name in (f"hook_shelf/hook{hook}_tip", f"hook_shelf/hook{hook}_end"):
                g.contype = g.conaffinity = 0
                g.rgba = [1, 0.2, 0.2, 0.25]
    m = spec.compile()
    return m, mujoco.MjData(m)


def ring_geoms(m):
    b = m.body("car_key_ring").id
    return b, [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]


def ring_frame(m, d):
    """Ring centre and axis (world) from its capsules."""
    _, gs = ring_geoms(m)
    P = d.geom_xpos[gs]
    c = P.mean(0)
    return c, np.linalg.svd(P - c)[2][2]


def hung(m, d, y, straight):
    """The hook still passes through the ring: its centreline at the ring's x lies inside the ring."""
    c, n = ring_frame(m, d)
    lo = BEND_X if straight else TIP_X
    if abs(n[0]) < 0.5 or not (lo < c[0] < HOOK_X):
        return False
    zc = HOOK_TOP - BAR_H / 2 + max(0.0, BEND_X - c[0]) * np.tan(BEND)  # hook centreline height at the ring
    return np.hypot(c[1] - y, c[2] - zc) < RING_R - RING_WIRE


def hold_pose(m, d):
    """Ring orientation (world) with its axis along x and the slot, where the fob hangs, under its centre;
    and the slot-to-centre distance."""
    b, gs = ring_geoms(m)
    Rb = d.xmat[b].reshape(3, 3)
    P = (d.geom_xpos[gs] - d.xpos[b]) @ Rb  # capsule centres in the ring frame (origin at the slot)
    c = P.mean(0)
    e1 = np.linalg.svd(P - c)[2][2]
    e2 = c - e1 * (e1 @ c)
    e2 /= np.linalg.norm(e2)
    Rw = np.c_[[1, 0, 0], [0, 0, 1], [0, -1, 0]] @ np.c_[e1, e2, np.cross(e1, e2)].T  # e1 -> x, e2 -> z
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rw.flatten())
    return q, np.linalg.norm(c)


def run(xml, hook, straight, case, video=None):
    m, d = build(xml, hook, straight)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    y = -0.016 - 0.043 * (hook - 1)
    q, rc = hold_pose(m, d)
    mid = m.body("hand").mocapid[0]
    b_ring = m.body("car_key_ring").id
    d.mocap_pos[mid], d.mocap_quat[mid] = d.xpos[b_ring], d.xquat[b_ring]
    rest = HOOK_TOP + RING_WIRE - RING_R          # ring centre when its top wire sits on the base
    slot = lambda cz: cz - rc                     # the weld point (the slot) sits rc under the ring's centre
    tip_c = HOOK_TOP + 0.010                      # centre of the rounded tip end
    base_c = HOOK_TOP - BAR_H / 2
    way = [(d.xpos[b_ring] + [0, 0, 0.12], 1.5),       # lift by the ring, turning it to face the hook
           ([0.57, y, slot(tip_c) + 0.03], 2.0),
           ([TIP_X - 0.015, y, slot(tip_c)], 1.0),     # ring centred on the tip's end, 1.5 cm out
           ([TIP_X + 0.004, y, slot(tip_c)], 0.6),     # over the end
           ([BEND_X, y, slot(base_c + 0.002)], 0.8),   # down the tip to the bend
           ([HOOK_X - 0.012, y, slot(base_c + 0.002)], 0.6),  # along the base
           ([HOOK_X - 0.012, y, slot(rest + 0.0015)], 0.5)]   # set down
    dt = m.opt.timestep
    frames, renderer, cam = [], None, None
    if video:
        renderer = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.63, y, 0.31]
        cam.distance, cam.azimuth, cam.elevation = 0.26, 30, -12  # from the room, looking at the hook

    def step(n):
        for _ in range(n):
            mujoco.mj_step(m, d)
            if renderer and d.time * 30 >= len(frames):
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render().copy())

    p0, q0 = d.mocap_pos[mid].copy(), d.mocap_quat[mid].copy()
    for i, (target, secs) in enumerate(way):
        target = np.asarray(target, float)
        for k in range(int(secs / dt)):
            s = (k + 1) * dt / secs
            s = 3 * s * s - 2 * s ** 3
            d.mocap_pos[mid] = p0 + s * (target - p0)
            if i == 0:  # turn along the shortest arc from the ring's resting orientation
                dq = np.zeros(3)
                mujoco.mju_subQuat(dq, q, q0)
                qs = q0.copy()
                mujoco.mju_quatIntegrate(qs, dq, s)
                d.mocap_quat[mid] = qs
            step(1)
        p0 = target
    step(int(0.5 / dt))
    log = {"carried": hung(m, d, y, straight)}
    d.eq_active[m.equality("grip").id] = 0        # let go
    step(int(2.0 / dt))
    log["placed"] = hung(m, d, y, straight)
    if case == "pull":
        b = m.body("car_key").id
        d.xfrc_applied[b, 0] = -0.3
        step(int(0.5 / dt))
        d.xfrc_applied[b] = 0
    elif case in ("kick", "shove"):
        v = {"kick": (-0.5, 0.2), "shove": (-1.0, 0.3)}[case]
        a = m.jnt_dofadr[m.body("car_key").jntadr[0]]
        d.qvel[a:a + 3] = [v[0], 0, v[1]]         # the free joint: ring and tag ride along on their joints
    step(int(3.0 / dt))
    log["after"] = hung(m, d, y, straight)
    log["ring"] = ring_frame(m, d)[0].round(4).tolist()
    log["fob_z"] = round(float(d.xpos[m.body("car_key").id][2]), 4)
    if video:
        import cv2
        w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, frames[0].shape[1::-1])
        for f in frames:
            w.write(f[:, :, ::-1])
        w.release()
        renderer.close()
        log["video"] = f"{video} ({len(frames)} frames)"
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=Path, default=ROOT / "sim/desk_v1.xml")
    ap.add_argument("--hook", type=int, default=5, help="hook 1-6 from the window end; 3 holds the AirPods case")
    ap.add_argument("--video", type=Path, help="record the real hook with a kick from a side camera")
    ap.add_argument("--cases", nargs="+", default=["none", "pull", "kick", "shove"])
    args = ap.parse_args()
    print(f"hook {args.hook}: the hand lifts the key by its ring, threads it over the tip, sets it on the base and lets go")
    print(f"{'hook':9s} {'case':6s} {'carried':8s} {'placed':7s} {'still hung':10s} ring centre after (m)       fob z")
    for straight in (False, True):
        for case in args.cases:
            r = run(args.xml, args.hook, straight, case)
            print(f"{'cut off' if straight else 'real':9s} {case:6s} {str(r['carried']):8s} {str(r['placed']):7s} "
                  f"{str(r['after']):10s} {r['ring']}  {r['fob_z']}")
    if args.video:
        print(run(args.xml, args.hook, False, "kick", args.video)["video"])


if __name__ == "__main__":
    main()
