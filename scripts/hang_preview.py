"""Preview of a real_pick.py hang plan (--dry-hang's dryhang_K.json or a run's hang_NN.json) in the planner's world: the
sim PiPER on the real base, the shelf moved onto the measured hook tips. The arm follows the planned legs at their
streamed timing; the key ring as fitted in the pick rides rigidly in the hand (green) until the fingers open; the
measured hooks are drawn tip to bend (yellow, the target thicker). Kinematic only: no physics, no key body.

    python hang_preview.py ../real/pick/1221_1514 ../real/pick/1221_1514_dryhang/dryhang_5.json
"""
import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

import real_pick as rp
from loop_video import mp4, put

H, W = 540, 640                                                   # one view
FPS = 30


def minjerk(s):
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def line(scene, a, b, width, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
    scene.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="the pick run whose last fit and plan the hang was planned from")
    ap.add_argument("plan", help="dryhang_K.json or hang_NN.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    P = rp.Planner()
    m, d = P.m, P.d
    F, g, _ = rp.load_pick(a.run_dir)
    plan = json.load(open(a.plan))
    hook, legs = plan["hook"], [(n, np.array(p)) for n, p in plan["legs"].items()]
    p_c, R_c = P.arm.pose(g["down"][-1])
    loop_hand = (F["P"] - p_c) @ R_c                              # the fitted ring in the TCP frame at the pinch
    roots = [m.body(n).id for n in ("car_key", "car_key_ring", "car_key_tag", "key_ring", "piper_pedestal")]
    hide = [b for b in range(m.nbody) if m.body_rootid[b] in roots]   # the sim's key; its pedestal stayed at the sim base
    m.geom_rgba[np.isin(m.geom_bodyid, hide), 3] = 0
    E, _ = P.hooks[hook]
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    wide.lookat[:], wide.distance, wide.azimuth, wide.elevation = [0.36, -0.12, 0.22], 1.0, 62, -20   # loop_video's
    close.lookat[:], close.distance, close.azimuth, close.elevation = E + [-0.02, 0, -0.02], 0.30, 60, -15
    r = mujoco.Renderer(m, H, W)
    frames, loop_w = [], None
    steps = [(n, p, rp.leg_secs(n, p)) for n, p in legs]
    for name, path, secs in [("start", legs[0][1][:1], 0.8)] + steps + [("end", legs[-1][1][-1:], 1.0)]:
        n_f = max(1, int(secs * FPS))
        released = name in ("back out", "retreat", "to overview", "end")
        P.fingers(rp.hang.OPEN if released else rp.CLOSED)
        for i in range(1, n_f + 1):
            x = minjerk(i / n_f) * (len(path) - 1)
            j = min(int(x), max(len(path) - 2, 0))
            q = path[j] + (x - j) * (path[j + 1] - path[j]) if len(path) > 1 else path[0]
            P.set_q(q)
            if not released:
                p, R = P.arm.tcp()
                loop_w = p + loop_hand @ R.T
            views = []
            for cam in (wide, close):
                r.update_scene(d, camera=cam)
                for k, (Ek, Bk) in P.hooks.items():
                    line(r.scene, Ek, Bk, 0.0025 if k == hook else 0.0012, (1, 0.85, 0.1, 1) if k == hook else (0.6, 0.6, 0.6, 1))
                for p0, p1 in zip(loop_w, np.roll(loop_w, -1, 0)):
                    line(r.scene, p0, p1, 0.0008, (0.2, 0.9, 0.3, 1))
                views.append(np.ascontiguousarray(r.render()))
            f = np.concatenate(views, 1)
            f[:44] = (f[:44] * 0.55).astype(np.uint8)
            put(f, f"hook {hook}: {name}  (P(hang) {plan['info']['p']:.2f}, planned on the real base and measured hooks)", (12, 30), 0.7)
            frames.append(f)
    r.close()
    out = a.out or os.path.splitext(a.plan)[0] + ".mp4"
    mp4(frames, out)
    print("wrote", out, f"{len(frames) / FPS:.0f} s")


if __name__ == "__main__":
    main()
