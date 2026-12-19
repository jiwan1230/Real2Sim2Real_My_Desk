"""Test frames for the hook-row registration task (Astra, sim/astra/skill_design/r4_hooks): wrist RGB-D from
random look poses in front of the shelf, the shelf itself moved off its mapped pose, SAM3 "hook" instances, the
camera the robot believes (hand-eye error in half the frames) and, for scoring only, the true hook tips/bases.

    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 python hook_data.py --frames 24 --out DIR
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

import key_skill as ks
import perception as pc
import piper_hang_demo as hang

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=24)
ap.add_argument("--out", required=True)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
views = ks.load()
m = views.m
d = mujoco.MjData(m)
arm = hang.Arm(m, d)
sam = pc.Sam3()
s = m.body("hook_shelf").id
pos0, quat0 = m.body_pos[s].copy(), m.body_quat[s].copy()
C = np.array([0.655, -0.125, 0.36])
ends = [m.geom(f"hook_shelf/hook{k}_end").id for k in range(1, 7)]
bases = [m.geom(f"hook_shelf/hook{k}_base").id for k in range(1, 7)]
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
map_tip = np.array([d.geom_xpos[g] for g in ends])
map_base = np.array([d.geom_xpos[g] - [m.geom_size[g][0], 0, 0] for g in bases])
k = 0
for seed in range(1000):
    if k >= args.frames:
        break
    rng = np.random.default_rng(seed)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    ax = rng.normal(0, 1, 3)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, ax / np.linalg.norm(ax), np.radians(rng.uniform(0, 3)))
    Rs = np.zeros(9)
    mujoco.mju_quat2Mat(Rs, q)
    Rs = Rs.reshape(3, 3)
    t = rng.uniform(-0.02, 0.02, 3)                               # shelf off its map by up to 2 cm, 3 deg
    m.body_pos[s] = C + t - Rs @ C
    m.body_quat[s] = q
    p = np.array([0.6336 - rng.uniform(0.18, 0.28), -0.125 + rng.uniform(-0.08, 0.08), 0.345 + rng.uniform(-0.03, 0.04)])
    a = hang.frame(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    R = ks.jitter(a, rng, 8.0)
    qa = arm.reach(p, R, d.qpos[:6].copy())
    if qa is None:
        continue
    d.qpos[:6] = qa
    mujoco.mj_forward(m, d)
    rgb, depth, _ = views.render(d, "wrist")
    cam_true = ks.camera(m, d, "wrist")
    K, Rc, tc = cam_true
    calib = k % 2 == 1
    if calib:                                                    # what the robot believes: hand-eye error
        Rc, tc = Rc @ ks.rot(rng, 0.3), tc + Rc @ rng.normal(0, 0.001, 3)
    inst = sam(rgb, "hook", 0.2)
    np.savez_compressed(out / f"frame_{k:02d}.npz", rgb=rgb, depth=depth.astype(np.float32), K=K, R=Rc, t=tc,
                        masks=np.array([mk for mk, _, _ in inst]) if inst else np.zeros((0, *depth.shape), bool),
                        scores=np.array([sc for _, sc, _ in inst]), calib_error=calib,
                        map_tip=map_tip, map_base=map_base, occupied=np.array([False, False, True, False, False, False]),
                        truth_tip=np.array([d.geom_xpos[g] for g in ends]),
                        truth_base=np.array([d.geom_xpos[g] - d.geom_xmat[g].reshape(3, 3)[:, 0] * m.geom_size[g][0] for g in bases]),
                        truth_R=cam_true[1], truth_t=cam_true[2], shelf_offset_mm=t * 1e3)
    print(k, "seed", seed, "instances", len(inst), "scores", np.round([sc for _, sc, _ in inst][:8], 2).tolist(), "calib err", calib)
    k += 1
m.body_pos[s], m.body_quat[s] = pos0, quat0
