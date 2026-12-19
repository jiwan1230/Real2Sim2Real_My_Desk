"""Can the six identical hooks be found without truth? Wrist camera from a look pose in front of the shelf
(TCP 20-26 cm back from the hooks, level, facing +x) and the top camera; SAM3 "hook" on both; overlays and
instance counts, with the true hook tips projected for scoring only.

    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 python hook_check.py
"""
import cv2
import mujoco
import numpy as np

import key_skill as ks
import perception as pc
import piper_hang_demo as hang

views = ks.load()
m = views.m
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
arm = hang.Arm(m, d)
sam = pc.Sam3()
tips = np.array([d.geom_xpos[m.geom(f"hook_shelf/hook{k}_end").id] for k in range(1, 7)])
out = []
for name, back, y in (("wrist_26", 0.26, -0.125), ("wrist_20", 0.20, -0.125), ("wrist_20_left", 0.20, -0.06)):
    p = np.array([0.6336 - back, y, 0.345])
    R = hang.frame(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    q = arm.reach(p, R, d.qpos[:6].copy())
    if q is None:
        print(name, "unreachable")
        continue
    d.qpos[:6] = q
    mujoco.mj_forward(m, d)
    out.append((name, "wrist"))
    rgb, depth, _ = views.render(d, "wrist")
    cam = ks.camera(m, d, "wrist")
    out[-1] = (name, rgb, cam, depth)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
rgb, depth, _ = views.render(d, "top")
out.append(("top", rgb, ks.camera(m, d, "top"), depth))
sheet = []
for name, rgb, cam, depth in out:
    for text in ("hook", "metal hook"):
        inst = sam(rgb, text, 0.2)
        uv, _ = ks.project(cam, tips)
        im = rgb.copy()
        for mk, s, b in inst:
            im[cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0] = (255, 0, 0)
        for u, v in uv:
            cv2.circle(im, (int(u), int(v)), 6, (0, 255, 0), 2)
        cents = [np.argwhere(mk).mean(0)[::-1] for mk, _, _ in inst]
        hit = sum(min(np.linalg.norm(c - t) for c in cents) < 25 for t in uv) if cents else 0
        print(f"{name:14s} {text!r:13s}: {len(inst)} instances, scores {[round(s, 2) for _, s, _ in inst][:8]}, true tips matched {hit}/6, "
              f"tip px spacing {np.median(np.linalg.norm(np.diff(uv, axis=0), axis=1)):.0f}")
        cv2.putText(im, f"{name} {text}: {len(inst)} inst, {hit}/6 tips", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
        sheet.append(cv2.resize(im, (640, 360)))
cv2.imwrite(str(ks.ROOT / "data/hook_check.jpg"), np.vstack([np.hstack(sheet[i:i + 2]) for i in range(0, len(sheet), 2)])[:, :, ::-1])
