"""Training data for the ring landmark network: randomised key scenes, wrist views from jittered look poses,
labels from sim truth.

Per scene: the key moved and turned (key_skill.random_scene), the coarse key centroid from the top camera (GT
mask + depth + 3 mm noise), the two look poses BASELINE apart (the geometry pilot's choice), each with TCP
+-15 mm / +-8 deg jitter, plus one extra jittered view of each; the arm is teleported (images only). Appearance
is randomised in the model (lights, desk and key colours) and after rendering (exposure, white balance, blur,
noise). The crop is centred on the coarse centroid's projection with +-10 % shift and scale jitter.
--place wide: the key anywhere in key_skill.WIDE_BOX / WIDE_R at any yaw; the look pair from the robot's side
turned by up to +-10 deg, 40-65 deg down, 11-16 cm away (what the wide eval's looks and re-looks use).
--ring drop: the key dropped (key_skill.random_scene), so the ring stands, leans or lies; a ring whose axis is
more than FLAT_DEG above level is "flat": its landmarks are not defined, so it is saved with flat = 1 and no
visible landmark (the network learns to say so). --physics also draws the fob mass and slot friction.

Saved: crops (N x 384 x 384 x 3 uint8), landmarks in crop px (N x 4 x 2), visibility (N x 4), and
what the robot would know (camera K, R, t, crop affine) plus truth (ring centre, axis), scene seed and view id.

    MUJOCO_GL=egl python key_kp_data.py --split train --scenes 1000 --first 0
    MUJOCO_GL=egl python key_kp_data.py --split val --scenes 200 --first 100000
    MUJOCO_GL=egl python key_kp_data.py --place wide --out data/key_kp_wide --split train --scenes 2000 --first 500000
    MUJOCO_GL=egl python key_kp_data.py --place wide --ring drop --physics --noise 0.005 --out data/key_kp_drop ...
"""
import argparse
import os
from multiprocessing import Pool

import cv2
import mujoco
import numpy as np

import key_skill as ks
import piper_hang_demo as hang
from hang_test import ring_frame

BASELINE = 0.09                                # m between the two look poses' TCPs
TCP_JIT, ROT_JIT = 0.015, 8.0
FLAT_DEG = 70.0                                # ring axis this far above level: "flat", no landmarks
W = None                                       # per-worker state


def init(place, ring="stand", physics=False, noise=0.003):
    global W
    views = ks.load()
    m = views.m
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    arm = hang.Arm(m, d)
    base = d.xpos[m.body("piper/base_link").id].copy()
    c, _ = ring_frame(m, d)
    seeds = [arm.reach(p, R, d.qpos[:6].copy()) for p, R in ks.look_poses(c, base, BASELINE)]
    look = {"light": m.light_diffuse.copy(), "head": m.vis.headlight.diffuse.copy(), "dir": m.light_dir.copy(),
            "rgba": m.geom_rgba.copy()}
    groups = {name: [g for g in range(m.ngeom) if m.body(m.body_rootid[m.geom_bodyid[g]]).name == name]
              for name in ("desk_top", "car_key")}
    W = dict(views=views, m=m, d=d, arm=arm, base=base, seeds=seeds, look=look, groups=groups, place=place,
             home=m.key("home").qpos[:6].copy(), ring=ring, physics=physics, noise=noise)


def appearance(m, rng, look, groups):
    m.light_diffuse[:] = look["light"] * rng.uniform(0.6, 1.4, (len(look["light"]), 1))
    m.vis.headlight.diffuse[:] = look["head"] * rng.uniform(0.6, 1.4)
    m.light_dir[:] = look["dir"] + rng.normal(0, 0.15, look["dir"].shape)
    m.light_dir[:] /= np.linalg.norm(m.light_dir, axis=1, keepdims=True)
    m.geom_rgba[:] = look["rgba"]
    for name, s in (("desk_top", 0.12), ("car_key", 0.15)):
        g = groups[name]
        m.geom_rgba[g, :3] = np.clip(look["rgba"][g, :3] * rng.uniform(1 - s, 1 + s, 3), 0, 1)


def camera_effects(img, rng):
    x = img.astype(np.float32) / 255
    x = np.clip(x ** rng.uniform(0.85, 1.15) * rng.uniform(0.7, 1.3) * rng.uniform(0.9, 1.1, 3), 0, 1)
    if rng.uniform() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
    x = x + rng.normal(0, rng.uniform(0.005, 0.02), x.shape)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def scene(seed):
    views, m, d, arm, base = W["views"], W["m"], W["d"], W["arm"], W["base"]
    rng = np.random.default_rng(seed)
    if not ks.random_scene(m, d, rng, place=W["place"], ring=W["ring"], physics=W["physics"]):
        return None
    c, n = ring_frame(m, d)
    elev = np.degrees(np.arcsin(min(1.0, abs(n[2]))))
    flat = elev > FLAT_DEG
    L = ks.landmarks(c, n) if elev < 89 else np.repeat(c[None], 4, 0)
    c0 = ks.coarse_key(m, d, views, rng, W["noise"])
    seeds, look = W["seeds"], {}
    if W["place"] == "wide":
        r = c0[:2] - base[:2]
        t = np.arctan2(r[1], r[0]) + np.radians(rng.uniform(-10, 10))
        look = dict(h=np.array([np.cos(t), np.sin(t), 0]), elev=np.radians(rng.uniform(40, 65)), dist=rng.uniform(0.11, 0.16))
        seeds = ks.solve_look(arm, ks.look_poses(c0, base, BASELINE, **look), W["seeds"] + [W["home"]])
        if seeds is None:
            return []
    appearance(m, rng, W["look"], W["groups"])
    out = []
    poses = ks.look_poses(c0, base, BASELINE, **look)
    for view, k in enumerate((0, 1, 0, 1)):
        p, R = poses[k]
        p = p + rng.uniform(-TCP_JIT, TCP_JIT, 3)
        R = ks.jitter(R, rng, ROT_JIT)
        q, ok = ks.ik(arm, p, R, seeds[k])
        if not ok or arm.near([q]):
            continue
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        rgb, depth, obj = views.render(d, "wrist")
        cam = ks.camera(m, d, "wrist")
        uv0, _ = ks.project(cam, c0)
        A = ks.crop_affine(uv0[0], rng)
        uv, _ = ks.project(cam, L)
        vis = np.zeros(4, bool) if flat else ks.visible(cam, L, depth, obj)
        out.append(dict(img=ks.warp(camera_effects(rgb, rng), A), kp=ks.apply_affine(A, uv).astype(np.float32),
                        vis=vis, K=cam[0], R=cam[1], t=cam[2], A=A, c=c, n=n, seed=seed, view=view, flat=flat,
                        elev=np.float32(elev)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--scenes", type=int, default=1000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--place", default="near", choices=["near", "wide"])
    ap.add_argument("--out", default="data/key_kp")
    ap.add_argument("--ring", default="stand", choices=["stand", "drop"])
    ap.add_argument("--physics", action="store_true")
    ap.add_argument("--noise", type=float, default=0.003, help="coarse key error (m), 1 sigma")
    args = ap.parse_args()
    out = ks.ROOT / args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers, initializer=init, initargs=(args.place, args.ring, args.physics, args.noise)) as pool:
        res = pool.map(scene, range(args.first, args.first + args.scenes), chunksize=8)
    rows = [r for s in res if s for r in s]
    keys = ("img", "kp", "vis", "K", "R", "t", "A", "c", "n", "seed", "view", "flat", "elev")
    np.savez(out / "data.npz", **{k: np.stack([r[k] for r in rows]) for k in keys})
    kp, vis = np.stack([r["kp"] for r in rows]), np.stack([r["vis"] for r in rows])
    inside = ((kp >= 0) & (kp < ks.OUT)).all(-1)
    print(f"{args.split}: scenes {args.scenes}, rejected {sum(s is None for s in res)}, no look IK {sum(s == [] for s in res)}, views {len(rows)}; "
          f"flat {np.mean([r['flat'] for r in rows]):.3f}; visible {vis.mean(0).round(3).tolist()}; landmarks inside the crop {inside.mean(0).round(3).tolist()}; "
          f"{os.path.getsize(out / 'data.npz') / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
