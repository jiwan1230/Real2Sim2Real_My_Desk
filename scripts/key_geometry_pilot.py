"""Geometry pilot (Astra r2): with PERFECT ring landmarks plus pixel noise and calibration error, how well does
the two-view ring fit recover the top wire and the axis, per baseline between the two look poses? Visibility
comes from rendered depth and segmentation; invisible landmarks are dropped. No learning involved.

Calibration error is what the robot believes about the camera: a hand-eye error shared by both views (the same
mount, CALIB: 1 mm, 0.3 deg, focal 0.5 %, 1 sigma) and a per-view arm pose error (POSE: 0.3 mm, 0.1 deg, the
servo's resting error). "pixel only" leaves both out.

    MUJOCO_GL=egl python key_geometry_pilot.py [--scenes 100] [--workers 8]
"""
import argparse
import json
from multiprocessing import Pool

import mujoco
import numpy as np

import key_skill as ks
import piper_hang_demo as hang
from hang_test import ring_frame

BASELINES = (0.035, 0.06, 0.09)
NOISE = (0.0, 1.0, 2.0, 3.0)                 # px, per landmark
CALIB = (0.001, 0.3, 0.005)                  # hand-eye (m, deg) and focal (relative) error, 1 sigma, shared by the views
POSE = (0.0003, 0.1)                         # per-view arm pose error (m, deg), 1 sigma


VIEWS = None


def init():
    global VIEWS
    VIEWS = ks.load()                                            # one model and set of renderers per worker


def scene(seed):
    views = VIEWS
    m = views.m
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    if not ks.random_scene(m, d, rng):
        return {"seed": seed, "rejected": True}
    arm = hang.Arm(m, d)
    base = d.xpos[m.body("piper/base_link").id].copy()
    c, n = ring_frame(m, d)
    L = ks.landmarks(c, n)
    c0 = ks.coarse_key(m, d, views, rng)
    q_home = d.qpos[:6].copy()
    out = {"seed": seed, "rejected": False, "res": {}}
    for b in BASELINES:
        cams, vis, q = [], [], None
        for p, R in ks.look_poses(c0, base, b):
            q, ok = arm.ik(p, R, q if q is not None else arm.reach(p, R, q_home), 1000, check=False)
            if not ok or arm.near([q]):
                break
            d.qpos[:6] = q
            mujoco.mj_forward(m, d)
            _, depth, obj = views.render(d, "wrist")
            cam = ks.camera(m, d, "wrist")
            cams.append(cam)
            vis.append(ks.visible(cam, L, depth, obj))
        if len(cams) < 2:
            out["res"][b] = None
            continue
        sep = np.linalg.norm(cams[0][2] - cams[1][2])
        rays = [(c - cam[2]) / np.linalg.norm(c - cam[2]) for cam in cams]
        r = {"sep_mm": sep * 1e3, "ray_deg": float(np.degrees(np.arccos(rays[0] @ rays[1]))), "vis": np.array(vis).astype(int).tolist(),
             "range_mm": [float(np.linalg.norm(c - cam[2]) * 1e3) for cam in cams], "err": {}}
        for calib in (False, True):
            for sig in NOISE:
                errs = []
                for k in range(5):                                 # noise and calibration draws
                    dR, dt = ks.rot(rng, CALIB[1]), rng.normal(0, CALIB[0], 3)   # hand-eye error, camera frame
                    f = 1 + rng.normal(0, CALIB[2])
                    obs = []
                    for cam, v in zip(cams, vis):
                        uv, _ = ks.project(cam, L)
                        uv = uv + rng.normal(0, sig, uv.shape)
                        K, Rc, t = cam                               # what the robot believes about this view
                        if calib:
                            Rc, t = ks.rot(rng, POSE[1]) @ Rc @ dR, t + Rc @ dt + rng.normal(0, POSE[0], 3)
                            K = K * np.r_[f, f, 1, 1]
                        obs.append(((K, Rc, t), uv, v.astype(float)))
                    if min(o[2][0] for o in obs) == 0 or sum(o[2].sum() for o in obs) < 5:
                        errs.append(None)
                        continue
                    ce, ne, rms = ks.fit_ring(obs)
                    errs.append([float(np.linalg.norm(ks.landmarks(ce, ne)[0] - L[0]) * 1e3), float(ks.axis_error(ne, n)), rms])
                r["err"][f"{'calib' if calib else 'pixel'} {sig}"] = errs
        out["res"][b] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ks.ROOT / "data/key_kp/geometry_pilot.json"))
    args = ap.parse_args()
    with Pool(args.workers, initializer=init) as pool:
        res = pool.map(scene, range(10_000, 10_000 + args.scenes))
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"))
    ok = [r for r in res if not r["rejected"]]
    print(f"scenes {len(res)}, rejected (ring not standing / key overlapping) {len(res) - len(ok)}")
    for b in BASELINES:
        rr = [r["res"][b] for r in ok if r["res"][b]]
        if not rr:
            print(f"baseline {b*1e3:.0f} mm: unreachable")
            continue
        vis = np.array([r["vis"] for r in rr])                    # scenes x views x landmarks
        print(f"baseline {b*1e3:.0f} mm: reachable {len(rr)}/{len(ok)}, camera separation {np.median([r['sep_mm'] for r in rr]):.0f} mm, "
              f"ray angle {np.median([r['ray_deg'] for r in rr]):.1f} deg, range {np.median([r['range_mm'] for r in rr]):.0f} mm, "
              f"visible (top, bottom, lat_a, lat_b) {vis.mean((0, 1)).round(2).tolist()}")
        for key in [f"{c} {sig}" for c in ("pixel", "calib") for sig in NOISE]:
            sig = key
            e = [x for r in rr for x in r["err"][key]]
            good = np.array([x for x in e if x is not None])
            if not len(good):
                print(f"   {key} px: no fits (top hidden in a view)")
                continue
            print(f"   {key} px: top-wire error median {np.median(good[:, 0]):.2f} mm, P95 {np.percentile(good[:, 0], 95):.2f} mm; "
                  f"axis median {np.median(good[:, 1]):.1f} deg, P95 {np.percentile(good[:, 1], 95):.1f} deg; no fit (top hidden) {sum(x is None for x in e)}/{len(e)}")


if __name__ == "__main__":
    main()
