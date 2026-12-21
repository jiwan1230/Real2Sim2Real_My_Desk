"""The real hook row in base_link from the wrist D455's wall images (scene_register.py's partition captures): the six
hook-tip end caps (small bright dots) are seeded by hand in one close view, carried into the other views through a
first 3D guess (rays cut with the partition plane pushed out by the tips' reach), snapped there to the brightest
small blob, and fitted over all views as one straight evenly spaced row (pixel least squares, Huber) with the
calibrated camera poses.

    python hook_locate.py ../real/scene/1221 --calib ../real/handeye/1221/handeye_all_fitJ.json \
        --seed pose_08 --seed-only --tips 453,61 561,60 671,55 785,53 903,55 1029,49
"""
import argparse
import glob
import json
import os

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

import handeye_solve as hs
import key_skill as ks

REACH = 0.02                                                      # m: first guess of the tips' reach out of the wall
SNAP = 14                                                         # px: search radius around a carried point
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def camera(m, d, cal, q):
    """The camera's pose in base_link (4 x 4) at encoder joints q (deg)."""
    dq = np.array(cal["joint_offsets_deg"])
    s = np.zeros(6)
    if any(cal.get("sag_deg_per_Nm_J2_J3", [])):
        d.qpos[:6] = np.radians(q)
        mujoco.mj_forward(m, d)
        s[1:3] = np.array(cal["sag_deg_per_Nm_J2_J3"]) * d.qfrc_bias[1:3]
    return hs.fk(m, d, np.asarray(q) + dq + s) @ np.array(cal["l6_cam"])


def ray(cam, K, dist, uv):
    n = cv2.undistortPoints(np.array([[uv]], float), K, dist).ravel()
    v = cam[:3, :3] @ np.r_[n, 1.0]
    return cam[:3, 3], v / np.linalg.norm(v)


def project(cam, K, dist, X):
    cb = np.linalg.inv(cam)
    return cv2.projectPoints(np.atleast_2d(X), cv2.Rodrigues(cb[:3, :3])[0], cb[:3, 3], K, dist)[0].reshape(-1, 2)


def snap(gray, uv, r=SNAP):
    """The brightest small blob (white top-hat) within r px of uv: its centroid, or None."""
    x, y = int(round(uv[0])), int(round(uv[1]))
    h, w = gray.shape
    x0, y0, x1, y1 = max(0, x - 3 * SNAP), max(0, y - 3 * SNAP), min(w, x + 3 * SNAP), min(h, y + 3 * SNAP)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    th = cv2.morphologyEx(gray[y0:y1, x0:x1], cv2.MORPH_TOPHAT, KER)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    th[(xx - uv[0]) ** 2 + (yy - uv[1]) ** 2 > r ** 2] = 0
    if th.max() < 10:
        return None
    mask = (th > 0.6 * th.max()).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    i = lab[np.unravel_index(np.argmax(th), th.shape)]
    return cen[i] + [x0, y0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--seed", required=True, help="the view the tips are given in")
    ap.add_argument("--tips", nargs="+", required=True, help="x,y of each hook tip in the seed view, robot side last")
    ap.add_argument("--skip", default="")
    ap.add_argument("--seed-only", action="store_true",
                    help="use the seed view only to start (its arm pose may be outside the calibrated range)")
    a = ap.parse_args()
    cal = json.load(open(a.calib))
    K, dist = np.array(cal["K"]), np.array(cal["dist"])
    reg = os.path.join(a.dir, "base_in_desk.json")                 # this folder's boards (the arm may have moved)
    boards = [p["base_board"] for p in json.load(open(reg))["places"]] if os.path.exists(reg) else cal["base_boards"]
    wall = next(np.array(B) for B in boards if abs(B[2][2]) < 0.3)  # the upright board
    n_w, p_w = wall[:3, 2], wall[:3, 3]                            # board z points into the partition
    m = ks.load().m
    d = mujoco.MjData(m)
    views = {}
    for f in sorted(glob.glob(os.path.join(a.dir, "pose_*.json"))):
        name = os.path.basename(f)[:-5]
        if name in a.skip.split(","):
            continue
        cam = camera(m, d, cal, json.load(open(f))["q_deg"])
        if (np.linalg.inv(cam) @ np.r_[p_w, 1])[2] > 0 and abs(cam[:3, 2] @ n_w) > 0.3:  # faces the partition
            views[name] = (cam, cv2.cvtColor(cv2.imread(f[:-5] + ".png"), cv2.COLOR_BGR2GRAY))
    seed = [np.array(t.split(","), float) for t in a.tips]
    cam0 = views[a.seed][0]
    X = []
    for uv in seed:                                               # first guess: the seed rays on the pushed-out plane
        o, v = ray(cam0, K, dist, uv)
        X.append(o + v * ((p_w - REACH * n_w - o) @ n_w) / (v @ n_w))
    X = np.array(X)
    obs = {}
    # the tips as one straight row: tip i = c + i * pitch * u (c 3, u 2 angles, pitch 1), fitted to every view's
    # snapped dots; per-tip triangulation is ill-conditioned along the views' common direction
    def row(x):
        u = np.array([np.cos(x[4]) * np.cos(x[3]), np.cos(x[4]) * np.sin(x[3]), np.sin(x[4])])
        return x[:3] + np.outer(np.arange(len(seed)), x[5] * u)
    u0 = (X[-1] - X[0]) / np.linalg.norm(X[-1] - X[0])
    xr = np.r_[X[0], np.arctan2(u0[1], u0[0]), np.arcsin(u0[2]), np.linalg.norm(X[-1] - X[0]) / (len(seed) - 1)]
    for it in range(3):
        X = row(xr)
        obs = {name: [] for name in views}
        for name, (cam, gray) in views.items():
            for i, uv in enumerate(project(cam, K, dist, X)):
                s = np.array(seed[i]) if name == a.seed else snap(gray, uv, SNAP if it == 0 else SNAP // 2)
                if s is not None:
                    obs[name].append((i, s))
        rows = [(views[nm][0], i, s) for nm, lst in obs.items() for i, s in lst if not (a.seed_only and nm == a.seed)]
        res = lambda x: np.concatenate([project(c, K, dist, row(x)[i])[0] - s for c, i, s in rows])
        xr = least_squares(res, xr, loss="huber", f_scale=2.0).x
    X = row(xr)
    print("views: " + ", ".join(f"{nm} ({len(lst)} tips)" for nm, lst in obs.items()))
    for i, x in enumerate(X):
        rows = [(views[nm][0], s, nm) for nm, lst in obs.items() for j, s in lst if j == i and not (a.seed_only and nm == a.seed)]
        err = [np.linalg.norm(project(c, K, dist, x)[0] - s) for c, s, _ in rows]
        print(f"tip {i + 1}: base_link mm {(x * 1e3).round(1)}, out of the partition {(p_w - x) @ n_w * 1e3:.1f} mm, "
              f"{len(rows)} views, px " + " ".join(f"{e:.1f}" for e in err))
    u = (X[-1] - X[0]) / np.linalg.norm(X[-1] - X[0])
    print(f"row: pitch {xr[5] * 1e3:.1f} mm, direction {u.round(3)} (wall normal {n_w.round(3)}: "
          f"{np.degrees(np.arcsin(abs(u @ n_w))):.1f} deg out of the wall plane), rises {np.degrees(np.arcsin(u[2])):+.2f} deg")
    out = os.path.join(a.dir, "hook_tips.json")
    json.dump({"calib": os.path.abspath(a.calib), "tips_base_m": X.round(5).tolist(),
               "obs": {nm: [[i, s.round(2).tolist()] for i, s in lst] for nm, lst in obs.items()}}, open(out, "w"), indent=1)
    for name, (cam, gray) in views.items():
        im = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for i, s in obs[name]:
            cv2.circle(im, tuple(np.round(s).astype(int)), 9, (60, 230, 60), 2)
        for i, uv in enumerate(project(cam, K, dist, X)):
            if not (np.all(np.isfinite(uv)) and -50 < uv[0] < gray.shape[1] + 50 and -50 < uv[1] < gray.shape[0] + 50):
                continue
            cv2.drawMarker(im, tuple(np.round(uv).astype(int)), (40, 40, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.putText(im, str(i + 1), tuple(np.round(uv + [6, -10]).astype(int)), 0, 0.6, (40, 40, 255), 2)
        cv2.imwrite(os.path.join(a.dir, f"hooks_{name}.jpg"), im)
    print("wrote", out)


if __name__ == "__main__":
    main()
