"""Put a COLMAP model in metres and in a desk frame defined by the ChArUco board.

1. Triangulate every ChArUco corner from all registered views that saw it
   (linear DLT, then drop observations off by more than --max-px and redo).
2. Fit a similarity (Umeyama) from board corners (metres) to the triangulated
   corners. That gives the scale and the board pose in COLMAP coordinates.
3. Desk frame: origin at the board centre, X along the board's rows, Y along
   its columns towards the far edge, Z up (towards the cameras).
4. Check: fit a plane to sparse points near Z = 0 and report its tilt and offset.

    python align_charuco.py MODEL_IN DETECTIONS_JSON MODEL_OUT
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap


def centre_of(img):
    T = img.cam_from_world()
    return -T.rotation.matrix().T @ T.translation


def triangulate(Ps, xs):
    A = []
    for P, (x, y) in zip(Ps, xs):
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.array(A))
    X = vt[-1]
    return X[:3] / X[3]


def reproj_px(cam, P, X, xy):
    Xc = P[:, :3] @ X + P[:, 3]
    return np.linalg.norm(cam.img_from_cam(Xc) - xy)


def umeyama(src, dst):
    """dst ~= s * R @ src + t"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(sig) @ E) / S.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def fit_plane(P, iters=2000, thr=0.002, rng=np.random.default_rng(0)):
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - a) @ n) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][-1]
    return n * np.sign(n[2]), c, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_in", type=Path)
    ap.add_argument("detections", type=Path)
    ap.add_argument("model_out", type=Path)
    ap.add_argument("--max-px", type=float, default=3.0)
    ap.add_argument("--min-views", type=int, default=3)
    args = ap.parse_args()

    rec = pycolmap.Reconstruction(args.model_in)
    det = json.loads(args.detections.read_text())
    board_pts = np.array(det["corners_board_m"])
    by_name = {img.name: img for img in rec.images.values()}

    obs = {}  # corner id -> list of (camera, 3x4 P, normalized xy, pixel xy)
    for name, d in det["detections"].items():
        img = by_name.get(name)
        if img is None:
            continue
        cam = rec.cameras[img.camera_id]
        P = img.cam_from_world().matrix()
        for cid, xy in zip(d["ids"], d["xy"]):
            obs.setdefault(cid, []).append((cam, P, cam.cam_from_img(np.array(xy, float)), np.array(xy, float)))

    ids, X_colmap, errs, nviews = [], [], [], []
    for cid, o in sorted(obs.items()):
        if len(o) < args.min_views:
            continue
        X = triangulate([v[1] for v in o], [v[2] for v in o])
        e = np.array([reproj_px(v[0], v[1], X, v[3]) for v in o])
        keep = [v for v, ei in zip(o, e) if ei < args.max_px]
        if len(keep) < args.min_views:
            continue
        X = triangulate([v[1] for v in keep], [v[2] for v in keep])
        e = np.array([reproj_px(v[0], v[1], X, v[3]) for v in keep])
        ids.append(cid); X_colmap.append(X); errs.append(e); nviews.append(len(keep))
    X_colmap = np.array(X_colmap)
    allerr = np.concatenate(errs)
    print(f"corners triangulated: {len(ids)}/{len(board_pts)}, views per corner median {int(np.median(nviews))}, "
          f"reprojection median {np.median(allerr):.2f} px, 95% {np.percentile(allerr, 95):.2f} px")

    # board (OpenCV: x right, y down, z into the board) -> desk frame (z up), origin at the board centre
    nx, ny = (np.array(board_pts).max(0)[:2] / det["square_m"] + 1).round().astype(int)
    centre = np.array([nx * det["square_m"] / 2, ny * det["square_m"] / 2, 0])
    flip = np.diag([1.0, -1.0, -1.0])
    desk_pts = (board_pts[ids] - centre) @ flip.T

    s, R, t = umeyama(desk_pts, X_colmap)  # colmap ~= s R desk + t
    resid = np.linalg.norm((s * (R @ desk_pts.T)).T + t - X_colmap, axis=1) / s
    print(f"similarity fit: {1 / s:.4f} m per COLMAP unit, corner residual RMS {np.sqrt((resid ** 2).mean()) * 1000:.2f} mm, "
          f"max {resid.max() * 1000:.2f} mm")

    # desk_from_colmap is the inverse: desk = (R^T (colmap - t)) / s
    Rd, td, sd = R.T, -(R.T @ t) / s, 1 / s
    centres = np.array([sd * Rd @ centre_of(img) + td for img in rec.images.values()])
    if np.median(centres[:, 2]) < 0:  # cameras must be above the desk: turn 180 deg about X
        F = np.diag([1.0, -1.0, -1.0])
        Rd, td = F @ Rd, F @ td
        print("flipped Z so the cameras are above the desk")
    rec.transform(pycolmap.Sim3d(sd, pycolmap.Rotation3d(Rd), td))
    corners_desk = (sd * (Rd @ X_colmap.T)).T + td
    for k in "AB":
        z = np.array([centre_of(img)[2] for img in rec.images.values() if img.name.startswith(k)])
        print(f"camera {k} height above the board: {np.percentile(z, 5):.2f} to {np.percentile(z, 95):.2f} m (5-95%)")

    pts = np.array([p.xyz for p in rec.points3D.values()])
    # only points within 6 mm of the board plane: objects on the desk (wrist rest, keyboard) sit higher
    near = pts[(np.abs(pts[:, 2]) < 0.006) & (np.linalg.norm(pts[:, :2], axis=1) < 0.8)]
    n, c, inl = fit_plane(near)
    tilt = np.degrees(np.arccos(min(1.0, abs(n[2]))))
    print(f"desk plane from {inl.sum()} sparse points: tilt {tilt:.2f} deg vs board normal, "
          f"height at origin {(c @ n) / n[2] * 1000:.2f} mm")

    args.model_out.mkdir(parents=True, exist_ok=True)
    rec.write(args.model_out)
    rec.export_PLY(str(args.model_out / "points.ply"))
    (args.model_out / "desk_frame.json").write_text(json.dumps({
        "units": "m", "origin": "ChArUco board centre", "axes": "X along board rows, Y to the far edge, Z up",
        "board": det["board"], "square_m": det["square_m"],
        "m_per_colmap_unit": 1 / s, "corner_residual_rms_mm": float(np.sqrt((resid ** 2).mean()) * 1000),
        "desk_plane_tilt_deg": float(tilt), "desk_plane_height_mm": float((c @ n) / n[2] * 1000),
        "desk_from_colmap": {"scale": sd, "rotation": Rd.tolist(), "translation": td.tolist()},
        "corners_desk_m": {int(i): X.round(5).tolist() for i, X in zip(ids, corners_desk)},
    }, indent=1))
    print(f"wrote {args.model_out}")


if __name__ == "__main__":
    main()
