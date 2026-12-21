"""Hand-eye calibration of the real wrist D455 from handeye_capture.py's poses: the camera's pose in PiPER's link6
frame (eye in hand), with the board fixed in one or more places (each capture folder may hold other placements,
e.g. scene_register.py's desk and partition boards: more of the arm's workspace for the joint offsets and sag).

- the board in the camera per pose (solvePnP on the ChArUco corners, the D455's factory colour intrinsics turned
  180 deg like the image: cx' = W-1-cx, cy' = H-1-cy, tangential terms negated)
- link6 in base_link per pose from the MuJoCo model's FK (the model the pipeline plans with)
- OpenCV's calibrateHandEye (Tsai, Park, Horaud, Andreff, Daniilidis) on the first folder (one placement) for a
  start; the other poses join the placement whose board they see within 3 cm (else a new one); then one
  least-squares fit of link6 -> camera and every base_link -> board to every corner's pixel (Huber)
- optional: J2-J5 zero offsets, and gravity sag (J2, J3 deflect by a fitted gain times the model's gravity torque)
- the arm's own end pose against the model's FK (the offset in base_link and in link6, to tell a base offset from a
  flange offset)

Camera frame: OpenCV's (x right, y down, z forward) of the turned image. Run in the real2sim venv (mujoco, scipy).

    python handeye_solve.py ../real/handeye/1221 [../real/scene/1221 ...] [--skip handeye/1221/pose_00] [--fit-intrinsics]
        [--fit-joint-offsets] [--fit-sag] [--loo]
"""
import argparse
import glob
import json
import os

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

import key_skill as ks

W, H = 1280, 720
FX, FY, CX, CY = 643.921875, 642.831787109375, 651.043823242188, 364.037292480469     # rs-enumerate-devices -c
K1, K2, P1, P2, K3 = -0.0564863868057728, 0.0643201917409897, -0.000149427185533568, 0.00124889507424086, -0.0210424978286028
SQUARE, NX = 0.035, 7                                             # charuco_A4_7x5_35mm


def intrinsics():
    """The factory intrinsics for the image turned 180 deg."""
    K = np.array([[FX, 0, W - 1 - CX], [0, FY, H - 1 - CY], [0, 0, 1]])
    return K, np.array([K1, K2, -P1, -P2, K3])


def board_points(ids):
    ids = np.asarray(ids)
    return np.c_[(ids % (NX - 1) + 1) * SQUARE, (ids // (NX - 1) + 1) * SQUARE, np.zeros(len(ids))]


def T(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, np.ravel(t)
    return M


def vec(M):
    return np.r_[Rot.from_matrix(M[:3, :3]).as_rotvec(), M[:3, 3]]


def mat(x):
    return T(Rot.from_rotvec(x[:3]).as_matrix(), x[3:])


LINK = "piper/link6"                                              # the body the camera rides on (--link)


def fk(m, d, q_deg):
    """LINK in base_link (4 x 4) at joint angles q_deg."""
    d.qpos[:6] = np.radians(q_deg)
    mujoco.mj_kinematics(m, d)
    b, l6 = m.body("piper/base_link").id, m.body(LINK).id
    Rb = d.xmat[b].reshape(3, 3)
    return T(Rb.T @ d.xmat[l6].reshape(3, 3), Rb.T @ (d.xpos[l6] - d.xpos[b]))


def main():
    global LINK
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="capture folders; the first must hold one board placement")
    ap.add_argument("--skip", default="", help="poses to leave out by the end of their path, e.g. handeye/1221/pose_00")
    ap.add_argument("--fit-intrinsics", action="store_true", help="also fit fx, fy, cx, cy, k1, k2 (factory as start)")
    ap.add_argument("--loo", action="store_true", help="also predict each pose from a fit to the others")
    ap.add_argument("--link", default=LINK, help="the body the camera is fixed to")
    ap.add_argument("--fit-joint-offsets", action="store_true",
                    help="also fit zero offsets of J2-J5 (J1 is the board's turn about base z, J6 the camera's about link6 z)")
    ap.add_argument("--fit-sag", action="store_true", help="also fit J2, J3 deflection per N m of gravity torque")
    a = ap.parse_args()
    skip = list(filter(None, a.skip.split(",")))
    LINK = a.link
    K, dist = intrinsics()
    m = ks.load().m
    d = mujoco.MjData(m)
    poses = []
    for i, folder in enumerate(a.dirs):
        for f in sorted(glob.glob(os.path.join(folder, "pose_*.json"))):
            tag = "/".join(os.path.abspath(f)[:-5].split(os.sep)[-3:])        # e.g. handeye/1221/pose_00
            if any(tag.endswith(k) for k in skip):
                continue
            p = json.load(open(f))
            X, uv = board_points(p["ids"]), np.array(p["xy"])
            ok, rv, tv = cv2.solvePnP(X, uv, K, dist, flags=cv2.SOLVEPNP_IPPE)
            ok, rv, tv = cv2.solvePnP(X, uv, K, dist, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
            err = np.linalg.norm(cv2.projectPoints(X, rv, tv, K, dist)[0].reshape(-1, 2) - uv, axis=1)
            base_l6 = fk(m, d, p["q_deg"])
            mujoco.mj_forward(m, d)                               # qvel 0: qfrc_bias is the gravity torque
            poses.append(dict(name=tag, X=X, uv=uv, cam_board=T(cv2.Rodrigues(rv)[0], tv), first=i == 0,
                              q=np.array(p["q_deg"]), base_l6=base_l6, tau=d.qfrc_bias[:6].copy(),
                              pnp_px=float(np.sqrt((err ** 2).mean())), end=p["end_pose_mm_deg"]))
    n = len(poses)
    print(f"{n} poses, {sum(len(p['uv']) for p in poses)} corners; PnP RMS per pose px: "
          + " ".join(f"{p['pnp_px']:.2f}" for p in poses))
    assert sum(p["first"] for p in poses) >= 3, "need 3 or more poses in the first folder"

    # the arm's own end pose against the model's FK
    dif_b, dif_6, rot = [], [], []
    for p in poses:
        e = np.array(p["end"])
        Rf = Rot.from_euler("xyz", e[3:], degrees=True).as_matrix()
        dp = p["base_l6"][:3, 3] - e[:3] / 1000
        dif_b.append(dp)
        dif_6.append(p["base_l6"][:3, :3].T @ dp)
        rot.append(np.degrees(Rot.from_matrix(Rf.T @ p["base_l6"][:3, :3]).magnitude()))
    dif_b, dif_6 = np.array(dif_b) * 1e3, np.array(dif_6) * 1e3
    print(f"model FK - arm end pose, mm: in base_link mean {dif_b.mean(0).round(1)} sd {dif_b.std(0).round(1)}; "
          f"in link6 mean {dif_6.mean(0).round(1)} sd {dif_6.std(0).round(1)}; rotation max {max(rot):.2f} deg")

    NI = 6 if a.fit_intrinsics else 0
    NJ = 4 if a.fit_joint_offsets else 0
    NS = 2 if a.fit_sag else 0
    OFF_SD = 1.0                                                  # deg, prior on the joint offsets
    SAME_PLACE = 0.03                                             # m: board origins this close are one placement
    NP = 1                                                        # board placements (set below)

    def joint_offsets(x):
        return np.r_[0, x[6 + 6 * NP + NI:6 + 6 * NP + NI + NJ], 0] if NJ else np.zeros(6)

    def sag(x, p):
        """Deg added to each joint for gravity sag at this pose."""
        k = 6 + 6 * NP + NI + NJ
        return np.r_[0, x[k:k + NS] * p["tau"][1:3], 0, 0, 0] if NS else np.zeros(6)

    def cam_model(x):
        if not NI:
            return K, dist
        fx, fy, cx, cy, k1, k2 = x[6 + 6 * NP:6 + 6 * NP + 6]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.r_[k1, k2, dist[2:]]

    def residual(x, subset, prior=True):
        l6_cam = mat(x[:6])
        Kx, dx = cam_model(x)
        dq = joint_offsets(x)
        out = []
        for p in subset:
            base_l6 = fk(m, d, p["q"] + dq + sag(x, p)) if NJ or NS else p["base_l6"]
            base_board = mat(x[6 + 6 * p["place"]:12 + 6 * p["place"]])
            cam_board = np.linalg.inv(l6_cam) @ np.linalg.inv(base_l6) @ base_board
            rv = cv2.Rodrigues(cam_board[:3, :3])[0]
            out.append((cv2.projectPoints(p["X"], rv, cam_board[:3, 3], Kx, dx)[0].reshape(-1, 2) - p["uv"]).ravel())
        if NJ and prior:
            out.append(dq[1:5] / OFF_SD)
        return np.concatenate(out)

    def starts(subset):
        """calibrateHandEye's link6 -> camera from the first folder's poses (one board), per method."""
        sub = [p for p in subset if p["first"]]
        for name in ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"):
            R, t = cv2.calibrateHandEye([p["base_l6"][:3, :3] for p in sub], [p["base_l6"][:3, 3] for p in sub],
                                        [p["cam_board"][:3, :3] for p in sub], [p["cam_board"][:3, 3] for p in sub],
                                        method=getattr(cv2, f"CALIB_HAND_EYE_{name}"))
            yield name, T(R, t)

    def boards(subset, l6_cam):
        """Each placement's board in base_link, averaged over its poses in the subset (identity if none)."""
        out = []
        for k in range(NP):
            Ms = [p["base_l6"] @ l6_cam @ p["cam_board"] for p in subset if p["place"] == k]
            B = np.mean(Ms, axis=0) if Ms else np.eye(4)
            B[:3, :3] = Rot.from_matrix(B[:3, :3]).as_matrix()  # nearest rotation
            out.append(B)
        return out

    def solve(subset, verbose=True):
        """The best least-squares fit over the closed-form starts: (pixel RMS, x, start's name)."""
        best = None
        for name, l6_cam in starts(subset):
            x0 = np.r_[vec(l6_cam), np.concatenate([vec(B) for B in boards(subset, l6_cam)]),
                       [K[0, 0], K[1, 1], K[0, 2], K[1, 2], dist[0], dist[1]][:NI], np.zeros(NJ + NS)]
            r0 = residual(x0, subset, False)
            sol = least_squares(lambda x: residual(x, subset), x0, loss="huber", f_scale=2.0)
            rms = float(np.sqrt((residual(sol.x, subset, False) ** 2).mean() * 2))
            if verbose:
                print(f"  start {name:10s}: px RMS {np.sqrt((r0 ** 2).mean() * 2):7.2f} -> fitted {rms:.2f}")
            if best is None or rms < best[0]:
                best = (rms, sol.x, name)
        return best

    # placements: the first folder is placement 0; the rest join the placement whose board they see within
    # SAME_PLACE (with the first folder's fit as the hand-eye), else start a new one
    for p in poses:
        p["place"] = 0
    first = [p for p in poses if p["first"]]
    _, x1, _ = solve(first, verbose=False)
    l6_cam1, origins = mat(x1[:6]), [mat(x1[6:12])[:3, 3]]
    for p in poses:
        if p["first"]:
            continue
        o = (p["base_l6"] @ l6_cam1 @ p["cam_board"])[:3, 3]
        dists = [np.linalg.norm(o - c) for c in origins]
        if min(dists) < SAME_PLACE:
            p["place"] = int(np.argmin(dists))
        else:
            p["place"] = len(origins)
            origins.append(o)
    NP = len(origins)
    for k in range(NP):
        print(f"placement {k}: " + ", ".join(p["name"] for p in poses if p["place"] == k))

    if a.loo:                                                     # each pose predicted from a fit to the others
        held = []
        for i, p in enumerate(poses):
            rest = poses[:i] + poses[i + 1:]
            if not any(q["place"] == p["place"] for q in rest):
                held.append(np.nan)
                continue
            _, xi, _ = solve(rest, verbose=False)
            held.append(float(np.sqrt((residual(xi, [p], False) ** 2).mean() * 2)))
        print(f"held-out px RMS per pose: " + " ".join(f"{p['name'].split('/', 1)[0][0]}{p['name'][-2:]}:{v:.1f}" for p, v in zip(poses, held))
              + f"; median {np.nanmedian(held):.1f}, RMS {np.sqrt(np.nanmean(np.square(held))):.1f}")
    best = solve(poses)
    rms, x, start = best
    l6_cam = mat(x[:6])
    base_boards = [mat(x[6 + 6 * k:12 + 6 * k]) for k in range(NP)]
    if NI:
        Kf, df = cam_model(x)
        print(f"fitted intrinsics fx {Kf[0, 0]:.1f} fy {Kf[1, 1]:.1f} cx {Kf[0, 2]:.1f} cy {Kf[1, 2]:.1f} k1 {df[0]:.4f} k2 {df[1]:.4f} "
              f"(factory {K[0, 0]:.1f} {K[1, 1]:.1f} {K[0, 2]:.1f} {K[1, 2]:.1f} {dist[0]:.4f} {dist[1]:.4f})")
        K, dist = Kf, df
    if NJ:
        print(f"fitted joint offsets J2-J5 deg {joint_offsets(x)[1:5].round(2)}")
    gain = x[6 + 6 * NP + NI + NJ:6 + 6 * NP + NI + NJ + NS]
    if NS:
        worst = max(poses, key=lambda p: np.abs(sag(x, p)).max())
        print(f"fitted sag J2, J3 deg per N m {gain.round(3)}; largest at {worst['name']}: {sag(x, worst)[1:3].round(2)} deg "
              f"(gravity torque {worst['tau'][1:3].round(2)} N m)")
    per = np.sqrt((residual(x, poses, False).reshape(-1, 2) ** 2).sum(1))
    off, k = 0, []
    for p in poses:
        e = per[off:off + len(p["uv"])]
        off += len(p["uv"])
        k.append(float(np.sqrt((e ** 2).mean())))
    print(f"camera in link6: position mm {(l6_cam[:3, 3] * 1e3).round(1)}, rotation (xyz deg) "
          f"{Rot.from_matrix(l6_cam[:3, :3]).as_euler('xyz', degrees=True).round(1)}")
    print(f"  optical axis in link6 {l6_cam[:3, 2].round(3)}, image right {l6_cam[:3, 0].round(3)}, image down {l6_cam[:3, 1].round(3)}")
    for j, B in enumerate(base_boards):
        print(f"board {j} in base_link: position mm {(B[:3, 3] * 1e3).round(1)}, normal {B[:3, 2].round(3)}")
    print(f"pixel RMS {rms:.2f}; per pose " + " ".join(f"{v:.1f}" for v in k))
    out = {"l6_cam": l6_cam.round(6).tolist(), "base_board": base_boards[0].round(6).tolist(),
           "base_boards": [B.round(6).tolist() for B in base_boards], "px_rms": rms,
           "per_pose_px": dict(zip([p["name"] for p in poses], np.round(k, 2).tolist())), "start": start,
           "placement": {p["name"]: p["place"] for p in poses}, "dirs": [os.path.abspath(f) for f in a.dirs],
           "joint_offsets_deg": joint_offsets(x).round(3).tolist(), "sag_deg_per_Nm_J2_J3": gain.round(4).tolist(),
           "K": K.tolist(), "dist": dist.tolist(), "image": [W, H], "turned_180": True,
           "fk_minus_end_pose_mm": {"base_mean": dif_b.mean(0).round(2).tolist(), "link6_mean": dif_6.mean(0).round(2).tolist()}}
    name = ("handeye" + ("_all" if len(a.dirs) > 1 else "") + ("_fitK" if NI else "") + ("_fitJ" if NJ else "")
            + ("_sag" if NS else "") + ".json")
    json.dump(out, open(os.path.join(a.dirs[0], name), "w"), indent=1)
    print("wrote", os.path.join(a.dirs[0], name))


if __name__ == "__main__":
    main()
