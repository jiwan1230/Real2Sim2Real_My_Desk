"""Where the real PiPER stands in the sim's desk frame, from the wrist D455 and the A4 ChArUco board captured with
handeye_capture.py in two placements: flat on the desk, and taped upright on the right partition under the hook
shelf; plus the six hook tips that hook_locate.py triangulated from the same wall images (hook_tips.json).

- each image: the board in base_link = FK(q + joint offsets + sag) . link6 -> camera . PnP (the calibration); images
  grouped by the board's normal (flat: desk, upright: wall) and by position (a 3 cm jump is another placement), and
  each placement refined by one pixel fit of the board pose with the hand-eye fixed
- desk: the board's plane is the desk top (tilt and height); its narrow-margin page edge (12 mm above corner row 0)
  is the front edge when the board was laid flush with it (--edge)
- base_link in the desk frame of sim/desk_v1.xml: roll and pitch from the desk plane, height from the desk plane,
  yaw and x, y from the hook tips against the sim's hook ends (2D fit); without tips, yaw and the inward offset from
  the front edge (--edge) and x from the partition face. The partition board, the tips' height above the desk, their
  reach out of the partition and their pitch are checks of the sim's layout

    python scene_register.py ../real/scene/1221 [--handeye ../real/handeye/1221/handeye_all_fitJ.json] [--edge]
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

import handeye_solve as hs
import key_skill as ks
from hook_locate import camera

TOP_MARGIN, LEFT_MARGIN, PAGE = 0.012, 0.026, (0.297, 0.210)    # charuco/make_charuco.py: A4 landscape, board 245 x 175 mm
GRID = (0.245, 0.175)
SAME_PLACE = 0.03                                                 # board origins closer than this are one placement


def board_page(base_board):
    """The page's corners in base_link: narrow-margin edge first (left, right), then the far edge."""
    x0, x1, y0, y1 = -LEFT_MARGIN, PAGE[0] - LEFT_MARGIN, -TOP_MARGIN, PAGE[1] - TOP_MARGIN
    pts = np.array([[x0, y0, 0, 1], [x1, y0, 0, 1], [x0, y1, 0, 1], [x1, y1, 0, 1]])
    return (base_board @ pts.T).T[:, :3]


def sim_layout(m, d):
    """Desk top front edge (point, direction toward +x) and the right partition's inner face x, in the desk frame."""
    b = m.body("desk_top").id
    g = m.geom("desk_top/slab").id
    R = d.xmat[b].reshape(3, 3)
    e0 = d.xpos[b] + R @ [0, -m.geom_size[g][1], 0]
    e0[2] = 0
    p = m.geom("right_partition/0").id
    return e0, R[:, 0], d.geom_xpos[p][0] - m.geom_size[p][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--handeye", default=os.path.join(os.path.dirname(__file__), "../real/handeye/1221/handeye_all_fitJ.json"))
    ap.add_argument("--skip", default="")
    ap.add_argument("--edge", action="store_true", help="the desk board's narrow-margin edge lies on the front edge")
    a = ap.parse_args()
    he = json.load(open(a.handeye))
    K, dist = np.array(he["K"]), np.array(he["dist"])
    m = ks.load().m
    d = mujoco.MjData(m)
    skip = set(filter(None, a.skip.split(",")))

    views = []
    for f in sorted(glob.glob(os.path.join(a.dir, "pose_*.json"))):
        name = os.path.basename(f)[:-5]
        if name in skip:
            continue
        p = json.load(open(f))
        X, uv = hs.board_points(p["ids"]), np.array(p["xy"])
        ok, rv, tv = cv2.solvePnP(X, uv, K, dist, flags=cv2.SOLVEPNP_IPPE)
        ok, rv, tv = cv2.solvePnP(X, uv, K, dist, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        base_cam = camera(m, d, he, p["q_deg"])                    # joint offsets and sag as calibrated
        bb = base_cam @ hs.T(cv2.Rodrigues(rv)[0], tv)
        views.append(dict(name=name, X=X, uv=uv, base_cam=base_cam, bb=bb, kind="desk" if abs(bb[2, 2]) > 0.9 else
                          "wall" if abs(bb[2, 2]) < 0.3 else "other"))

    # placements: same kind, board origins within SAME_PLACE
    places = []
    for v in views:
        for pl in places:
            if pl["kind"] == v["kind"] and np.linalg.norm(pl["views"][0]["bb"][:3, 3] - v["bb"][:3, 3]) < SAME_PLACE:
                pl["views"].append(v)
                break
        else:
            places.append(dict(kind=v["kind"], views=[v]))

    def residual(x, vs):
        bb = hs.mat(x)
        out = []
        for v in vs:
            cb = np.linalg.inv(v["base_cam"]) @ bb
            out.append((cv2.projectPoints(v["X"], cv2.Rodrigues(cb[:3, :3])[0], cb[:3, 3], K, dist)[0].reshape(-1, 2) - v["uv"]).ravel())
        return np.concatenate(out)

    for pl in places:
        vs = pl["views"]
        x0 = hs.vec(vs[0]["bb"])
        sol = least_squares(lambda x: residual(x, vs), x0, loss="huber", f_scale=2.0)
        pl["bb"] = hs.mat(sol.x)
        r = residual(sol.x, vs).reshape(-1, 2)
        per, off = [], 0
        for v in vs:
            e = r[off:off + len(v["uv"])]
            off += len(v["uv"])
            per.append(float(np.sqrt((e ** 2).sum(1).mean())))
        spread = np.ptp(np.array([v["bb"][:3, 3] for v in vs]), axis=0) * 1e3
        print(f"{pl['kind']:5s} board, {len(vs)} images ({', '.join(v['name'][5:] for v in vs)}): px RMS per image "
              + " ".join(f"{e:.1f}" for e in per) + f"; per-image origins spread {spread.round(1)} mm")
        print(f"      origin mm {(pl['bb'][:3, 3] * 1e3).round(1)}, normal {pl['bb'][:3, 2].round(3)}, "
              f"x axis {pl['bb'][:3, 0].round(3)}, y axis {pl['bb'][:3, 1].round(3)}")

    places_out = [{"kind": pl["kind"], "images": [v["name"] for v in pl["views"]], "base_board": pl["bb"].round(6).tolist()}
                  for pl in places]
    tips_file = os.path.join(a.dir, "hook_tips.json")
    if not a.edge and not os.path.exists(tips_file):              # e.g. a re-capture for base_move.py
        json.dump({"handeye": os.path.abspath(a.handeye), "places": places_out},
                  open(os.path.join(a.dir, "base_in_desk.json"), "w"), indent=1)
        print("no hook_tips.json and no --edge: wrote the board placements only")
        return
    desk = [pl for pl in places if pl["kind"] == "desk"]
    wall = [pl for pl in places if pl["kind"] == "wall"]
    other = [v["name"] for pl in places if pl["kind"] == "other" for v in pl["views"]]
    if other:
        print("neither flat nor upright (ignored):", other)
    assert desk, "no image of the board flat on the desk"

    # desk plane in base_link (the first desk placement; others are checks)
    bd = desk[0]["bb"]
    page = board_page(bd)
    up = -bd[:3, 2]                                               # printed side up: board z points into the desk
    print(f"desk top {up @ bd[:3, 3] * 1e3:.1f} mm above base_link along its normal (page corners z "
          f"{(page[:, 2] * 1e3).round(1)}); tilt {np.degrees(np.arccos(up[2])):.2f} deg, toward "
          f"{(up[:2] / max(np.linalg.norm(up[:2]), 1e-9)).round(2)}")
    for i, pl in enumerate(desk[1:], 2):
        b2 = pl["bb"]
        print(f"  desk placement {i}: {(b2[:3, 3] - bd[:3, 3]) @ up * 1e3:+.1f} mm off the first's plane, normals "
              f"{np.degrees(np.arccos(np.clip(-b2[:3, 2] @ up, -1, 1))):.2f} deg apart")
    tilt = Rot.align_vectors([[0, 0, 1.0]], [up])[0].as_matrix()   # base_link turned so the desk normal is z

    e0s, eds, xw = sim_layout(m, d)
    if not a.edge:
        # yaw, x, y: the tips (desk-levelled base frame) onto the sim's hook ends, 2D least squares
        X = tilt @ np.array(json.load(open(tips_file))["tips_base_m"]).T
        S = np.array([d.geom_xpos[m.geom(f"hook_shelf/hook{i}_end").id] for i in range(1, len(X.T) + 1)]).T
        xc, sc = X[:2].mean(1, keepdims=True), S[:2].mean(1, keepdims=True)
        H = (X[:2] - xc) @ (S[:2] - sc).T
        th = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        R = Rz @ tilt                                             # desk <- base
        t = np.r_[(sc - Rz[:2, :2] @ xc).ravel(), -(R @ bd[:3, 3])[2]]
        Y = R @ np.array(json.load(open(tips_file))["tips_base_m"]).T + t[:, None]
        print("hook tips in the desk frame against the sim's hook ends, mm (x out of the partition, y along, z up):")
        for i in range(Y.shape[1]):
            print(f"  hook {i + 1}: real {(Y[:, i] * 1e3).round(1)} sim {(S[:, i] * 1e3).round(1)} off {((Y[:, i] - S[:, i]) * 1e3).round(1)}")
        print(f"  pitch real {np.linalg.norm(np.diff(Y, axis=1), axis=0).mean() * 1e3:.1f} mm, sim "
              f"{np.linalg.norm(np.diff(S, axis=1), axis=0).mean() * 1e3:.1f} mm; xy fit RMS "
              f"{np.sqrt(((Y[:2] - S[:2]) ** 2).sum(0).mean()) * 1e3:.1f} mm; height above the desk real "
              f"{Y[2].mean() * 1e3:.1f} mm, sim {S[2].mean() * 1e3:.1f} mm")
    else:
        # yaw and the inward offset from the front edge the board's narrow margin lay on, x from the partition
        edge0, edge_dir = page[0], page[1] - page[0]
        edge_dir -= up * (up @ edge_dir)
        edge_dir /= np.linalg.norm(edge_dir)
        if edge_dir[1] > 0:                                       # along the edge toward the robot's right (desk +x)
            edge_dir = -edge_dir
        Rb = np.c_[edge_dir, np.cross(up, edge_dir), up]           # desk-frame axes (edge, inward, up) in base_link
        Rs = np.c_[eds, np.cross([0, 0, 1.0], eds), [0, 0, 1.0]]   # the same axes in the desk frame (sim)
        R = Rs @ Rb.T
        n_in = np.cross([0, 0, 1.0], eds)
        A, b = [[0, 0, 1.0], n_in], [-(R @ edge0)[2], n_in @ (e0s - R @ edge0)]
        assert wall, "no partition board: x along the front edge is open"
        A.append([1.0, 0, 0])
        b.append(xw - (R @ wall[0]["bb"][:3, 3])[0])
        t = np.linalg.solve(np.array(A), np.array(b))
    if wall:
        bw = wall[0]["bb"]
        nw = R @ bw[:3, 2]                                        # board z points into the partition
        print(f"partition (wall board): face at desk x {(R @ bw[:3, 3] + t)[0] * 1e3:.1f} mm (sim {xw * 1e3:.1f}); normal off "
              f"{np.degrees(np.arctan2(nw[1], nw[0])):+.2f} deg in yaw, {np.degrees(np.arcsin(np.clip(nw[2], -1, 1))):+.2f} deg in tilt")
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    sim_base = d.xpos[m.body("piper/base_link").id]
    sim_yaw = np.degrees(np.arctan2(d.xmat[m.body("piper/base_link").id][3], d.xmat[m.body("piper/base_link").id][0]))
    print(f"base_link yaw in the desk frame {yaw:.2f} deg (sim {sim_yaw:.2f}); roll, pitch "
          f"{Rot.from_matrix(R).as_euler('xyz', degrees=True)[:2].round(2)} deg")
    print(f"base_link in the desk frame mm {(t * 1e3).round(1)} (sim {(sim_base * 1e3).round(1)}): "
          f"moved {((t - sim_base) * 1e3).round(1)} mm")
    out = {"handeye": os.path.abspath(a.handeye), "from": "front edge" if a.edge else "hook tips",
           "R_desk_base": R.round(6).tolist(), "base_in_desk_m": t.round(5).tolist(), "yaw_deg": round(float(yaw), 3),
           "desk_top_above_base_mm": round(float(up @ bd[:3, 3] * 1e3), 1),
           "places": places_out}
    json.dump(out, open(os.path.join(a.dir, "base_in_desk.json"), "w"), indent=1)
    print("wrote", os.path.join(a.dir, "base_in_desk.json"))


if __name__ == "__main__":
    main()
