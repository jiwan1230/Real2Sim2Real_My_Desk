"""The sim's hook geoms drawn over the real hook-check photos (wrist D455, hand-eye calibrated pose from each photo's
q_deg), each hook moved so its tip end sits on the tip measured in that run: shows where the sim's hook shape
differs from the real one (arm length, bend, tip angle, thickness).

    python hook_overlay.py ../real/pick/1221_1746 --out ../data/hook_model/overlay_1746.jpg
    python hook_overlay.py ../real/pick/1221_1746 --geoms hook_v2.json     # a candidate shape (hook_model.py)
"""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

import real_pick as rp


def geom_outline(m, d, g, n=24):
    """3-D polylines of a box's 12 edges or a cylinder's two rims and 4 sides, in world."""
    R, p, s = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        lines = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
        return [np.array([c[i], c[j]]) @ R.T + p for i, j in lines]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        a = np.linspace(0, 2 * np.pi, n + 1)
        rims = [np.c_[s[0] * np.cos(a), s[0] * np.sin(a), np.full(n + 1, z)] for z in (-s[1], s[1])]
        sides = [np.array([[s[0] * np.cos(t), s[0] * np.sin(t), -s[1]], [s[0] * np.cos(t), s[0] * np.sin(t), s[1]]])
                 for t in np.linspace(0, 2 * np.pi, 5)[:-1]]
        return [r @ R.T + p for r in rims + sides]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="")
    ap.add_argument("--crop", type=int, default=260)
    a = ap.parse_args()
    run = Path(a.run)
    P = rp.Planner()
    m, d = P.m, P.d
    check = json.load(open(run / "hook_check.json"))
    tiles = []
    for k, v in check.items():
        k = int(k)
        X = np.array(v["tip_desk_m"])
        shift = X - P.hooks[k][0]                                  # the planner's hook k onto this run's measured tip
        gs = [m.geom(f"hook_shelf/hook{k}_{p}").id for p in ("base", "tip", "end")]
        for name, uv in v["clicks"].items():
            img = cv2.imread(str(run / f"{name}.png"))
            q = P.model_q(json.load(open(run / f"{name}.json"))["q_deg"])
            cam = P.camera(q)
            P.set_q(q)
            for g in gs:
                for L in geom_outline(m, d, g):
                    px = P.project(cam, L + shift + (P.hooks[k][0] - d.geom_xpos[m.geom(f"hook_shelf/hook{k}_end").id]))
                    cv2.polylines(img, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], False, (0, 200, 0), 1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(uv).astype(int)), 4, (0, 0, 255), -1)
            u, w = int(uv[0]), int(uv[1])
            c = a.crop
            tile = img[max(0, w - c):w + c, max(0, u - int(1.3 * c)):u + int(1.3 * c)]
            tile = cv2.resize(tile, (int(2.6 * c), 2 * c))
            cv2.putText(tile, name, (8, 26), 0, 0.8, (0, 0, 255), 2)
            tiles.append(tile)
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    out = a.out or str(run / "hook_overlay.jpg")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out, grid)
    print(out, grid.shape)


if __name__ == "__main__":
    main()
