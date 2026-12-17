"""Turn a patch of a dense desk-frame cloud into a closed mesh for the scene: a height map
of the object's top surface (robust height per cell, smoothed), cut to the object's blob,
closed with side walls and a flat bottom at its resting height. For black-on-black objects
(the mouse on its pad) the depth separates what the colour cannot; for a thin cloth lying flat
on the desk (--blue) the colour separates what the depth cannot.

    python scan_mesh.py CLOUD.ply OUT.json --box x0 x1 y0 y1 --base 0.004 --above 0.006 --seed 0.33 0.21 [--cut ...]
    python scan_mesh.py CLOUD.ply OUT.json --box 0.12 0.36 -0.22 0 --base 0 --blue 6 --seed 0.21 -0.07 --zmax 0.08 --sigma 1 --smooth-edge 6

OUT.json: {"origin": [x, y, z], "vertices": [...], "faces": [...], "height_mm": ..., ...}, vertices
relative to origin (the footprint centre at the base height). The mesh's faces give the shape
that is drawn; MuJoCo collides with its convex hull.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from topdown import read_ply


def height_map(P, box, res, pct=75, min_pts=3):
    x0, x1, y0, y1 = box
    W, H = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    u = ((P[:, 0] - x0) / res).astype(int)
    v = ((P[:, 1] - y0) / res).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx, z = v[ok] * W + u[ok], P[ok, 2]
    order = np.argsort(idx)
    idx, z = idx[order], z[order]
    cuts = np.flatnonzero(np.diff(idx)) + 1
    hm = np.full(H * W, np.nan)
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(idx)]):
        if b - a >= min_pts:
            hm[idx[a]] = np.percentile(z[a:b], pct)
    return hm.reshape(H, W)  # row = y index (y0 at row 0), col = x index


def fill_smooth(hm, sigma_px):
    """Fill small holes from neighbours and smooth, ignoring empty cells."""
    ok = np.isfinite(hm).astype(np.float32)
    val = np.nan_to_num(hm).astype(np.float32)
    k = int(3 * sigma_px) * 2 + 1
    num = cv2.GaussianBlur(val * ok, (k, k), sigma_px)
    den = cv2.GaussianBlur(ok, (k, k), sigma_px)
    out = np.where(den > 0.3, num / np.maximum(den, 1e-6), np.nan)
    return out


def closed_mesh(hm, mask, box, res, base, smooth_edge=0):
    """Top surface over the masked cells, walls on the boundary, bottom at z = base. smooth_edge
    rounds the cell staircase of the outline (that many passes of moving each boundary vertex
    halfway to the mean of its boundary neighbours)."""
    x0, _, y0, _ = box
    H, W = mask.shape
    vid = -np.ones((H, W), int)
    verts = []
    for r in range(H):
        for c in range(W):
            if mask[r, c]:
                vid[r, c] = len(verts)
                verts.append([x0 + (c + 0.5) * res, y0 + (r + 0.5) * res, max(hm[r, c], base + 0.0005)])
    n = len(verts)
    verts += [[x, y, base] for x, y, _ in verts]  # bottom copies
    faces, edge_count = [], {}
    for r in range(H - 1):
        for c in range(W - 1):
            a, b, d, e = vid[r, c], vid[r, c + 1], vid[r + 1, c], vid[r + 1, c + 1]
            if min(a, b, d, e) < 0:
                continue
            for tri in ((a, b, e), (a, e, d)):  # counter-clockwise seen from above
                faces.append(tri)
                faces.append((tri[0] + n, tri[2] + n, tri[1] + n))
                for i in range(3):
                    key = (tri[i], tri[(i + 1) % 3])
                    edge_count[key] = edge_count.get(key, 0) + 1
    nb = {}
    for (i, j) in list(edge_count):
        if (j, i) not in edge_count:  # boundary edge of the top surface: wall down to the bottom
            faces += [(j, i, i + n), (j, i + n, j + n)]
            nb.setdefault(i, set()).add(j)
            nb.setdefault(j, set()).add(i)
    V = np.array(verts)
    for _ in range(smooth_edge):
        new = {i: 0.5 * V[i, :2] + 0.5 * V[list(js), :2].mean(0) for i, js in nb.items()}
        for i, xy in new.items():
            V[i, :2] = V[i + n, :2] = xy
    return V, np.array(faces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cloud", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--box", type=float, nargs=4, required=True, help="x0 x1 y0 y1 of the patch")
    ap.add_argument("--base", type=float, required=True, help="height the object rests on (pad top)")
    ap.add_argument("--above", type=float, default=0.006, help="cells higher than base + this belong to the object")
    ap.add_argument("--seed", type=float, nargs=2, required=True, help="a point on the object")
    ap.add_argument("--cut", type=float, nargs=4, action="append", default=[], help="x0 x1 y0 y1 to drop (a neighbour)")
    ap.add_argument("--res", type=float, default=0.002)
    ap.add_argument("--sigma", type=float, default=1.2, help="smoothing in cells")
    ap.add_argument("--zmax", type=float, default=0.12)
    ap.add_argument("--smooth-edge", type=int, default=0, help="passes rounding the outline's cell staircase")
    ap.add_argument("--blue", type=float, help="footprint from colour instead of height: cells whose median blue minus "
                                                  "red (0-255) is above this (the pale blue lens cloth on the white desk)")
    args = ap.parse_args()
    xyz, rgb = read_ply(args.cloud)
    x0, x1, y0, y1 = args.box
    m = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1) & (xyz[:, 2] < args.zmax)
    for cx0, cx1, cy0, cy1 in args.cut:
        m &= ~((xyz[:, 0] > cx0) & (xyz[:, 0] < cx1) & (xyz[:, 1] > cy0) & (xyz[:, 1] < cy1))
    hm = fill_smooth(height_map(xyz[m], args.box, args.res), args.sigma)
    if args.blue is not None:
        tint = height_map(np.c_[xyz[m, :2], rgb[m, 2].astype(float) - rgb[m, 0]], args.box, args.res, pct=50)
        high = (np.nan_to_num(tint, nan=-999) > args.blue).astype(np.uint8)
    else:
        high = (np.nan_to_num(hm, nan=-1) > args.base + args.above).astype(np.uint8)
    high = cv2.morphologyEx(high, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(high, connectivity=4)
    sr, sc = int((args.seed[1] - y0) / args.res), int((args.seed[0] - x0) / args.res)
    mask = lab == lab[sr, sc]
    assert lab[sr, sc] > 0, "seed is not on a raised cell"
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    mask &= np.isfinite(hm)
    V, F = closed_mesh(hm, mask, args.box, args.res, args.base, args.smooth_edge)
    rows, cols = np.nonzero(mask)
    xs, ys = x0 + (cols + 0.5) * args.res, y0 + (rows + 0.5) * args.res
    origin = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, args.base])
    out = {"origin": origin.round(4).tolist(), "vertices": (V - origin).round(4).tolist(), "faces": F.tolist(),
           "footprint_mm": [round((xs.max() - xs.min() + args.res) * 1000, 1), round((ys.max() - ys.min() + args.res) * 1000, 1)],
           "height_mm": round(float(np.nanmax(np.where(mask, hm, np.nan)) - args.base) * 1000, 1),
           "cells": int(mask.sum()), "source": str(args.cloud), "box": args.box, "base": args.base}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))
    print(f"{args.out}: {len(V)} vertices, {len(F)} faces, footprint {out['footprint_mm']} mm, "
          f"height {out['height_mm']} mm above base, origin {out['origin']}")


if __name__ == "__main__":
    main()
