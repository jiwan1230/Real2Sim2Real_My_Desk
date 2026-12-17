"""Top-down orthographic views of a desk-frame point cloud: colour of the highest
point per cell and a height map, both with a 10 cm grid labelled in desk
coordinates. Used to find each object's position and footprint.

    python topdown.py POINTS OUT_PREFIX [--res 0.002] [--zmax 0.40]

POINTS is a COLMAP model folder (sparse, desk frame) or a PLY (dense fused.ply).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def read_ply(path):
    with open(path, "rb") as f:
        props, n, fmt = [], 0, None
        while (line := f.readline().decode().strip()) != "end_header":
            w = line.split()
            if w[0] == "format":
                fmt = w[1]
            elif w[:2] == ["element", "vertex"]:
                n = int(w[2])
            elif w[0] == "property":
                props.append((w[2], {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4"}[w[1]]))
        assert fmt == "binary_little_endian", fmt
        v = np.frombuffer(f.read(n * np.dtype(props).itemsize), dtype=np.dtype(props), count=n)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1)
    return xyz, rgb


def read_points(path):
    if path.suffix == ".ply":
        return read_ply(path)
    import pycolmap
    rec = pycolmap.Reconstruction(path)
    pts = list(rec.points3D.values())
    return np.array([p.xyz for p in pts]), np.array([p.color for p in pts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("points", type=Path)
    ap.add_argument("out", help="output prefix, writes _rgb.png and _height.png")
    ap.add_argument("--res", type=float, default=0.002, help="metres per pixel")
    ap.add_argument("--xlim", type=float, nargs=2, default=(-1.0, 1.0))
    ap.add_argument("--ylim", type=float, nargs=2, default=(-0.5, 0.9))
    ap.add_argument("--zmin", type=float, default=-0.02)
    ap.add_argument("--zmax", type=float, default=0.40, help="drop points above (monitors, partitions)")
    ap.add_argument("--grid", type=float, default=0.1, help="grid spacing in metres")
    args = ap.parse_args()

    xyz, rgb = read_points(args.points)
    (x0, x1), (y0, y1) = args.xlim, args.ylim
    keep = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1) \
        & (xyz[:, 2] > args.zmin) & (xyz[:, 2] < args.zmax)
    xyz, rgb = xyz[keep], rgb[keep]
    W, H = int((x1 - x0) / args.res), int((y1 - y0) / args.res)
    u = np.clip(((xyz[:, 0] - x0) / args.res).astype(int), 0, W - 1)
    v = np.clip(((y1 - xyz[:, 1]) / args.res).astype(int), 0, H - 1)  # image row 0 = far edge (+Y)
    order = np.argsort(xyz[:, 2])  # later (higher) points overwrite lower ones
    img = np.full((H, W, 3), 40, np.uint8)
    hgt = np.full((H, W), np.nan)
    img[v[order], u[order]] = rgb[order][:, ::-1]
    hgt[v[order], u[order]] = xyz[order, 2]
    print(f"{len(xyz)} points in view, {np.isfinite(hgt).mean() * 100:.0f}% of cells filled")

    norm = np.clip(np.nan_to_num(hgt, nan=0) / 0.15, 0, 1)
    hmap = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    hmap[~np.isfinite(hgt)] = 40
    for im, name in ((img, "rgb"), (hmap, "height")):
        im = im.copy()
        for gx in np.arange(np.ceil(x0 / args.grid) * args.grid, x1, args.grid):
            c = int((gx - x0) / args.res)
            cv2.line(im, (c, 0), (c, H - 1), (0, 255, 255) if abs(gx) < 1e-6 else (120, 120, 120), 1)
            cv2.putText(im, f"{gx:+.2f}", (c + 2, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        for gy in np.arange(np.ceil(y0 / args.grid) * args.grid, y1, args.grid):
            r = int((y1 - gy) / args.res)
            cv2.line(im, (0, r), (W - 1, r), (0, 255, 255) if abs(gy) < 1e-6 else (120, 120, 120), 1)
            cv2.putText(im, f"{gy:+.2f}", (2, r - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        if name == "height":
            cv2.putText(im, "height 0 to 15 cm (turbo)", (W - 230, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(f"{args.out}_{name}.png", im)


if __name__ == "__main__":
    main()
