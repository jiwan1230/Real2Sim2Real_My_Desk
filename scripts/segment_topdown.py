"""Find objects standing on the desk in a desk-frame point cloud: cells higher
than --zmin above the desk plane form blobs, and each blob gets a min-area
rectangle (centre, size, yaw) and a height. The annotated top-down image shows
blob ids so they can be named by hand.

    python segment_topdown.py POINTS OUT_PREFIX [--zmin 0.004] [--zmax 0.4]

Writes OUT_PREFIX_blobs.json and OUT_PREFIX_blobs.png.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from topdown import read_points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("points", type=Path)
    ap.add_argument("out")
    ap.add_argument("--res", type=float, default=0.002)
    ap.add_argument("--xlim", type=float, nargs=2, default=(-1.2, 0.7))
    ap.add_argument("--ylim", type=float, nargs=2, default=(-0.45, 0.75))
    ap.add_argument("--zmin", type=float, default=0.004, help="cells above this count as object")
    ap.add_argument("--zmax", type=float, default=0.40)
    ap.add_argument("--min-pts", type=int, default=2, help="points per cell to trust it")
    ap.add_argument("--close", type=int, default=5, help="closing kernel in cells")
    ap.add_argument("--min-area", type=float, default=4e-4, help="m^2")
    args = ap.parse_args()

    xyz, rgb = read_points(args.points)
    (x0, x1), (y0, y1) = args.xlim, args.ylim
    W, H = int((x1 - x0) / args.res), int((y1 - y0) / args.res)
    m = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1) & (xyz[:, 2] < args.zmax)
    xyz, rgb = xyz[m], rgb[m]
    u = np.clip(((xyz[:, 0] - x0) / args.res).astype(int), 0, W - 1)
    v = np.clip(((y1 - xyz[:, 1]) / args.res).astype(int), 0, H - 1)
    high = xyz[:, 2] > args.zmin
    count = np.zeros((H, W), np.int32)
    np.add.at(count, (v[high], u[high]), 1)
    mask = (count >= args.min_pts).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.close, args.close))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # colour image of the top surface for naming
    img = np.full((H, W, 3), 40, np.uint8)
    order = np.argsort(xyz[:, 2])
    img[v[order], u[order]] = rgb[order][:, ::-1]
    blobs = []
    pt_lab = lab[v, u]
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] * args.res ** 2
        if area < args.min_area:
            continue
        sel = (pt_lab == i) & high
        if sel.sum() < 10:
            continue
        P = xyz[sel]
        (cx, cy), (w, h), ang = cv2.minAreaRect(P[:, :2].astype(np.float32))
        if w < h:  # report the long side along the yaw direction
            w, h, ang = h, w, ang + 90
        blobs.append({
            "id": len(blobs), "centre_xy": [round(float(cx), 4), round(float(cy), 4)],
            "size_xy": [round(float(w), 4), round(float(h), 4)], "yaw_deg": round(float(ang) % 180, 1),
            "height": round(float(np.percentile(P[:, 2], 95)), 4), "area_m2": round(float(area), 5),
            "points": int(sel.sum()), "rgb": np.median(rgb[sel], 0).astype(int).tolist(),
        })
        box = cv2.boxPoints(((cx, cy), (w, h), ang))
        poly = np.stack([(box[:, 0] - x0) / args.res, (y1 - box[:, 1]) / args.res], 1).astype(np.int32)
        cv2.polylines(img, [poly], True, (0, 255, 0), 1)
        c = poly.mean(0).astype(int)
        cv2.putText(img, str(blobs[-1]["id"]), (c[0] - 6, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    for gx in np.arange(np.ceil(x0 * 10) / 10, x1, 0.1):
        cv2.putText(img, f"{gx:+.1f}", (int((gx - x0) / args.res) + 2, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for gy in np.arange(np.ceil(y0 * 10) / 10, y1, 0.1):
        cv2.putText(img, f"{gy:+.1f}", (2, int((y1 - gy) / args.res) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.imwrite(f"{args.out}_blobs.png", img)
    Path(f"{args.out}_blobs.json").write_text(json.dumps(blobs, indent=1))
    print(f"{len(blobs)} blobs")
    for b in blobs:
        print(b["id"], b["centre_xy"], b["size_xy"], b["yaw_deg"], b["height"], b["rgb"])


if __name__ == "__main__":
    main()
