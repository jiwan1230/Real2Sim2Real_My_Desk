"""Measure objects in a desk-frame point cloud inside hand-drawn regions.

For each region (x0 x1 y0 y1 and a z band), points inside give a min-area
rectangle (centre, long and short side, yaw of the long side), the height
(95th percentile of z) and the lowest z. Regions are loose boxes read off the
top-down images; the numbers come from the points.

    python measure_regions.py POINTS REGIONS_JSON OUT_JSON
REGIONS_JSON: {"keyboard": {"xy": [x0, x1, y0, y1], "z": [0.004, 0.3]}, ...}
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
    ap.add_argument("regions", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--trim", type=float, default=1.0, help="drop this percent of outer points before the rectangle")
    args = ap.parse_args()
    xyz, rgb = read_points(args.points)
    out = {}
    for name, r in json.loads(args.regions.read_text()).items():
        x0, x1, y0, y1 = r["xy"]
        z0, z1 = r.get("z", [0.004, 0.4])
        m = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1) & (xyz[:, 2] > z0) & (xyz[:, 2] < z1)
        P = xyz[m]
        if len(P) < 20:
            print(f"{name:18s} only {len(P)} points")
            continue
        z_top_all = np.percentile(P[:, 2], 95)
        # footprint from the upper part of the object: MVS smears object edges into low "halo" points
        P = P[P[:, 2] > z0 + r.get("top_frac", 0.5) * (z_top_all - z0)]
        # keep dense 2 mm cells only, then the largest connected blob (drops floaters)
        res_m = 0.002
        W, H = int((x1 - x0) / res_m) + 1, int((y1 - y0) / res_m) + 1
        u = ((P[:, 0] - x0) / res_m).astype(int)
        v = ((P[:, 1] - y0) / res_m).astype(int)
        count = np.zeros((H, W), np.int32)
        np.add.at(count, (v, u), 1)
        occ = count[count > 0]
        thr = max(r.get("min_pts", 2), int(np.percentile(occ, 25)) if r.get("adaptive", True) else 0)
        mask = (count >= thr).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) if n > 1 else 0
        sel = lab[v, u] == keep
        P = P[sel]
        Q = P
        (cx, cy), (w, h), ang = cv2.minAreaRect(Q[:, :2].astype(np.float32))
        if w < h:
            w, h, ang = h, w, ang + 90
        ang = (ang + 90) % 180 - 90
        Pall = xyz[m]
        res = {"centre": [round(float(cx), 4), round(float(cy), 4)], "long": round(float(w), 4), "short": round(float(h), 4),
               "yaw_deg": round(float(ang), 1), "z_top": round(float(z_top_all), 4),
               "z_max": round(float(np.percentile(Pall[:, 2], 99.5)), 4), "z_low": round(float(np.percentile(Pall[:, 2], 2)), 4),
               "n": int(len(P)), "rgb": np.median(rgb[m], 0).astype(int).tolist()}
        out[name] = res
        print(f"{name:18s} c=({res['centre'][0]:+.3f},{res['centre'][1]:+.3f}) {res['long']*100:5.1f} x {res['short']*100:5.1f} cm "
              f"yaw {res['yaw_deg']:+6.1f}  z {res['z_low']*100:5.1f}..{res['z_top']*100:5.1f} (max {res['z_max']*100:5.1f}) cm  n={res['n']} rgb={res['rgb']}")
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
