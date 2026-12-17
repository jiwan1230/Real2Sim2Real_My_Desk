"""Triangulate points picked by hand in several registered images (desk frame).

Picks are in pixels of the full-resolution frame. Prints each point and its
reprojection error per view, so bad picks stand out.

    python triangulate_picks.py MODEL PICKS_JSON
PICKS_JSON: {"point name": {"A/00001.jpg": [u, v], "B/03659.jpg": [u, v]}, ...}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap


def triangulate(views):
    A = []
    for cam, P, xy in views:
        x, y = cam.cam_from_img(np.asarray(xy, float))
        A += [x * P[2] - P[0], y * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("picks", type=Path)
    args = ap.parse_args()
    rec = pycolmap.Reconstruction(args.model)
    by = {i.name: i for i in rec.images.values()}
    out = {}
    for name, picks in json.loads(args.picks.read_text()).items():
        views = [(rec.cameras[by[n].camera_id], by[n].cam_from_world().matrix(), xy) for n, xy in picks.items()]
        X = triangulate(views)
        err = [float(np.linalg.norm(c.img_from_cam(P[:, :3] @ X + P[:, 3]) - np.asarray(xy))) for c, P, xy in views]
        out[name] = X.round(4).tolist()
        print(f"{name:28s} {X.round(3)}  reproj px {np.round(err, 1).tolist()}")
    return out


if __name__ == "__main__":
    main()
