"""Dense MVS on a registered COLMAP model. Needs a CUDA build of pycolmap
(pycolmap-cuda12, used on airslab).

Undistort -> PatchMatch stereo (photometric + geometric) -> fusion -> Poisson mesh.

    CUDA_VISIBLE_DEVICES=1 python dense_mvs.py MODEL FRAMES WORKSPACE [--max-image-size 1600] [--every 2] [--src 12] [--iters 3]
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pycolmap


def centre_of(img):
    T = img.cam_from_world()
    return -T.rotation.matrix().T @ T.translation


def write_configs(ws, every, n_src, only=None, min_angle_deg=1.0):
    """Reference views = every n-th image of each video. Sources come from the same
    subset, ranked by shared sparse points, with at least min_angle_deg between the
    two rays at the shared points' centroid. (undistort_images with image_names would
    keep all images in the model, and __auto__ could then pick ones never undistorted.)"""
    rec = pycolmap.Reconstruction(ws / "sparse")
    by_name = {img.name: img for img in rec.images.values()}
    by_video = {}
    for name in sorted(by_name):
        by_video.setdefault(name.split("/")[0], []).append(name)
    names = [n for v in by_video.values() for n in v[::every]]
    if only:
        names = [n for n in names if re.search(only, n)]
    pts = {n: {p.point3D_id for p in by_name[n].points2D if p.has_point3D()} for n in names}
    ctr = {n: centre_of(by_name[n]) for n in names}
    sources = {}
    for a in names:
        cand = []
        for b in names:
            shared = pts[a] & pts[b]
            if b == a or len(shared) < 20:
                continue
            X = np.mean([rec.points3D[i].xyz for i in shared], axis=0)
            u, v = ctr[a] - X, ctr[b] - X
            ang = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
            if ang >= min_angle_deg:
                cand.append((len(shared), b))
        sources[a] = [b for _, b in sorted(cand, reverse=True)[:n_src]]
    # geometric consistency reads the sources' depth maps, so every source must be a reference too
    refs = [a for a in names if sources[a]]
    lines = []
    for a in refs:
        lines += [a, ", ".join(b for b in sources[a] if b in set(refs))]
    (ws / "stereo" / "patch-match.cfg").write_text("\n".join(lines) + "\n")
    (ws / "stereo" / "fusion.cfg").write_text("\n".join(lines[0::2]) + "\n")
    return len(lines) // 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("frames", type=Path)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--max-image-size", type=int, default=2000)
    ap.add_argument("--stages", default="undistort,stereo,fusion,mesh")
    ap.add_argument("--every", type=int, default=1, help="use every n-th registered image of each video")
    ap.add_argument("--src", type=int, default=12, help="source images per reference view")
    ap.add_argument("--iters", type=int, default=3, help="PatchMatch iterations (COLMAP default 5)")
    ap.add_argument("--only", help="regex on image names, e.g. 'B/03[1-5]' for a local close-up pass")
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    ws = args.workspace
    ws.mkdir(parents=True, exist_ok=True)

    if "undistort" in stages:
        t = time.time()
        uo = pycolmap.UndistortCameraOptions()
        uo.max_image_size = args.max_image_size
        pycolmap.undistort_images(ws, args.model, args.frames, undistort_options=uo)
        n = write_configs(ws, args.every, args.src, args.only)
        print(f"undistort: {time.time() - t:.0f} s, {n} reference views", flush=True)

    if "stereo" in stages:
        t = time.time()
        po = pycolmap.PatchMatchOptions()
        po.max_image_size = args.max_image_size
        po.gpu_index = "0"
        po.geom_consistency = True
        po.num_iterations = args.iters
        pycolmap.patch_match_stereo(ws, options=po)
        print(f"patch match: {time.time() - t:.0f} s", flush=True)

    if "fusion" in stages:
        t = time.time()
        fo = pycolmap.StereoFusionOptions()
        fo.max_image_size = args.max_image_size
        rec = pycolmap.stereo_fusion(ws / "fused.ply", ws, input_type="geometric", options=fo, output_type="PLY")
        print(f"fusion: {time.time() - t:.0f} s, {rec.num_points3D()} points", flush=True)

    if "mesh" in stages:
        t = time.time()
        pycolmap.poisson_meshing(ws / "fused.ply", ws / "meshed-poisson.ply")
        print(f"poisson: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
