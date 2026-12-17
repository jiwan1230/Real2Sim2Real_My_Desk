"""Register frames that the first COLMAP run left out (or barely attached).

Targets are unregistered images plus registered ones with fewer than
--min-obs observed 3D points. Each target is matched against every other
image, then incremental mapping resumes from the existing model.

    python register_missing.py FRAMES_DIR COLMAP_DIR MODEL_IN MODEL_OUT
"""
import argparse
import time
from pathlib import Path

import pycolmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=Path)
    ap.add_argument("colmap", type=Path, help="folder with database.db")
    ap.add_argument("model_in", type=Path)
    ap.add_argument("model_out", type=Path)
    ap.add_argument("--min-obs", type=int, default=100)
    ap.add_argument("--relaxed", action="store_true",
                    help="register with fewer pose inliers, falling back to 2D-2D (structure-less) registration")
    args = ap.parse_args()
    db = args.colmap / "database.db"

    names = sorted(p.relative_to(args.frames).as_posix() for p in args.frames.glob("*/*.jpg"))
    rec = pycolmap.Reconstruction(args.model_in)
    obs = {img.name: sum(p.has_point3D() for p in img.points2D) for img in rec.images.values()}
    targets = [n for n in names if obs.get(n, 0) < args.min_obs]
    print(f"targets ({len(targets)}): {[(n, obs.get(n, 0)) for n in targets]}", flush=True)

    t = time.time()
    pairs = sorted({tuple(sorted((a, b))) for a in targets for b in names if a != b})
    pair_file = args.colmap / f"pairs_{args.model_out.name}.txt"
    pair_file.write_text("".join(f"{a} {b}\n" for a, b in pairs))
    pairing = pycolmap.ImportedPairingOptions()
    pairing.match_list_path = str(pair_file)
    pycolmap.match_image_pairs(db, pairing_options=pairing)  # pairs already in the database are skipped
    print(f"match: {len(pairs)} pairs in {time.time() - t:.0f} s", flush=True)

    t = time.time()
    args.model_out.mkdir(parents=True, exist_ok=True)
    opts = pycolmap.IncrementalPipelineOptions()
    if args.relaxed:
        opts.min_num_matches = 10
        opts.mapper.abs_pose_min_num_inliers = 15
        opts.mapper.abs_pose_min_inlier_ratio = 0.15
        opts.structure_less_registration_fallback = True
    recs = pycolmap.incremental_mapping(db, args.frames, args.model_out, options=opts, input_path=args.model_in)
    print(f"map: {time.time() - t:.0f} s, {len(recs)} model(s)", flush=True)
    for idx, r in recs.items():
        new_obs = {img.name: sum(p.has_point3D() for p in img.points2D) for img in r.images.values()}
        print(f"model {idx}: registered {r.num_reg_images()}/{len(names)}, points {r.num_points3D()}, "
              f"mean reproj {r.compute_mean_reprojection_error():.3f} px", flush=True)
        print("targets now:", [(n, new_obs.get(n, 0)) for n in targets], flush=True)


if __name__ == "__main__":
    main()
