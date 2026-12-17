"""Sparse COLMAP reconstruction of the desk frames (CPU pycolmap, no vocab tree).

Each subfolder of the frames directory is one video and gets its own camera.
Image pairs are written to pairs.txt instead of using a vocabulary tree:
  - temporal neighbours inside each video (next 10 frames plus 16/32/64 ahead)
  - every 3rd frame of A against each other (A revisits the desk at 3 heights)
  - every 4th frame of B against each other
  - every 2nd frame of B against every 6th frame of A (ties the close-ups to the desk)

    python run_colmap.py FRAMES_DIR OUT_DIR [--stages features,match,map]
"""
import argparse
import itertools
import time
from pathlib import Path

import pycolmap

SEQ_OFFSETS = list(range(1, 11)) + [16, 32, 64]


def list_images(frames):
    folders = {}
    for d in sorted(p for p in frames.iterdir() if p.is_dir()):
        folders[d.name] = sorted(f"{d.name}/{f.name}" for f in d.glob("*.jpg"))
    return folders


def build_pairs(folders):
    pairs = set()

    def add(a, b):
        if a != b:
            pairs.add(tuple(sorted((a, b))))

    for names in folders.values():
        for i, a in enumerate(names):
            for k in SEQ_OFFSETS:
                if i + k < len(names):
                    add(a, names[i + k])
    A, B = folders.get("A", []), folders.get("B", [])
    for a, b in itertools.combinations(A[::3], 2):
        add(a, b)
    for a, b in itertools.combinations(B[::4], 2):
        add(a, b)
    for b in B[::2]:
        for a in A[::6]:
            add(a, b)
    return sorted(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--stages", default="features,match,map")
    ap.add_argument("--max-image-size", type=int, default=2048)
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    args.out.mkdir(parents=True, exist_ok=True)
    db = args.out / "database.db"
    folders = list_images(args.frames)
    names = [n for v in folders.values() for n in v]
    print({k: len(v) for k, v in folders.items()}, flush=True)

    if "features" in stages:
        t = time.time()
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "SIMPLE_RADIAL"
        reader.default_focal_length_factor = 0.75  # iPhone 1x video is about 70 deg wide
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.max_image_size = args.max_image_size
        pycolmap.extract_features(db, args.frames, image_names=names, camera_mode=pycolmap.CameraMode.PER_FOLDER,
                                  reader_options=reader, extraction_options=extraction)
        print(f"features: {len(names)} images in {time.time() - t:.0f} s", flush=True)

    if "match" in stages:
        t = time.time()
        pairs = build_pairs(folders)
        pair_file = args.out / "pairs.txt"
        pair_file.write_text("".join(f"{a} {b}\n" for a, b in pairs))
        print(f"pairs: {len(pairs)}", flush=True)
        pairing = pycolmap.ImportedPairingOptions()
        pairing.match_list_path = str(pair_file)
        pycolmap.match_image_pairs(db, pairing_options=pairing)
        print(f"match: {time.time() - t:.0f} s", flush=True)

    if "map" in stages:
        t = time.time()
        sparse = args.out / "sparse"
        sparse.mkdir(exist_ok=True)
        recs = pycolmap.incremental_mapping(db, args.frames, sparse)
        print(f"map: {time.time() - t:.0f} s, {len(recs)} model(s)", flush=True)
        for idx, rec in recs.items():
            per_cam = {}
            for img in rec.images.values():
                folder = img.name.split("/")[0]
                per_cam[folder] = per_cam.get(folder, 0) + 1
            print(f"model {idx}: registered {rec.num_reg_images()}/{len(names)} {per_cam}, "
                  f"points {rec.num_points3D()}, mean reproj {rec.compute_mean_reprojection_error():.3f} px", flush=True)
            for cam_id, cam in rec.cameras.items():
                print(f"  camera {cam_id}: {cam.model.name} {cam.width}x{cam.height} params {cam.params.round(4).tolist()}",
                      flush=True)


if __name__ == "__main__":
    main()
