"""Add denser frames from given time windows of a video to an existing frame
folder and COLMAP database, to bridge blurred stretches that left frames
unregistered. Frames already in the folder are skipped. New images use the
folder's existing camera, so intrinsics stay shared.

    python add_frames.py VIDEO FRAMES_DIR/B DATABASE --camera-id 2 --windows 106-108.5 113.5-116 --fps 10

Then run register_missing.py, which matches every poorly attached image
(new ones included) against all others and resumes mapping.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import pycolmap

from extract_frames import sharpness


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("folder", type=Path, help="frame folder of this video, e.g. capture/frames/B")
    ap.add_argument("database", type=Path)
    ap.add_argument("--camera-id", type=int, required=True)
    ap.add_argument("--windows", nargs="+", required=True, help="start-end in seconds")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-image-size", type=int, default=2048)
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(video_fps / args.fps))
    spans = [tuple(round(float(x) * video_fps) for x in w.split("-")) for w in args.windows]
    existing = {int(p.stem) for p in args.folder.glob("*.jpg")}
    added, best, idx = [], None, 0
    while idx <= max(e for _, e in spans):
        if not any(s <= idx < e for s, e in spans):
            cap.grab()
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        score = sharpness(frame)
        if best is None or score > best[0]:
            best = (score, idx, frame)
        idx += 1
        if idx % step == 0 and best is not None:
            # keep the window's pick unless a frame already in the folder is within it
            if not any(abs(best[1] - e) < step for e in existing):
                cv2.imwrite(str(args.folder / f"{best[1]:05d}.jpg"), best[2], [cv2.IMWRITE_JPEG_QUALITY, 95])
                added.append((best[1], best[0]))
            best = None
    cap.release()
    with open(args.folder / "frames_added.csv", "a", newline="") as f:
        w = csv.writer(f)
        for i, s in added:
            w.writerow([f"{i:05d}.jpg", i, f"{i / video_fps:.3f}", f"{s:.1f}"])
    print(f"added {len(added)} frames: {[i for i, _ in added]}", flush=True)

    t = time.time()
    names = [f"{args.folder.name}/{i:05d}.jpg" for i, _ in added]
    reader = pycolmap.ImageReaderOptions()
    reader.existing_camera_id = args.camera_id
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = args.max_image_size
    pycolmap.extract_features(args.database, args.folder.parent, image_names=names,
                              camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                              extraction_options=extraction)
    print(f"features: {len(names)} images in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
