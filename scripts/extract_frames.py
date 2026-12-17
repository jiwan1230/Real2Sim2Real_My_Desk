"""Pick the sharpest frame in each time window of a video, for COLMAP.

Sharpness is the variance of the Laplacian on a downscaled gray frame. Each
window of (video_fps / target_fps) frames keeps its sharpest frame as a JPEG,
and frames.csv records the frame index, time and sharpness of every pick.

    python3 extract_frames.py VIDEO OUT_DIR --fps 3
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def sharpness(frame, width=960):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = cv2.resize(gray, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fps", type=float, default=2.0, help="frames kept per second")
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    window = max(1, round(video_fps / args.fps))
    args.out.mkdir(parents=True, exist_ok=True)

    picks = []
    best = None  # (score, idx, frame) of the current window
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        score = sharpness(frame)
        if best is None or score > best[0]:
            best = (score, idx, frame)
        idx += 1
        if idx % window == 0:
            picks.append(best)
            name = f"{best[1]:05d}.jpg"
            cv2.imwrite(str(args.out / name), best[2], [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            best = None
    if best is not None and idx % window >= window // 2:  # keep a tail window only if it is at least half full
        picks.append(best)
        cv2.imwrite(str(args.out / f"{best[1]:05d}.jpg"), best[2], [cv2.IMWRITE_JPEG_QUALITY, args.quality])
    cap.release()

    with open(args.out / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "frame", "t_sec", "sharpness"])
        for score, i, _ in picks:
            w.writerow([f"{i:05d}.jpg", i, f"{i / video_fps:.3f}", f"{score:.1f}"])

    scores = np.array([p[0] for p in picks])
    low = scores < 0.35 * np.median(scores)
    print(f"{args.video.name}: {idx} frames at {video_fps:.2f} fps, window {window}, kept {len(picks)}, "
          f"sharpness median {np.median(scores):.1f} min {scores.min():.1f}, "
          f"below 35% of median: {low.sum()}")


if __name__ == "__main__":
    main()
