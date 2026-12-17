"""Detect the printed ChArUco board in every frame and save the corners as JSON.

Run with the system python3 (OpenCV 4.13, the version the board was made with).
OpenCV 4 puts pixel centers at integers; COLMAP puts them at +0.5, so 0.5 is
added to every corner before saving.

    python3 detect_charuco.py FRAMES_DIR BOARDS_JSON OUT_JSON [--board charuco_A4_7x5_35mm]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

BOARD = None


def make_board(spec, dictionary_name):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    square = (spec["measured_square_mm"] or spec["square_mm"]) / 1000
    marker = square * spec["marker_mm"] / spec["square_mm"]
    return cv2.aruco.CharucoBoard(tuple(spec["squares"]), square, marker, d, np.array(spec["ids"], dtype=np.int32))


def init(spec, dictionary_name):
    global BOARD
    BOARD = make_board(spec, dictionary_name)


def detect(args):
    frames, name = args
    img = cv2.imread(str(frames / name), cv2.IMREAD_GRAYSCALE)
    cc, ci, mc, mi = cv2.aruco.CharucoDetector(BOARD).detectBoard(img)
    if ci is None or len(ci) < 4:
        return name, None
    return name, {"ids": ci.ravel().tolist(), "xy": (cc.reshape(-1, 2) + 0.5).round(3).tolist(),
                  "markers": 0 if mi is None else len(mi)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=Path)
    ap.add_argument("boards", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--board", default="charuco_A4_7x5_35mm")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    meta = json.loads(args.boards.read_text())
    spec = next(b for b in meta["boards"] if b["name"] == args.board)
    names = sorted(p.relative_to(args.frames).as_posix() for p in args.frames.glob("*/*.jpg"))
    with Pool(args.workers, initializer=init, initargs=(spec, meta["dictionary"])) as pool:
        results = dict(pool.map(detect, [(args.frames, n) for n in names], chunksize=4))
    found = {k: v for k, v in results.items() if v}
    board = make_board(spec, meta["dictionary"])
    out = {"board": args.board, "dictionary": meta["dictionary"],
           "square_m": board.getSquareLength(), "marker_m": board.getMarkerLength(),
           "corners_board_m": board.getChessboardCorners().tolist(), "detections": found}
    args.out.write_text(json.dumps(out))
    n = [len(v["ids"]) for v in found.values()]
    print(f"{len(found)}/{len(names)} images with the board, corners per image median {int(np.median(n)) if n else 0}, "
          f"A {sum(k.startswith('A/') for k in found)}, B {sum(k.startswith('B/') for k in found)}")


if __name__ == "__main__":
    main()
