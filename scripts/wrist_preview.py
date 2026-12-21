"""Live view of the real wrist D455's colour stream, turned 180 deg (the camera is mounted upside down), with the
sharpness (variance of the Laplacian) of the centre box. s saves the frame, q quits. Reads the camera over UVC (no
librealsense), so nothing else may hold the device.

    python3 wrist_preview.py --out ../real/wrist
"""
import argparse
import glob
import os
import subprocess
import time

import cv2

BOX = 0.3                                                         # centre box: this fraction of the width and height


def colour_device():
    """The RealSense node that offers YUYV (the colour stream), found from its format list alone: streaming the
    depth node, even briefly, turns the IR projector on and its dots then show in the colour image."""
    for dev in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[10:])):
        name = open(f"/sys/class/video4linux/{os.path.basename(dev)}/name").read()
        if "RealSense" not in name:
            continue
        fmts = subprocess.run(["ffmpeg", "-hide_banner", "-f", "v4l2", "-list_formats", "all", "-i", dev],
                              capture_output=True, text=True, timeout=10).stderr
        if "yuyv422" not in fmts:
            continue
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap
    raise SystemExit("no RealSense colour stream")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cap = colour_device()
    n = 0
    while True:
        ok, im = cap.read()
        if not ok:
            continue
        im = cv2.rotate(im, cv2.ROTATE_180)
        h, w = im.shape[:2]
        x0, y0, x1, y1 = int(w * (0.5 - BOX / 2)), int(h * (0.5 - BOX / 2)), int(w * (0.5 + BOX / 2)), int(h * (0.5 + BOX / 2))
        sharp = cv2.Laplacian(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        view = im.copy()
        cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 255), 2)
        for c, t in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(view, f"centre sharpness {sharp:.0f}   s: save   q: quit   saved {n}", (12, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, t, cv2.LINE_AA)
        cv2.imshow("wrist D455 (turned 180)", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("s"):
            path = os.path.join(a.out, time.strftime("wrist_%H%M%S") + f"_{n}.png")
            cv2.imwrite(path, im)
            n += 1
            print(f"saved {path} sharpness {sharp:.0f}", flush=True)
        elif k == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
