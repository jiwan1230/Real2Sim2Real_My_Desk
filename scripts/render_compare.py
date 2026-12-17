"""Render the MuJoCo scene from cameras named after COLMAP frames and lay the
render over the photo (left: 50/50 blend, right: render), for checking object
placement by eye.

    MUJOCO_GL=egl python render_compare.py sim/desk_v1.xml OUT_DIR [--width 1280]

Cameras come from the scene (build_mjcf.py adds one per entry in "cameras",
with the frame name in an XML comment); the photo is capture/frames/<frame>.
"""
import argparse
import re
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=1280)
    args = ap.parse_args()
    frames = dict(re.findall(r'<camera name="([^"]+)".*<!-- (\S+\.jpg)', args.xml.read_text()))
    m = mujoco.MjModel.from_xml_path(str(args.xml))
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    h = args.width * 9 // 16
    r = mujoco.Renderer(m, h, args.width)
    args.out.mkdir(parents=True, exist_ok=True)
    for cam, frame in frames.items():
        r.update_scene(d, camera=cam)
        px = r.render()[:, :, ::-1]
        photo = cv2.resize(cv2.imread(str(ROOT / "capture/frames" / frame)), (args.width, h))
        out = args.out / f"{cam}.jpg"
        cv2.imwrite(str(out), np.hstack([cv2.addWeighted(photo, 0.5, px, 0.5, 0), px]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out)
    r.close()


if __name__ == "__main__":
    main()
