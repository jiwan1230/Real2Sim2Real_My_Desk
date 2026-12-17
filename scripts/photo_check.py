"""Render the desk scene from the pose of any COLMAP frame and put it next to the photo,
cropped around a desk point: one row per frame, [photo | render | photo with the render's
edges in red]. For checking shapes after an edit without rebuilding cameras.

    MUJOCO_GL=egl python photo_check.py B/02853.jpg B/02913.jpg --at 0.03 0.30 0.02 --half 0.2 --out check.jpg
"""
import argparse
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--at", type=float, nargs=3, required=True, help="desk point to centre the crop on")
    ap.add_argument("--half", type=float, default=0.12, help="crop half size in metres at that point")
    ap.add_argument("--xml", type=Path, default=ROOT / "sim/desk_v1.xml")
    ap.add_argument("--model", type=Path, default=ROOT / "recon/colmap/sparse_desk_v3")
    ap.add_argument("--tile", type=int, default=480)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    spec = mujoco.MjSpec.from_file(str(args.xml))
    spec.worldbody.add_camera(name="probe", pos=[0, 0, 1])
    m = spec.compile()
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    cam_id = m.camera("probe").id
    W, H = 1920, 1080
    r = mujoco.Renderer(m, H, W)
    rec = pycolmap.Reconstruction(str(args.model))
    by_name = {i.name: i for i in rec.images.values()}
    p = np.array(args.at)
    rows = []
    for name in args.frames:
        img = by_name[name]
        cam = rec.cameras[img.camera_id]
        T = img.cam_from_world()
        Rw = T.rotation.matrix().T
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.stack([Rw[:, 0], -Rw[:, 1], -Rw[:, 2]], 1).flatten())
        m.cam_pos[cam_id], m.cam_quat[cam_id] = -Rw @ T.translation, q
        # MuJoCo renders a pinhole at the image centre; COLMAP's principal point is close to it
        m.cam_fovy[cam_id] = math.degrees(2 * math.atan(cam.height / 2 / cam.params[0]))
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam_id)
        px = r.render()[:, :, ::-1]
        photo = cv2.resize(cv2.imread(str(ROOT / "capture/frames" / name)), (W, H), interpolation=cv2.INTER_AREA)
        pc = T.rotation.matrix() @ p + T.translation
        s = W / cam.width
        u, v = cam.params[0] * pc[0] / pc[2] * s + W / 2, cam.params[0] * pc[1] / pc[2] * s + H / 2
        h = min(int(args.half / pc[2] * cam.params[0] * s), H // 2)
        x0, y0 = int(np.clip(u - h, 0, W - 2 * h)), int(np.clip(v - h, 0, H - 2 * h))
        crop = lambda a: cv2.resize(a[y0:y0 + 2 * h, x0:x0 + 2 * h], (args.tile, args.tile))
        a, b = crop(photo), crop(px)
        edges = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), 40, 120)
        c = a.copy()
        c[edges > 0] = (0, 0, 255)
        cv2.putText(a, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        rows.append(np.hstack([a, b, c]))
    r.close()
    cv2.imwrite(str(args.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(args.out)


if __name__ == "__main__":
    main()
