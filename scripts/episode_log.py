"""One robot episode as training data (Astra r2's table, at RoboShadow's 10 Hz policy rate for images), HDF5:

    /state   every physics step (1 kHz): time, arm qpos (6), gripper qpos (2), arm qvel (6), TCP pos + quat (wxyz),
             commands (6 joint targets + gripper), phase id; /state.attrs["phases"] names the ids
    /wrist_rgb, /top_rgb   10 Hz, 640 x 360 JPEG (q 90) as variable-length bytes, with /image_time
    /top_depth             5 Hz, 320 x 180 uint16 mm, gzip, with /depth_time
    /teacher               10 Hz, privileged (never a policy input): ring centre + axis, key pose (pos + quat)
    attrs                  seed, task, camera intrinsics and rig, outcome and whatever close() is given (JSON)

The policy-side streams (images, robot state, commands) are what a learned policy may see; /teacher is for
labels and checks only. Images are rendered from the same camera_rig cameras the skill uses.
"""
import json

import cv2
import h5py
import mujoco
import numpy as np

import camera_rig
from hang_test import ring_frame

IMG, DEPTH = (640, 360), (320, 180)
IMG_HZ, DEPTH_HZ = 10, 5


class EpisodeLog:
    def __init__(self, views, m, path, meta):
        self.views, self.m, self.path, self.meta = views, m, path, meta
        self.state, self.phases, self.images, self.depth, self.teacher = [], [], [], [], []
        self.sid = m.site("tcp").id
        self.key = m.body("car_key").id

    def step(self, arm, q_ref, grip):
        m, d = self.m, arm.d
        if arm.phase not in self.phases:
            self.phases.append(arm.phase)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.site_xmat[self.sid])
        self.state.append(np.r_[d.time, d.qpos[:8], d.qvel[:6], d.site_xpos[self.sid], q, q_ref, grip, self.phases.index(arm.phase)])
        if d.time * IMG_HZ >= len(self.images):
            wrist, _, _ = self.views.render(d, "wrist")
            top, depth, _ = self.views.render(d, "top")
            jpg = lambda im: np.frombuffer(cv2.imencode(".jpg", cv2.resize(im, IMG, interpolation=cv2.INTER_AREA)[:, :, ::-1],
                                                        [cv2.IMWRITE_JPEG_QUALITY, 90])[1], np.uint8)
            self.images.append((d.time, jpg(wrist), jpg(top)))
            if d.time * DEPTH_HZ >= len(self.depth):
                z = cv2.resize(depth, DEPTH, interpolation=cv2.INTER_NEAREST)
                self.depth.append((d.time, np.clip(z * 1000, 0, 65535).astype(np.uint16)))
            c, n = ring_frame(m, d)
            self.teacher.append(np.r_[d.time, c, n, d.xpos[self.key], d.xquat[self.key]])

    def close(self, outcome):
        vlen = h5py.vlen_dtype(np.uint8)
        with h5py.File(self.path, "w") as f:
            s = f.create_dataset("state", data=np.array(self.state), compression="gzip")
            s.attrs["columns"] = ("time, qpos[0:6] arm, qpos[6:8] gripper, qvel[0:6], tcp_pos[3], tcp_quat_wxyz[4], "
                                  "cmd_q[6], cmd_grip, phase")
            s.attrs["phases"] = json.dumps(self.phases)
            f["image_time"] = np.array([t for t, _, _ in self.images])
            for i, name in ((1, "wrist_rgb"), (2, "top_rgb")):
                ds = f.create_dataset(name, (len(self.images),), dtype=vlen)
                for j, im in enumerate(self.images):
                    ds[j] = im[i]
            f["depth_time"] = np.array([t for t, _ in self.depth])
            f.create_dataset("top_depth", data=np.stack([z for _, z in self.depth]), compression="gzip", chunks=(1, *DEPTH[::-1]))
            t = f.create_dataset("teacher", data=np.array(self.teacher))
            t.attrs["columns"] = "time, ring_centre[3], ring_axis[3], key_pos[3], key_quat_wxyz[4]"
            f.attrs["meta"] = json.dumps({**self.meta, "outcome": outcome, "image_size": IMG, "depth_size": DEPTH,
                                          "image_hz": IMG_HZ, "depth_hz": DEPTH_HZ, "state_hz": round(1 / self.m.opt.timestep),
                                          "wrist_K_1280x720": camera_rig.WRIST_K, "top_K_1280x720": camera_rig.TOP_K,
                                          "flange_from_camera": np.asarray(camera_rig.FLANGE_FROM_CAMERA).tolist()})
