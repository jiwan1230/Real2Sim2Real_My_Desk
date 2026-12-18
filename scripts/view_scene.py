"""Open the desk scene in the interactive MuJoCo viewer, starting from the
"home" keyframe (PiPER in its home pose, objects where they were measured).

    python view_scene.py [sim/desk_v1.xml]
    python view_scene.py --cameras [sim/desk_v1.xml]

Viewer: left drag rotates, right drag pans, scroll zooms, space pauses, [ and ]
step through the photo cameras (Esc for the free camera). Double-click a body,
then Ctrl + right drag pushes it. The Control panel on the right moves the
PiPER joints and gripper. Backspace resets to the model's zero pose, not the
keyframe: use Simulation > Key 0 > Load key to return to "home".

--cameras adds the RealSense D435i rig of camera_rig.py (wrist and top) and
runs the physics from this script: the wrist RGB, wrist depth (0.05-0.8 m) and
top RGB are drawn in the bottom-right corner and follow the arm as you move it.
[ and ] also reach the cameras "wrist" and "top" for a full-window view (the
window's aspect, not 16:9).
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")   # the camera images render off screen, beside the viewer's own window
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parents[1]
THUMB = (384, 216)                          # 16:9 like the 1280 x 720 cameras


def live_cameras(xml):
    import camera_rig

    spec = mujoco.MjSpec.from_file(str(xml))
    camera_rig.add_cameras(spec)
    m = spec.compile()
    camera_rig.set_near(m)
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    w, h = THUMB
    rgb = mujoco.Renderer(m, h, w)
    dep = mujoco.Renderer(m, h, w)
    dep.enable_depth_rendering()
    views = (("wrist RGB", "wrist", rgb), ("wrist depth", "wrist", dep), ("top RGB", "top", rgb))

    with mujoco.viewer.launch_passive(m, d) as v:
        start = time.time() - d.time
        while v.is_running():
            tick = time.time()
            sim = v._sim()                                   # the viewer's own pause (space)
            with v.lock():
                if sim is not None and not getattr(sim, "run", True):
                    start = time.time() - d.time
                elif time.time() - start - d.time > 0.2:     # fell behind (slow machine): drop the backlog
                    start = time.time() - d.time
                while d.time < time.time() - start:
                    mujoco.mj_step(m, d)
                ims = []
                for title, cam, r in views:
                    r.update_scene(d, camera=cam)
                    im = r.render()
                    ims.append(camera_rig.label(camera_rig.depth_image(im, 0.05, 0.8) if r is dep else im, title, THUMB))
            vp = v.viewport
            if vp is not None and vp.width >= w and vp.height >= 3 * h:
                x = vp.left + vp.width - w
                v.set_images([(mujoco.MjrRect(x, vp.bottom + (2 - i) * h, w, h), im) for i, im in enumerate(ims)])
            v.sync()
            time.sleep(max(0.0, 1 / 30 - (time.time() - tick)))
    rgb.close()
    dep.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", nargs="?", type=Path, default=ROOT / "sim/desk_v1.xml")
    ap.add_argument("--cameras", action="store_true", help="add the wrist and top D435i and show their images live")
    args = ap.parse_args()
    if args.cameras:
        live_cameras(args.xml)
        return
    m = mujoco.MjModel.from_xml_path(str(args.xml))
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.viewer.launch(m, d)


if __name__ == "__main__":
    main()
