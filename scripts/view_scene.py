"""Open the desk scene in the interactive MuJoCo viewer, starting from the
"home" keyframe (PiPER in its home pose, objects where they were measured).

    python view_scene.py [sim/desk_v1.xml]

Viewer: left drag rotates, right drag pans, scroll zooms, space pauses, [ and ]
step through the photo cameras (Esc for the free camera). Double-click a body,
then Ctrl + right drag pushes it. The Control panel on the right moves the
PiPER joints and gripper. Backspace resets to the model's zero pose, not the
keyframe: use Simulation > Key 0 > Load key to return to "home".
"""
import sys
from pathlib import Path

import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parents[1]


def main():
    xml = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sim/desk_v1.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.viewer.launch(m, d)


if __name__ == "__main__":
    main()
