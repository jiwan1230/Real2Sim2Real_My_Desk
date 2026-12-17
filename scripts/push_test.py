"""Push objects in the desk scene and check that friction holds or lets go where it should.

Each case starts from the settled home state, pushes one body horizontally through its
centre of mass for `dur` seconds, lets it coast, and reports how far it moved and turned.
Forces are given as a multiple of mu * m * g (mu from the object's geoms against the
desk), so 0.7 should leave it in place and 1.5 should make it slide. Pens are pushed
across their axis: towards the clip the clip holds them, the other way they roll freely
until they meet the next pen.

    python push_test.py [sim/desk_v1.xml]
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = [  # body, force as a multiple of mu*m*g, push direction in the desk frame
    ("keyboard", 0.7, (0, 1, 0)), ("keyboard", 1.5, (0, 1, 0)),
    ("mouse", 0.7, (1, 0, 0)), ("mouse", 1.5, (1, 0, 0)),
    ("wrist_rest", 0.7, (0, -1, 0)), ("wrist_rest", 1.5, (0, -1, 0)),
    ("notebook", 0.7, (1, 0, 0)), ("notebook", 1.5, (1, 0, 0)),
    ("power_bank", 1.5, (0, -1, 0)), ("candy_red", 1.5, (1, 0, 0)),
    ("pen_gray", 0.5, (np.cos(np.radians(20)), np.sin(np.radians(20)), 0)),  # rolls into pen_blue
    ("pen_gray", 0.5, (-np.cos(np.radians(20)), -np.sin(np.radians(20)), 0)),  # clip holds it
    ("tumbler", 1.5, (-1, 0, 0)), ("blue_stick", 1.5, (1, 0, 0)),
]


def body_mu(m, b):
    return max(m.geom_friction[g, 0] for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g])


def main():
    xml = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sim/desk_v1.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_step(m, d, int(1.0 / m.opt.timestep))  # settle
    start = mujoco.MjData(m)
    mujoco.mj_copyData(start, m, d)
    g = -m.opt.gravity[2]
    print(f"{'body':12s} {'force':>14s} {'moved mm':>9s} {'turned deg':>10s}")
    for name, k, direction in CASES:
        mujoco.mj_copyData(d, m, start)
        b = m.body(name).id
        mass = m.body_subtreemass[b]
        F = k * body_mu(m, b) * mass * g
        p0, q0 = d.xpos[b].copy(), d.xquat[b].copy()
        dur = 0.4
        for i in range(int(1.5 / m.opt.timestep)):
            d.xfrc_applied[b, :3] = np.array(direction) * F if i * m.opt.timestep < dur else 0
            mujoco.mj_step(m, d)
        d.xfrc_applied[b] = 0
        moved = np.linalg.norm((d.xpos[b] - p0)[:2]) * 1000
        dq = np.zeros(3)
        mujoco.mju_subQuat(dq, d.xquat[b], q0)
        print(f"{name:12s} {k:4.1f} x mu m g = {F:5.2f} N {moved:9.1f} {np.degrees(np.linalg.norm(dq)):10.1f}")


if __name__ == "__main__":
    main()
