"""Settle test: start from the "home" keyframe, hold the robot at home, simulate,
and report how far every free or hinged body moved. Initial penetrations are
listed too (objects placed inside each other or inside the desk).

    python settle_test.py sim/desk_v1.xml [--seconds 2]
"""
import argparse

import mujoco
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--seconds", type=float, default=2.0)
    args = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    pen = []
    for c in d.contact[:d.ncon]:
        if c.dist < -0.002:
            pen.append((c.dist, m.geom(c.geom1).name, m.geom(c.geom2).name))
    print(f"initial contacts {d.ncon}, deeper than 2 mm: {len(pen)}")
    for dist, a, b in sorted(pen)[:15]:
        print(f"  {dist * 1000:6.1f} mm  {a} <-> {b}")
    movers = [b for b in range(m.nbody) if m.body_jntnum[b] > 0 and not m.body(b).name.startswith("piper/")]
    p0 = {b: d.xpos[b].copy() for b in movers}
    q0 = {b: d.xquat[b].copy() for b in movers}
    for _ in range(int(args.seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    print(f"after {args.seconds:.1f} s:")
    worst = []
    for b in movers:
        dp = np.linalg.norm(d.xpos[b] - p0[b])
        dq = 2 * np.degrees(np.arccos(min(1.0, abs(np.dot(d.xquat[b], q0[b])))))
        worst.append((dp, dq, m.body(b).name))
    for dp, dq, name in sorted(worst, reverse=True):
        print(f"  {name:16s} moved {dp * 1000:7.2f} mm, turned {dq:6.2f} deg")


if __name__ == "__main__":
    main()
