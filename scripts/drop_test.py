"""Drop and throw test: lift each free object, let it fall or throw it at the desk, and
report how deep it went into anything on the way and where it ended up. Catches soft or
thin contacts that let objects sink into the desk or into each other on impact.

Cases per object, all from the settled home state:
    drop   lifted 0.3 m with a random tilt, released at rest (hits at ~2.4 m/s)
    throw  lifted 0.15 m, thrown down and sideways at 4 m/s with spin (a hard viewer fling)
    pile   every object stacked in the air above one spot and dropped together (object on object)
Each object is raised until it starts clear of everything before it is let go.

    python drop_test.py [sim/desk_v1.xml] [--seed 0]
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ("carabiner", "key_ring", "airpods_case")  # hung on the hook shelf, not dropped


def free_bodies(m):
    out = []
    for b in range(m.nbody):
        j = m.body_jntadr[b]
        if m.body_jntnum[b] == 1 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.body(b).name not in CHAIN:
            out.append(b)
    return out


def tilt(rng, max_deg):
    axis = rng.normal(size=3)
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, axis, np.radians(rng.uniform(0, max_deg)))
    return q


def place(m, d, b, dz, q_tilt, v=(0, 0, 0), w=(0, 0, 0), xy=None):
    j = m.body_jntadr[b]
    a, v_adr = m.jnt_qposadr[j], m.jnt_dofadr[j]
    if xy is not None:
        d.qpos[a:a + 2] = xy
    d.qpos[a + 2] += dz
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, q_tilt, d.qpos[a + 3:a + 7])
    d.qpos[a + 3:a + 7] = q
    d.qvel[v_adr:v_adr + 3] = v
    d.qvel[v_adr + 3:v_adr + 6] = w


def clear(m, d, b, step=0.01):
    """Raise a freshly placed body until it touches nothing (a tilted keyboard can start inside the riser)."""
    a = m.jnt_qposadr[m.body_jntadr[b]]
    for _ in range(100):
        mujoco.mj_forward(m, d)
        if all(c.dist >= 0 for c in d.contact[:d.ncon] if b in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])):
            return
        d.qpos[a + 2] += step


def depth_log(m, d, bodies, seconds):
    """Run and return per body: deepest contact while moving, deepest at the end, partner."""
    worst = {b: (0.0, "") for b in bodies}
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        for c in d.contact[:d.ncon]:
            for g, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                b = m.geom_bodyid[g]
                if b in worst and c.dist < worst[b][0]:
                    worst[b] = (c.dist, m.geom(other).name)
    final = {b: 0.0 for b in bodies}
    for c in d.contact[:d.ncon]:
        for g in (c.geom1, c.geom2):
            b = m.geom_bodyid[g]
            if b in final:
                final[b] = min(final[b], c.dist)
    return worst, final


def run(m, seed=0, verbose=True):
    """All three cases on a compiled model; returns (worst depth while falling, bodies stuck at the end)."""
    say = print if verbose else (lambda *a, **k: None)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_step(m, d, int(1.0 / m.opt.timestep))
    start = mujoco.MjData(m)
    mujoco.mj_copyData(start, m, d)
    rng = np.random.default_rng(seed)
    bodies = free_bodies(m)
    say(f"{'body':14s} {'drop: worst mm':>23s} {'end mm':>7s} {'throw: worst mm':>23s} {'end mm':>7s}  end z mm")
    bad, deepest = [], 0.0
    for b in bodies:
        row = []
        for case in ("drop", "throw"):
            mujoco.mj_copyData(d, m, start)
            if case == "drop":
                place(m, d, b, 0.3, tilt(rng, 60))
            else:
                th = rng.uniform(0, 2 * np.pi)
                place(m, d, b, 0.15, tilt(rng, 90), v=(1.5 * np.cos(th), 1.5 * np.sin(th), -3.7), w=rng.normal(0, 15, 3))
            clear(m, d, b)
            worst, final = depth_log(m, d, [b], 2.0)
            row += [worst[b], final[b]]
            deepest = min(deepest, worst[b][0])
            if final[b] < -0.002:
                bad.append((case, m.body(b).name, final[b], worst[b][1]))
        z = d.xpos[b][2] * 1000
        (wd, wp), fd, (tw, tp), ft = row
        say(f"{m.body(b).name:14s} {wd * 1000:8.1f} {wp[:14]:>14s} {fd * 1000:7.1f} {tw * 1000:8.1f} {tp[:14]:>14s} {ft * 1000:7.1f}  {z:7.1f}")
    # pile: every object over the wrist rest's left half, each raised until it clears the ones below
    mujoco.mj_copyData(d, m, start)
    spot = np.array([0.0, 0.12])
    for b in bodies:
        a = m.jnt_qposadr[m.body_jntadr[b]]
        place(m, d, b, 0.15 - d.qpos[a + 2], tilt(rng, 90), xy=spot + rng.uniform(-0.04, 0.04, 2))
        clear(m, d, b)
    worst, final = depth_log(m, d, bodies, 3.0)
    say("pile (all objects dropped on one spot):")
    for b in sorted(bodies, key=lambda b: worst[b][0])[:5]:
        say(f"  {m.body(b).name:14s} worst {worst[b][0] * 1000:6.1f} mm vs {worst[b][1]:20s} end {final[b] * 1000:6.1f} mm")
    bad += [("pile", m.body(b).name, final[b], "") for b in bodies if final[b] < -0.002]
    deepest = min(deepest, min(w[0] for w in worst.values()))
    say(f"deepest while falling {deepest * 1000:.1f} mm; stuck deeper than 2 mm at the end: {len(bad)}")
    for case, name, dist, partner in bad:
        say(f"  {case:5s} {name:14s} {dist * 1000:6.1f} mm {partner}")
    return deepest, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", nargs="?", default=str(ROOT / "sim/desk_v1.xml"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(mujoco.MjModel.from_xml_path(args.xml), args.seed)


if __name__ == "__main__":
    main()
