"""desk_v1.xml with the hook shelf rebuilt from the dense cloud (recon/dense_hook/fused.ply, desk frame), written to
sim/desk_v1_hooks2.xml. Everything else is unchanged, except the AirPods chain on hook 3, moved with its hook.

What the cloud says (2026-12-22, fits in data/hook_model/):
  - the partition face behind the shelf is x = 0.6955 + 0.078 y (4.46 deg off the desk's y axis, rms 0.9 mm);
    v1 put the plate face at x = 0.665 on every hook, 13-23 mm too near the robot
  - hooks every 43.4 mm along that face (residuals <= 1.1 mm), centres 19.0 mm + k * 43.4 mm from y = 0
  - profile, fitted to hooks 1, 2, 4, 5, 6 with the bar height held at 6 mm (median residual 1.0 mm): the plate
    face 2.4 mm out of the partition, a level arm (top z 0.3371) to a bend 17.4 mm out, then 55 deg up for
    15.7 mm to a rounded end (centre 26.3 mm out of the plate, z 0.3470). v1: arm top 0.342, 50 deg, 19.1 mm,
    end 31.4 mm out at z 0.352: the same V depth (13 mm) but 5 mm higher and 5 mm further out
  - bar 3 mm across (cloud 3.1-3.7 mm with its noise); tray 41 mm deep from the partition, z 0.367-0.389

    python hook_shelf_v2.py            # -> ../sim/desk_v1_hooks2.xml
"""
import re
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "sim/desk_v1.xml", ROOT / "sim/desk_v1_hooks2.xml"
PIPER_ASSETS = "third_party/mujoco_menagerie/agilex_piper/assets"   # piper.xml's meshdir, from sim/

WALL_A, WALL_B = 0.6955, 0.0780                  # partition face: x = A + B y
PLATE_S = 0.0024                                 # plate face, out of the partition
L1, PITCH = -0.0190, -0.04338                    # hook k (1-6) centre along the face: L1 + (k - 1) PITCH
ARM_TOP, BAR_H, BAR_T = 0.3371, 0.006, 0.003     # arm top z, bar height, bar thickness (across)
ARM_L, TIP_DEG, TIP_L = 0.0174, 55.4, 0.0157     # plate face to the bend centre; tip angle up from level; bend to end
TRAY_S, TRAY_Z = (0.0024, 0.041), (0.367, 0.389)
PLATE_Z = (0.327, 0.367)
SHELF_L = (-0.2325, -0.0075)                     # the shelf's ends along the face

N = np.array([-1.0, WALL_B, 0.0]) / np.hypot(1.0, WALL_B)      # out of the wall, toward the robot
T = np.array([WALL_B, 1.0, 0.0]) / np.hypot(1.0, WALL_B)       # along the wall
O = np.array([WALL_A, 0.0, 0.0])
YAW = np.arctan2(-T[0], T[1])                    # the shelf frame: local y along the wall, local x into it


def at(s, l, z):
    """World point s out of the partition face, l along it, at height z."""
    return O + s * N + l * T + np.array([0.0, 0.0, z])


def quat(pitch=0.0, about_axis=False):
    """Orientation: the shelf's yaw, then a turn about the wall's direction (for the tip) or about the cylinder's
    axis being along the wall (about_axis)."""
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, [0.0, 0.0, YAW], "xyz")
    if about_axis:                               # cylinder axis (local z) along the wall direction T
        r = np.zeros(4)
        mujoco.mju_axisAngle2Quat(r, [1.0, 0.0, 0.0], np.pi / 2)
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q, r)
        return out
    if pitch:
        r = np.zeros(4)
        mujoco.mju_axisAngle2Quat(r, [0.0, 1.0, 0.0], pitch)
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q, r)
        return out
    return q


def hook_parts(k):
    """(name, type, size, pos, quat) of hook k: arm box, tip box, end and bend cylinders. The shelf's local x points
    into the wall (-N), so a tip rising toward the robot turns by +(90 - TIP_DEG) about local y."""
    l = L1 + (k - 1) * PITCH
    s0, za = PLATE_S, ARM_TOP - BAR_H / 2
    c0 = np.array([s0 + ARM_L, za])                                  # bend centre (s, z)
    u = np.array([np.cos(np.radians(TIP_DEG)), np.sin(np.radians(TIP_DEG))])
    e = c0 + TIP_L * u
    arm_s = (s0 - 0.0015 + c0[0]) / 2
    mid = (c0 + e) / 2
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    return [
        (f"hook{k}_base", box, [(c0[0] - s0 + 0.0015) / 2, BAR_T / 2, BAR_H / 2], at(arm_s, l, za), quat()),
        (f"hook{k}_tip", box, [BAR_H / 2, BAR_T / 2, TIP_L / 2], at(mid[0], l, mid[1]), quat(np.radians(90 - TIP_DEG) * -1)),
        (f"hook{k}_end", cyl, [BAR_H / 2, BAR_T / 2, 0], at(e[0], l, e[1]), quat(about_axis=True)),
        (f"hook{k}_bend", cyl, [BAR_H / 2, BAR_T / 2, 0], at(c0[0], l, c0[1]), quat(about_axis=True)),
    ]


def main():
    spec = mujoco.MjSpec.from_file(str(SRC))
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    shelf = spec.body("hook_shelf")
    geoms = {g.name: g for g in shelf.geoms}
    lc = (SHELF_L[0] + SHELF_L[1]) / 2
    half_l = (SHELF_L[1] - SHELF_L[0]) / 2
    for name, s_rng, z_rng in (("hook_shelf/tray", TRAY_S, TRAY_Z), ("hook_shelf/plate", (-0.004, PLATE_S), PLATE_Z)):
        g = geoms[name]
        g.size = [(s_rng[1] - s_rng[0]) / 2, half_l, (z_rng[1] - z_rng[0]) / 2]
        g.pos = at(sum(s_rng) / 2, lc, sum(z_rng) / 2)
        g.quat = quat()
    template = geoms["hook_shelf/hook1_end"]
    for k in range(1, 7):
        for name, typ, size, pos, q in hook_parts(k):
            full = f"hook_shelf/{name}"
            g = geoms.get(full)
            if g is None:                                            # the bend: a new geom like the end
                g = shelf.add_geom(name=full, rgba=template.rgba, friction=template.friction, solref=template.solref,
                                   solimp=template.solimp, contype=template.contype, conaffinity=template.conaffinity)
            g.type, g.size, g.pos, g.quat = typ, size, pos, q
            g.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    # the AirPods chain hangs on hook 3's arm near the plate: move it with that point
    old = np.array([0.665 - 0.0115, -0.102, 0.342])
    new = at(PLATE_S + 0.0115, L1 + 2 * PITCH, ARM_TOP)
    for b in ("carabiner", "key_ring", "airpods_case"):
        spec.body(b).pos = np.asarray(spec.body(b).pos) + (new - old)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    # to_xml() writes the attached PiPER's meshes by bare file name: point them at piper.xml's meshdir, from sim/
    xml = re.sub(r'(<mesh name="piper/[^"]*"[^>]*?file=")([^"/]+")', rf'\g<1>{PIPER_ASSETS}/\g<2>', spec.to_xml())
    DST.write_text(xml)
    for k in (1, 3, 6):
        e0 = d0.geom_xpos[m0.geom(f"hook_shelf/hook{k}_end").id]
        e1 = d.geom_xpos[m.geom(f"hook_shelf/hook{k}_end").id]
        print(f"hook {k} end: v1 {np.round(e0 * 1e3, 1)} -> v2 {np.round(e1 * 1e3, 1)} mm")
    print("AirPods chain moved by", np.round((new - old) * 1e3, 1), "mm;", DST)


if __name__ == "__main__":
    main()
