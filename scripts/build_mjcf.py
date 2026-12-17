"""Build the MuJoCo desk scene from scene JSON (desk frame, metres).

Each object is a body made of primitive parts in the object's frame:
    {"name": "tumbler", "class": "free", "pos": [x, y, z], "yaw_deg": 0, "mass": 0.35,
     "rgba": [...], "parts": [{"type": "cylinder", "size": [r, half_h], "pos": [0, 0, half_h]}],
     "later": "what replaces it in a later engine"}
Classes:
    free        rigid body with a free joint (pick-and-place targets)
    static      fixed, collides (desk, partitions, monitors)
    hanging     fixed for now (headphones, AirPods case); later a joint or contact on the hook
    deformable  fixed for now (cloth, paper, sticky notes); later cloth or rods in Newton
    visual      fixed, no collision (cables, background)
    hinge       body on a hinge joint, e.g. the laptop lid: needs "hinge": {"pos", "axis", "range_deg"}
Part "size" follows MuJoCo: box half extents, cylinder/capsule [radius, half length].
A part with "collide": false is drawn but takes no contacts.
Cameras named after a COLMAP image get that image's pose and field of view, for
render-vs-photo checks.

    python build_mjcf.py sim/scene_v1.json sim/desk_v1.xml --model recon/colmap/sparse_desk
"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

PIPER = "third_party/mujoco_menagerie/agilex_piper/piper.xml"
CLASS_STYLE = {  # contype/conaffinity, group (MuJoCo viewer toggles)
    "free": (1, 1, 1), "static": (1, 1, 0), "hanging": (1, 1, 0), "deformable": (1, 1, 0),
    "visual": (0, 0, 2), "hinge": (1, 1, 1),
}


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def part_volume(p):
    s = list(p["size"])
    if "fromto" in p:  # capsule/cylinder between two points: size is [radius]
        a, b = np.array(p["fromto"][:3]), np.array(p["fromto"][3:])
        s = [s[0], np.linalg.norm(b - a) / 2]
    if p["type"] == "box":
        return 8 * s[0] * s[1] * s[2]
    if p["type"] == "cylinder":
        return np.pi * s[0] ** 2 * 2 * s[1]
    if p["type"] == "capsule":
        return np.pi * s[0] ** 2 * (2 * s[1] + 4 / 3 * s[0])
    if p["type"] == "sphere":
        return 4 / 3 * np.pi * s[0] ** 3
    if p["type"] == "ellipsoid":
        return 4 / 3 * np.pi * s[0] * s[1] * s[2]
    raise ValueError(p["type"])


def geom_xml(obj, i, p, mass):
    con, aff, group = CLASS_STYLE[obj["class"]]
    if p.get("collide") is False:  # appearance only, e.g. the steel liner inside the tumbler
        con, aff = 0, 0
    attrs = {
        "name": f"{obj['name']}/{p.get('name', i)}", "type": p["type"], "size": fmt(p["size"]),
        "rgba": fmt(p.get("rgba", obj.get("rgba", [0.7, 0.7, 0.7, 1]))),
        "contype": con, "conaffinity": aff, "group": group,
    }
    if "fromto" in p:
        attrs["fromto"] = fmt(p["fromto"])
    else:
        attrs["pos"] = fmt(p.get("pos", [0, 0, 0]))
    if "euler_deg" in p:
        attrs["euler"] = fmt(np.radians(p["euler_deg"]))
    if "xyaxes" in p:
        attrs["xyaxes"] = fmt(p["xyaxes"])
    if mass is not None:
        attrs["mass"] = f"{mass:.6g}"
    if "friction" in obj:
        attrs["friction"] = fmt(obj["friction"])
    for key in ("solref", "solimp"):  # stiffer contacts for thin wire parts (hooks, rings)
        if key in obj:
            attrs[key] = fmt(obj[key])
    return "<geom " + " ".join(f"{k}={quoteattr(str(v))}" for k, v in attrs.items()) + "/>"


def body_xml(obj, ind="    "):
    moving = obj["class"] in ("free", "hinge")
    vols = [part_volume(p) for p in obj["parts"]]
    masses = [obj["mass"] * v / sum(vols) for v in vols] if moving else [None] * len(vols)
    lines = [f'{ind}<body name="{obj["name"]}" pos="{fmt(obj.get("pos", [0, 0, 0]))}" euler="0 0 {np.radians(obj.get("yaw_deg", 0)):.6g}">']
    if obj["class"] == "free":
        lines.append(f"{ind}  <freejoint/>")
    if obj["class"] == "hinge":
        h = obj["hinge"]
        rng = np.radians(h["range_deg"])
        lines.append(f'{ind}  <joint name="{obj["name"]}/hinge" type="hinge" pos="{fmt(h["pos"])}" axis="{fmt(h["axis"])}" '
                     f'range="{fmt(rng)}" damping="{h.get("damping", 0.5)}" frictionloss="{h.get("frictionloss", 0.2)}"/>')
    for i, (p, m) in enumerate(zip(obj["parts"], masses)):
        lines.append(ind + "  " + geom_xml(obj, i, p, m))
    for child in obj.get("children", []):
        lines += body_xml(child, ind + "  ")
    lines.append(f"{ind}</body>")
    return lines


def object_qpos(objs):
    q = []
    for o in objs:
        if o["class"] == "free":
            half = np.radians(o.get("yaw_deg", 0)) / 2
            q += list(o["pos"]) + [np.cos(half), 0, 0, np.sin(half)]
        elif o["class"] == "hinge":
            q.append(np.radians(o["hinge"].get("init_deg", 0)))
        q += object_qpos(o.get("children", []))
    return q


def camera_xml(cam, model_dir):
    import pycolmap
    rec = pycolmap.Reconstruction(model_dir)
    img = next(i for i in rec.images.values() if i.name == cam["image"])
    c = rec.cameras[img.camera_id]
    T = img.cam_from_world()
    R = T.rotation.matrix().T  # world_from_cam, COLMAP axes: x right, y down, z forward
    pos = -R @ T.translation
    xaxis, yaxis = R[:, 0], -R[:, 1]  # MuJoCo camera: x right, y up, looks along -z
    fovy = np.degrees(2 * np.arctan(c.height / 2 / c.params[0]))
    return (f'    <camera name="{cam["name"]}" pos="{fmt(pos)}" xyaxes="{fmt(xaxis)} {fmt(yaxis)}" '
            f'fovy="{fovy:.4g}"/>  <!-- {cam["image"]}, {c.width}x{c.height} -->')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", type=Path, help="desk-frame COLMAP model, for cameras")
    args = ap.parse_args()
    sc = json.loads(args.scene.read_text())

    out = ['<mujoco model="desk_v1">',
           f"  <!-- generated by scripts/build_mjcf.py from {args.scene.name}; desk frame, metres -->",
           '  <compiler angle="radian"/>  <!-- euler and joint ranges below are in radians -->',
           '  <option integrator="implicitfast" cone="elliptic" impratio="10" timestep="0.002"/>',
           '  <visual><global offwidth="3840" offheight="2160"/><quality shadowsize="4096"/></visual>',
           "  <asset>"]
    robot = sc.get("robot")
    if robot:
        out.append(f'    <model name="piper" file="{PIPER}"/>')
    out += ['    <texture name="sky" type="skybox" builtin="flat" rgb1="0.9 0.9 0.92" width="32" height="32"/>',
            "  </asset>",
            "  <worldbody>",
            '    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.7 0.7 0.7" castshadow="true"/>',
            '    <light pos="-1 -1 2" dir="0.4 0.4 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>']
    for cam in sc.get("cameras", []):
        out.append(camera_xml(cam, args.model))
    if robot:
        out.append(f'    <body name="piper_mount" pos="{fmt(robot["pos"])}" euler="0 0 {np.radians(robot["yaw_deg"]):.6g}">')
        out.append('      <attach model="piper" body="base_link" prefix="piper/"/>')
        out.append("    </body>")
    for obj in sc["objects"]:
        out += body_xml(obj)
    out.append("  </worldbody>")
    if robot:
        home = robot.get("home", [0, 1.57, -1.3485, 0, 0, 0, 0])  # 6 arm joints + gripper ctrl
        # qpos order: robot first (attached before the objects), then objects depth-first in file order
        qpos = list(home[:6]) + [0, 0]  # two finger slides
        out += ["  <keyframe>",
                f'    <key name="home" qpos="{fmt(qpos + object_qpos(sc["objects"]))}" ctrl="{fmt(home)}"/>',
                "  </keyframe>"]
    out.append("</mujoco>")
    args.out.write_text("\n".join(out) + "\n")
    print(f"wrote {args.out}: {len(sc['objects'])} objects")


if __name__ == "__main__":
    main()
