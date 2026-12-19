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
    hinge       body on a hinge joint, e.g. the laptop lid: needs "hinge": {"pos", "axis", "range_deg"},
                optional "damping", "frictionloss", "armature", "solimpfriction", "init_deg"
    ball        body on a ball joint, e.g. a tag on a key ring: "ball": {"pos"}, optional "damping", "armature"
Objects may carry "children" (bodies in the parent's frame, usually hinge or ball): MuJoCo skips
contacts between a body and its parent, so a ring threaded through a key's slot is a child.
Part "size" follows MuJoCo: box half extents, cylinder/capsule [radius, half length].
A "mesh" part gives "vertices" in the object frame instead of a size; MuJoCo uses their
convex hull for contact and inertia, and draws the hull too unless "faces" are given
(scanned shapes such as the mouse keep their concave look that way).
A part with "collide": false is drawn but takes no contacts; "group": 3 hides a part
(a collision-only volume). "friction", "condim", "solref" and "solimp" can be set per
object or per part (a part's value wins). Scene "physics" sets the timestep and the
contact defaults for every scene geom (the attached PiPER keeps its own).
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
    "visual": (0, 0, 2), "hinge": (1, 1, 1), "ball": (1, 1, 1),
}


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


_MESH_VOL = {}


def mesh_volume(verts):
    """Volume of the convex hull MuJoCo builds from the vertices (compile with density 1)."""
    key = tuple(map(tuple, np.round(verts, 7)))
    if key not in _MESH_VOL:
        import mujoco
        xml = (f'<mujoco><asset><mesh name="m" vertex="{fmt(np.ravel(verts))}"/></asset><worldbody><body>'
               '<freejoint/><geom type="mesh" mesh="m" density="1"/></body></worldbody></mujoco>')
        _MESH_VOL[key] = float(mujoco.MjModel.from_xml_string(xml).body_mass[1])
    return _MESH_VOL[key]


def mesh_parts(obj):
    """(asset name, part) for every mesh part of an object and its children."""
    out = [(f"{obj['name']}/{p.get('name', i)}", p) for i, p in enumerate(obj["parts"]) if p["type"] == "mesh"]
    for child in obj.get("children", []):
        out += mesh_parts(child)
    return out


def part_volume(p):
    if p["type"] == "mesh":
        return mesh_volume(p["vertices"])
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
    if p["type"] == "plane":  # static only (the floor)
        return 0.0
    if p["type"] == "ellipsoid":
        return 4 / 3 * np.pi * s[0] * s[1] * s[2]
    raise ValueError(p["type"])


def geom_xml(obj, i, p, mass):
    con, aff, group = CLASS_STYLE[obj["class"]]
    if p.get("collide") is False:  # appearance only, e.g. the steel liner inside the tumbler
        con, aff = 0, 0
    name = f"{obj['name']}/{p.get('name', i)}"
    attrs = {"name": name, "type": p["type"]}
    if p["type"] == "mesh":
        attrs["mesh"] = name  # vertices are in the object frame: MuJoCo sets the geom pose itself
    else:
        attrs["size"] = fmt(p["size"])
    attrs.update({"rgba": fmt(p.get("rgba", obj.get("rgba", [0.7, 0.7, 0.7, 1]))),
                  "contype": con, "conaffinity": aff, "group": p.get("group", group)})
    if "material" in p:  # textured parts (scene "materials"); rgba then tints the texture
        attrs["material"] = p["material"]
    if "fromto" in p:
        attrs["fromto"] = fmt(p["fromto"])
    elif p["type"] != "mesh":
        attrs["pos"] = fmt(p.get("pos", [0, 0, 0]))
    if "euler_deg" in p:
        attrs["euler"] = fmt(np.radians(p["euler_deg"]))
    if "xyaxes" in p:
        attrs["xyaxes"] = fmt(p["xyaxes"])
    if mass is not None:
        attrs["mass"] = f"{mass:.6g}"
    # MuJoCo takes the larger friction of the two geoms, so static surfaces carry a low
    # value and each object brings its own (rubber feet, PTFE mouse feet, paper, metal)
    for key in ("friction", "condim", "solref", "solimp"):  # solref/solimp: stiffer contacts for thin wires
        val = p.get(key, obj.get(key))
        if val is not None:
            attrs[key] = fmt(val) if isinstance(val, (list, tuple)) else str(val)
    return "<geom " + " ".join(f"{k}={quoteattr(str(v))}" for k, v in attrs.items()) + "/>"


def body_xml(obj, ind="    "):
    moving = obj["class"] in ("free", "hinge", "ball")
    vols = [part_volume(p) for p in obj["parts"]]
    masses = [obj["mass"] * v / sum(vols) for v in vols] if moving else [None] * len(vols)
    lines = [f'{ind}<body name="{obj["name"]}" pos="{fmt(obj.get("pos", [0, 0, 0]))}" euler="0 0 {np.radians(obj.get("yaw_deg", 0)):.6g}">']
    if obj["class"] == "free":
        lines.append(f"{ind}  <freejoint/>")
    if obj["class"] == "hinge":
        h = obj["hinge"]
        rng = np.radians(h["range_deg"])
        lines.append(f'{ind}  <joint name="{obj["name"]}/hinge" type="hinge" pos="{fmt(h["pos"])}" axis="{fmt(h["axis"])}" '
                     f'range="{fmt(rng)}" damping="{h.get("damping", 0.5)}" frictionloss="{h.get("frictionloss", 0.2)}"'
                     # MuJoCo's joint friction is a soft constraint that creeps under a steady load (a lid
                     # sinks ~0.4 deg/s by default); a harder solimpfriction and some armature hold it
                     f' armature="{h.get("armature", 0)}" solimpfriction="{fmt(h.get("solimpfriction", [0.9, 0.95, 0.001, 0.5, 2]))}"/>')
    if obj["class"] == "ball":
        b = obj["ball"]
        extra = ""
        if "frictionloss" in b:   # e.g. a split ring held in its slot by friction
            extra += f' frictionloss="{b["frictionloss"]}" solimpfriction="{fmt(b.get("solimpfriction", [0.9, 0.95, 0.001, 0.5, 2]))}"'
        if "range_deg" in b:      # ball range: the largest rotation angle from the reference
            extra += f' range="0 {np.radians(b["range_deg"]):.6g}"'
        lines.append(f'{ind}  <joint name="{obj["name"]}/ball" type="ball" pos="{fmt(b["pos"])}" damping="{b.get("damping", 0)}" '
                     f'armature="{b.get("armature", 0)}"{extra}/>')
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
        elif o["class"] == "ball":
            q += [1, 0, 0, 0]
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

    phys = sc.get("physics", {})
    out = ['<mujoco model="desk_v1">',
           f"  <!-- generated by scripts/build_mjcf.py from {args.scene.name}; desk frame, metres -->",
           '  <compiler angle="radian"/>  <!-- euler and joint ranges below are in radians -->',
           f'  <option integrator="implicitfast" cone="elliptic" impratio="10" timestep="{phys.get("timestep", 0.002)}"/>',
           '  <visual><global offwidth="3840" offheight="2160"/><quality shadowsize="4096"/></visual>']
    if "geom_default" in phys:  # e.g. stiffer contacts so thrown objects do not sink into the desk
        attrs = " ".join(f'{k}="{fmt(v) if isinstance(v, list) else v}"' for k, v in phys["geom_default"].items())
        out.append(f"  <default><geom {attrs}/></default>")
    out.append("  <asset>")
    robot = sc.get("robot")
    if robot:
        out.append(f'    <model name="piper" file="{PIPER}"/>')
    for mat in sc.get("materials", []):  # e.g. {"name", "texture": {texture attributes}, "texrepeat": [u, v]}
        tex = " ".join(f'{k}="{fmt(v) if isinstance(v, list) else v}"' for k, v in mat["texture"].items())
        out.append(f'    <texture name="{mat["name"]}" type="2d" {tex}/>')
        out.append(f'    <material name="{mat["name"]}" texture="{mat["name"]}" texrepeat="{fmt(mat.get("texrepeat", [1, 1]))}"/>')
    for obj in sc["objects"]:
        for name, p in mesh_parts(obj):
            # with "faces" the drawn shape may be concave (scanned mouse); contact and inertia use the hull
            faces = f' face="{" ".join(map(str, np.ravel(p["faces"])))}" inertia="convex"' if "faces" in p else ""
            out.append(f'    <mesh name="{name}" vertex="{fmt(np.ravel(p["vertices"]))}"{faces}/>')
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
    pairs = [pr for o in sc["objects"] for pr in o.get("pairs", [])]
    if pairs:  # contacts MuJoCo would skip (parent and child), e.g. a key ring lying across its fob
        out.append("  <contact>")
        out += [f'    <pair geom1="{a}" geom2="{b}" condim="3" friction="0.4 0.4 0.005 0.0001 0.0001" '
                f'solref="0.004 1" solimp="0.95 0.99 0.0005 0.5 2"/>' for a, b in pairs]
        out.append("  </contact>")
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
