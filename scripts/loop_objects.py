"""Loop objects for testing how far the car-key hanging skill generalises: the desk scene with the key's fob,
its ring, or both replaced. Body names stay car_key and car_key_ring, so every script runs unchanged and only
the object differs. VARIANTS are fixed, named objects across loop shape (circle, oval, D-ring, a carabiner-like
stadium; size, wire), body (the key's fob, box, lying cylinder, flat disc, light tag; mass), how the loop hangs
(ball joint at the slot, or rigid) and the loop's plane (as the key's ring, or flat in the body's plane).

path(name) writes sim/loop_variants/<name>.xml once and returns it. key_skill.load() uses it when the
LOOP_VARIANT environment variable names a variant (the evaluations' --variant sets it for their workers).

    MUJOCO_GL=egl python loop_objects.py [name ...]    # write them, drop each on the desk 5 times, report
"""
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sim/desk_v1.xml"
OUT = ROOT / "sim/loop_variants"
N_SEG = 16                                     # capsules per generated loop
TAB_MASS = 0.0005

# body: ("key",) the key's fob as it is | ("box", hx, hy, hz) | ("cylinder", r, half-length) lying along x |
#       ("disc", r, half-height) lying flat; mass (kg) for generated bodies
# loop: ("key",) the key's ring and tag as they are | ("circle", R, wire) | ("oval", half-length, half-width, wire)
#       | ("d", R, wire) flat side at the body | ("stadium", length, half-width, wire); wire = radius (m)
# joint: "ball" (the key's slot) or "rigid"; plane: "key" (as the key's ring, upright when the body lies flat)
#       or "flat" (in the body's plane); text: the SAM3 prompt, what a person would call it
VARIANTS = {
    "key": dict(body=("key",), loop=("key",), text="key fob"),
    "key_small_ring": dict(body=("key",), loop=("circle", 0.008, 0.0009), text="key fob"),
    "key_big_ring": dict(body=("key",), loop=("circle", 0.015, 0.0011), text="key fob"),
    "key_oval_ring": dict(body=("key",), loop=("oval", 0.0125, 0.0075, 0.001), text="key fob"),
    "key_d_ring": dict(body=("key",), loop=("d", 0.010, 0.0012), text="key fob"),
    "key_carabiner": dict(body=("key",), loop=("stadium", 0.032, 0.007, 0.0016), text="key fob"),
    "box_heavy": dict(body=("box", 0.030, 0.015, 0.009), mass=0.12, loop=("circle", 0.0115, 0.0009), text="red box",
                      rgba="0.65 0.12 0.1 1"),
    "cylinder": dict(body=("cylinder", 0.008, 0.035), mass=0.04, loop=("circle", 0.0115, 0.0009), text="blue cylinder",
                     rgba="0.15 0.3 0.7 1"),
    "disc": dict(body=("disc", 0.020, 0.004), mass=0.02, loop=("circle", 0.0115, 0.0009), text="silver disc",
                 rgba="0.6 0.6 0.62 1"),
    "light_tag": dict(body=("box", 0.015, 0.009, 0.003), mass=0.012, loop=("circle", 0.0115, 0.0009), text="yellow tag",
                      rgba="0.9 0.75 0.1 1"),
    "rigid_loop_cylinder": dict(body=("cylinder", 0.011, 0.030), mass=0.05, loop=("circle", 0.008, 0.0012), joint="rigid",
                                text="green cylinder", rgba="0.2 0.55 0.25 1"),
    "flat_loop_box": dict(body=("box", 0.045, 0.020, 0.009), mass=0.15, loop=("stadium", 0.030, 0.009, 0.0015),
                          joint="rigid", plane="flat", text="power bank", rgba="0.18 0.18 0.2 1"),
    # the final held-out object, untouched until the end (Astra r5): an earbuds case (60 x 45 x 21 mm, 50 g) with a
    # small lanyard ring
    "earbuds_case": dict(body=("box", 0.030, 0.0225, 0.0105), mass=0.05, loop=("circle", 0.006, 0.0012), text="earbuds case",
                         rgba="0.95 0.95 0.95 1"),
}


def _outline(loop):
    """The loop's centreline in its own plane, (u, v) with the attachment at the origin and the loop along +v;
    N_SEG points evenly spaced along it."""
    kind, *a = loop
    t = np.linspace(0, 2 * np.pi, 721)
    if kind == "circle":
        R = a[0]
        P = np.c_[R * np.sin(t), R - R * np.cos(t)]
    elif kind == "oval":
        L, w = a[0], a[1]
        P = np.c_[w * np.sin(t), L - L * np.cos(t)]
    elif kind == "d":
        R = a[0]
        s = np.linspace(0, 1, 200)
        P = np.r_[np.c_[R * s, 0 * s], np.c_[R * np.cos(t[t <= np.pi]), R * np.sin(t[t <= np.pi])], np.c_[-R + R * s, 0 * s]]
    elif kind == "stadium":                                        # two half circles joined by straight sides
        L, w = a[0], a[1]
        arc = lambda a0, a1, vc: np.c_[w * np.cos(np.linspace(a0, a1, 90)), vc + w * np.sin(np.linspace(a0, a1, 90))]
        P = np.r_[arc(-np.pi / 2, 0, w), np.c_[[w, w], [w, L - w]], arc(0, np.pi, L - w),
                  np.c_[[-w, -w], [L - w, w]], arc(np.pi, 1.5 * np.pi, w)]
    else:
        raise ValueError(kind)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    keep = np.r_[True, seg > 1e-9]
    P, s = P[keep], s[keep]
    q = np.linspace(0, s[-1], N_SEG, endpoint=False)
    return np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], s[-1]


def _fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def path(name):
    """The scene file for VARIANTS[name], written on first use (the key itself: sim/desk_v1.xml)."""
    if name == "key":
        return SRC
    out = OUT / f"{name}.xml"
    if not out.exists() or out.stat().st_mtime < Path(__file__).stat().st_mtime:
        OUT.mkdir(exist_ok=True)
        _write(VARIANTS[name], out)
    return out


def _write(v, out):
    import mujoco
    m0 = mujoco.MjModel.from_xml_path(str(SRC))
    gone = []                                                      # keyframe qpos of the joints removed below
    tree = ET.parse(SRC)
    root = tree.getroot()
    for el in root.iter():                                         # asset files relative to the new file
        if "file" in el.attrib and not os.path.isabs(el.attrib["file"]):
            el.attrib["file"] = os.path.relpath(SRC.parent / el.attrib["file"], out.parent)
    kb = root.find(".//body[@name='car_key']")
    rb = kb.find("body[@name='car_key_ring']")
    caps = [g for g in rb.findall("geom") if g.get("name").startswith("car_key_ring/ring_")]
    F = np.array([[float(x) for x in g.get("fromto").split()] for g in caps])
    mid = (F[:, :3] + F[:, 3:]) / 2
    c_l = mid.mean(0)
    n_l = np.linalg.svd(mid - c_l)[2][2]
    cap_attr = {k: caps[0].get(k) for k in ("rgba", "contype", "conaffinity", "group", "friction", "condim")}
    contact = root.find("contact")
    pairs = [p for p in contact.findall("pair") if p.get("geom1", "").startswith("car_key")]
    pair_attr = {k: pairs[0].get(k) for k in ("condim", "friction", "solref", "solimp")}
    main = [p.get("geom2") for p in pairs if p.get("geom1") == caps[0].get("name")]   # fob geoms the ring may touch
    for p in pairs:
        contact.remove(p)

    body = v["body"]
    if body[0] != "key":                                           # a new body, the loop at its -x end
        for g in kb.findall("geom"):
            kb.remove(g)
        kind = body[0]
        rgba = v.get("rgba", "0.3 0.3 0.3 1")
        attr = dict(contype="1", conaffinity="1", group="1", rgba=rgba, friction="0.4 0.002 0.0001", condim="4",
                    mass=f"{v['mass'] - TAB_MASS:.6g}")
        if kind == "box":
            hx, hy, hz = body[1:]
            geom = dict(type="box", size=_fmt([hx, hy, hz]), pos=_fmt([0, 0, hz]))
            x_end, z_att = -hx, hz
        elif kind == "cylinder":
            r, hl = body[1:]
            geom = dict(type="cylinder", size=_fmt([r]), fromto=_fmt([-hl, 0, r, hl, 0, r]))
            attr.update(condim="6", friction="0.4 0.002 0.0005")   # rolling resistance (plastic on a desk mat): without
            x_end, z_att = -hl, r                                  # it the rigid one rolled on, 25 of 40 drops unsettled
        elif kind == "disc":
            r, hz = body[1:]
            geom = dict(type="cylinder", size=_fmt([r, hz]), pos=_fmt([0, 0, hz]))
            x_end, z_att = -r, hz
        else:
            raise ValueError(kind)
        ET.SubElement(kb, "geom", dict(name="car_key/body", **geom, **attr))
        ET.SubElement(kb, "geom", dict(name="car_key/tab", type="box", size=_fmt([0.0015, 0.0025, min(0.0015, 0.8 * z_att)]),
                                       pos=_fmt([x_end - 0.001, 0, z_att]), **{**attr, "mass": f"{TAB_MASS:.6g}"}))
        kb.remove(rb)
        kb.append(rb)
        rb.set("pos", _fmt([x_end - 0.0015, 0, z_att]))
        main = ["car_key/body"]

    loop = v["loop"]
    if loop[0] != "key":                                           # a new loop through the attachment (origin)
        for g in rb.findall("geom"):
            rb.remove(g)
        for b in rb.findall("body"):                               # the tag goes with the key's ring
            gone += [j.get("name") for j in b.iter("joint")]
            rb.remove(b)
        if v.get("plane", "key") == "flat":
            n, V = np.array([0, 0, 1.0]), np.array([-1.0, 0, 0])
        else:
            n, V = n_l, c_l - (c_l @ n_l) * n_l
            V /= np.linalg.norm(V)
        U = np.cross(n, V)
        Q, length = _outline(loop)
        P = Q[:, :1] * U + Q[:, 1:] * V
        wire = loop[-1]
        m_loop = 0.003 * length / (2 * np.pi * 0.0115) * (wire / 0.0009) ** 2
        for i in range(N_SEG):
            ET.SubElement(rb, "geom", dict(name=f"car_key_ring/ring_{i}", type="capsule", size=_fmt([wire]),
                                           fromto=_fmt(np.r_[P[i], P[(i + 1) % N_SEG]]), mass=f"{m_loop / N_SEG:.6g}", **cap_attr))
    if v.get("joint", "ball") == "rigid":
        for j in rb.findall("joint"):
            gone.append(j.get("name"))
            rb.remove(j)
    else:                                                          # the loop may touch its body: explicit pairs
        for g in rb.findall("geom"):                               # (parent-child contacts are filtered)
            if g.get("name").startswith("car_key_ring/ring_"):
                for gm in main:
                    ET.SubElement(contact, "pair", dict(geom1=g.get("name"), geom2=gm, **pair_attr))
    drop = set()
    for name in gone:
        j = m0.joint(name).id
        n = {0: 7, 1: 4, 2: 1, 3: 1}[int(m0.jnt_type[j])]
        drop |= set(range(m0.jnt_qposadr[j], m0.jnt_qposadr[j] + n))
    for key in root.iter("key"):
        q = key.get("qpos").split()
        key.set("qpos", " ".join(x for i, x in enumerate(q) if i not in drop))
    tmp = out.with_suffix(f".{os.getpid()}.tmp")                 # every pool worker may write it at once: whole
    tree.write(tmp)                                                # files only
    os.replace(tmp, out)


def variant():
    """The variant named by LOOP_VARIANT (None: the key, sim/desk_v1.xml)."""
    name = os.environ.get("LOOP_VARIANT")
    return (name, VARIANTS[name]) if name else (None, None)


def main():
    import mujoco
    import key_skill as ks
    from hang_test import loop_points, ring_frame
    names = sys.argv[1:] or list(VARIANTS)
    for name in names:
        os.environ["LOOP_VARIANT"] = name
        views = ks.load()
        m = views.m
        d = mujoco.MjData(m)
        kb = m.body("car_key").id
        tot = sum(m.body_mass[b] for b in range(m.nbody) if m.body_rootid[b] == kb)
        P, r = loop_points(m, d)
        mujoco.mj_forward(m, d)
        P, r = loop_points(m, d)
        span = np.linalg.norm(P[:, None] - P[None], axis=2).max()
        states, ok = [], 0
        for seed in range(5):
            rng = np.random.default_rng(seed)
            good = ks.random_scene(m, d, rng, place="wide", ring="drop", physics=True)
            ok += good
            if good:
                states.append(ks.ring_state(m, d))
        print(f"{name:20s} mass {tot * 1e3:5.1f} g, loop span {span * 1e3:4.1f} mm, wire {r * 1e3:.1f} mm, "
              f"{m.body_jntnum[m.body('car_key_ring').id]} ring joint(s); dropped {ok}/5 kept, ring {states}", flush=True)


if __name__ == "__main__":
    main()
