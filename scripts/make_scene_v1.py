"""Write sim/scene_v1.json: every object seen in the two videos, in the desk frame
(metres, origin at the ChArUco board centre, X right, Y towards the monitors,
Z up from the desk top).

Numbers come from recon/measure_v1.json and recon/measure_small.json (dense
cloud, footprints from the upper part of each object, about 5 mm smaller than
the raw rectangle to undo MVS edge spread), the structure checks (desk edge,
laptop plane, riser and sill heights) and hand-picked triangulations in
recon/picks_*.json. Items marked "approx" were placed from photos only.

    python make_scene_v1.py sim/scene_v1.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESK_YAW = -4.01  # front edge y = -0.1643 - 0.0701 x (dense cloud, 3.8 mm residual)
FLOOR_Z = -0.73   # assumed desk height, floor not reconstructed

WHITE, BLACK, DARK = [0.93, 0.93, 0.91, 1], [0.06, 0.06, 0.07, 1], [0.15, 0.16, 0.19, 1]
# thin wires pass through each other under MuJoCo's default soft contact (solref 0.02):
# stiffer contacts for the hooks and the hanging chain (timeconst >= 2 x timestep)
WIRE_SOLREF, WIRE_SOLIMP = [0.004, 1], [0.95, 0.99, 0.0005]
FABRIC, METAL = [0.56, 0.59, 0.65, 1], [0.72, 0.73, 0.75, 1]
PAD_TOP = 0.008  # mouse pad surface: stitched edge 6.3 mm, inside 8-9 mm (dense depth)


def box(size, pos=(0, 0, 0), **kw):
    return {"type": "box", "size": [s / 2 for s in size], "pos": list(pos), **kw}


def rod(a, b, r, **kw):
    return {"type": "capsule", "size": [r], "fromto": list(a) + list(b), **kw}


def loop(centre, semi, wire, plane="yz", n=12, name="loop", **kw):
    """Closed ring of capsules (an oval with semi-axes semi = (a, b)) in the yz or xz plane."""
    c = np.asarray(centre, float)
    t = 2 * np.pi * np.arange(n + 1) / n
    u, v = semi[0] * np.cos(t), semi[1] * np.sin(t)
    pts = [c + (np.array([0, a, b]) if plane == "yz" else np.array([a, 0, b])) for a, b in zip(u, v)]
    return [rod(pts[i], pts[i + 1], wire, name=f"{name}{i}", **kw) for i in range(n)]


def hollow_tumbler(prof, n=24, wall=0.0035, floor=0.010, rim=0.008):
    """Open tumbler: a floor disc and n flat wall facets on the tapered profile, plus a
    steel liner inside that is drawn but takes no contacts. prof = Astra's stacked cylinders."""
    cyl = [p for p in prof["parts"] if p["type"] == "cylinder"]
    r0, r1 = cyl[0]["size"][0], max(p["size"][0] for p in cyl)
    H = max(p["pos"][2] + p["size"][1] for p in cyl)
    k = (r1 - r0) / H
    t = np.arctan(k)
    black, steel, lip = cyl[1]["rgba"], [0.62, 0.6, 0.56, 1], [0.72, 0.71, 0.68, 1]
    parts = [{"type": "cylinder", "size": [r0 - wall + 0.0005, floor / 2], "pos": [0, 0, floor / 2], "name": "floor", "rgba": black}]
    for band, (za, zb, rgba) in enumerate(((0, H - rim, black), (H - rim, H, lip))):
        zc, length = (za + zb) / 2, (zb - za) / np.cos(t)
        r_mid = r0 + k * zc - wall / 2
        width = 2 * (r_mid + wall / 2) * np.tan(np.pi / n) * 1.03
        for j in range(n):
            ph = 2 * np.pi * j / n
            x_ax = [np.cos(t) * np.cos(ph), np.cos(t) * np.sin(ph), -np.sin(t)]
            y_ax = [-np.sin(ph), np.cos(ph), 0]
            parts.append({"type": "box", "size": [wall / 2, width / 2, length / 2], "pos": [r_mid * np.cos(ph), r_mid * np.sin(ph), zc],
                          "xyaxes": x_ax + y_ax, "name": f"wall{band}_{j}", "rgba": rgba})
    zc, length = (floor + H) / 2, (H - floor) / np.cos(t)
    r_in = r0 + k * zc - wall - 0.0003
    width = 2 * r_in * np.tan(np.pi / n) * 1.03
    for j in range(n):
        ph = 2 * np.pi * j / n
        parts.append({"type": "box", "size": [0.0002, width / 2, length / 2], "pos": [r_in * np.cos(ph), r_in * np.sin(ph), zc],
                      "xyaxes": [np.cos(t) * np.cos(ph), np.cos(t) * np.sin(ph), -np.sin(t), -np.sin(ph), np.cos(ph), 0],
                      "name": f"liner{j}", "rgba": steel, "collide": False})
    return parts


def rounded_prism(length, profile, r, n=4):
    """Convex mesh vertices: a cross-section profile [(y, z), ...] in the object's yz plane,
    extruded along x over `length`, with plan corners rounded by r (the section narrows
    towards each end like a rounded rectangle)."""
    prof = np.asarray(profile, float)
    yc, half = prof[:, 0].mean(), np.ptp(prof[:, 0]) / 2
    verts = []
    for side in (-1, 1):
        for th in np.linspace(0, np.pi / 2, n):
            x = side * (length / 2 - r + r * np.sin(th))
            k = 1 - r * (1 - np.cos(th)) / half
            verts += [[x, yc + (y - yc) * k, z] for y, z in prof]
    return np.round(verts, 5).tolist()


def keycap(xc, yc, w, d, z_base, z_top, inset=(0.0055, 0.0045)):
    """Keycap as a frustum: base w x d, top inset; z_base(y) and z_top(y) give the sloped planes."""
    v = []
    for (hw, hd), zf in (((w / 2, d / 2), z_base), ((w / 2 - inset[0] / 2, d / 2 - inset[1] / 2), z_top)):
        v += [[xc + sx * hw, yc + sy * hd, zf(yc + sy * hd)] for sx in (-1, 1) for sy in (-1, 1)]
    return np.round(v, 5).tolist()


def keyboard():
    """AULA F87-style TKL (ANSI 87 keys, photo B/02853), local frame on the desk at the case
    centre. Dense profile: case front rim ~20 mm, keycap tops 30 mm (bottom row) rising to
    44 mm (F row); case 358 x 138 mm. Keycaps take contacts (gaps between keys are real)."""
    U, L, D = 0.01905, 0.358, 0.138
    rim = lambda y: 0.020 + (y + D / 2) * 0.072            # case top, 4.1 deg tilt
    top = lambda y: 0.0365 + 0.13 * y                      # keycap tops (tilt + row sculpt)
    case = rounded_prism(L, [(-D / 2, 0.002), (-D / 2, 0.017), (-D / 2 + 0.003, rim(-D / 2)),
                             (D / 2 - 0.003, rim(D / 2)), (D / 2, rim(D / 2) - 0.003), (D / 2, 0.002)], 0.007)
    parts = [{"type": "mesh", "vertices": case, "name": "case", "rgba": [0.05, 0.05, 0.06, 1]}]
    parts += [box([0.022, 0.012, 0.002], (sx * 0.150, sy * 0.054, 0.001), name=f"foot_{i}", rgba=[0.1, 0.1, 0.1, 1],
                  friction=[0.9, 0.01, 0.0001]) for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]
    W, B, G = [0.93, 0.93, 0.92, 1], [0.43, 0.53, 0.67, 1], [0.21, 0.23, 0.27, 1]
    # rows from the back: (units from the left edge, width, colour); 0.25 u gap under the F row
    rows = [
        [(0, 1, B)] + [(2 + i, 1, W) for i in range(4)] + [(6.5 + i, 1, G) for i in range(4)]
        + [(11 + i, 1, W) for i in range(4)] + [(15.25 + i, 1, G) for i in range(3)],
        [(i, 1, W) for i in range(13)] + [(13, 2, G)] + [(15.25 + i, 1, G) for i in range(3)],
        [(0, 1.5, G)] + [(1.5 + i, 1, W) for i in range(12)] + [(13.5, 1.5, W)] + [(15.25 + i, 1, G) for i in range(3)],
        [(0, 1.75, G)] + [(1.75 + i, 1, W) for i in range(11)] + [(12.75, 2.25, B)],
        [(0, 2.25, G)] + [(2.25 + i, 1, W) for i in range(10)] + [(12.25, 2.75, G), (16.25, 1, B)],
        [(0, 1.25, G), (1.25, 1.25, G), (2.5, 1.25, G), (3.75, 6.25, B), (10, 1.25, G), (11.25, 1.25, G), (12.5, 1.25, G),
         (13.75, 1.25, G)] + [(15.25 + i, 1, B) for i in range(3)],
    ]
    x_left, y_back = -18.25 * U / 2, D / 2 - 0.009
    for r, row in enumerate(rows):
        yc = y_back - U / 2 - (r * U + (0.25 * U if r else 0))
        for k, (u0, w, rgba) in enumerate(row):
            xc = x_left + (u0 + w / 2) * U
            parts.append({"type": "mesh", "name": f"key{r}_{k}", "rgba": rgba,
                          "vertices": keycap(xc, yc, w * U - 0.001, U - 0.001, lambda y: rim(y) - 0.002, top)})
    # AULA logo light bar above the arrow keys (appearance only)
    ybar = y_back - U / 2 - (3 * U + 0.25 * U)
    parts.append(box([0.045, 0.0025, 0.0006], (x_left + 16.75 * U, ybar, rim(ybar) + 0.0003), name="light_bar",
                     rgba=[0.55, 0.3, 0.95, 1], collide=False))
    return parts


def pen(body_rgba, grip_rgba, length, r, roll=140.0):
    """Pen lying along local x, tip at +x: barrel and grip capsules, a cone-ish tip and a clip
    near the back that stands off the barrel. It rests on the barrel and the clip's edge, the clip
    rolled `roll` degrees from the top (cos = r / clip radius), so a pushed pen rolls and stops."""
    a, b = -length / 2 + r, length / 2 - r
    R, th = r + 0.0006, np.radians(roll)
    return [rod((a, 0, r), (b - 0.045, 0, r), r, name="barrel", rgba=body_rgba),
            rod((b - 0.045, 0, r), (b - 0.004, 0, r), r * 1.08, name="grip", rgba=grip_rgba),
            rod((b - 0.004, 0, r), (length / 2 - 0.0015, 0, r), r * 0.45, name="tip", rgba=[0.75, 0.75, 0.77, 1]),
            box([0.045, 0.004, 0.0016], (a + 0.028, -R * np.sin(th), r + R * np.cos(th)), euler_deg=[roll, 0, 0], name="clip",
                rgba=[0.78, 0.78, 0.8, 1])]


def notebook(w, d, h):
    """Spiral notebook (photos B/01143, B/01219): page block between two covers, wire spiral on
    the left long edge, gold label and index tabs (label, tabs and coils are appearance only)."""
    cover, black, paper = 0.0012, [0.06, 0.06, 0.07, 1], [0.95, 0.94, 0.9, 1]
    parts = [box([w, d, cover], (0, 0, cover / 2), name="back_cover", rgba=black),
             box([w - 0.006, d - 0.004, h - 2 * cover - 0.002], (0.002, 0, h / 2), name="pages", rgba=paper),
             box([w, d, cover], (0, 0, h - cover / 2), name="front_cover", rgba=black),
             {"type": "cylinder", "size": [h / 2, d / 2 - 0.006], "pos": [-w / 2 - 0.002, 0, h / 2],
              "euler_deg": [90, 0, 0], "name": "spiral", "rgba": [0.1, 0.1, 0.12, 0.0]},
             box([0.045, 0.011, 0.0003], (0.004, 0.015, h + 0.00015), name="label", rgba=[0.76, 0.62, 0.32, 1], collide=False)]
    parts += [{"type": "cylinder", "size": [h / 2, 0.0006], "pos": [-w / 2 - 0.002, y, h / 2], "euler_deg": [90, 0, 0],
               "name": f"coil{i}", "rgba": [0.1, 0.1, 0.12, 1], "collide": False}
              for i, y in enumerate(np.arange(-d / 2 + 0.008, d / 2 - 0.007, 0.0064))]
    parts += [box([0.008, 0.012, 0.0004], (w / 2 + 0.003, 0.045 - 0.016 * k, h * 0.6), name=f"tab{k}", rgba=rgba, collide=False)
              for k, rgba in enumerate(([0.98, 0.85, 0.1, 1], [0.9, 0.2, 0.2, 1], [0.2, 0.75, 0.3, 1], [0.2, 0.5, 0.9, 1]))]
    return parts


def mx_master(H, s=1.0, step=0.004):
    """Logitech MX Master 3S-style mouse (thumb wing and thumb wheel in photos B/02527, B/02609),
    local frame u right, v forward, origin at the footprint centre on the pad. Body: dome peaking
    left of centre and behind the middle (convex); thumb wing low on the left; the scroll and thumb
    wheels are drawn only. Spec 124.9 x 84.3 x 51 mm; H (dome height) and s (scale) from the depth fit."""
    up, vp = -0.008 * s, -0.012 * s

    def dome(u, v):
        a = np.where(u < up, 0.021 * s, 0.050 * s)
        b = np.where(v < vp, 0.0505 * s, 0.0745 * s)
        return H * np.clip(1 - (np.abs((u - up) / a) ** 2.5 + np.abs((v - vp) / b) ** 2.5), 0, None) ** (1 / 2.5)

    uu, vv = np.meshgrid(np.arange(-0.032, 0.0461, step) * s, np.arange(-0.066, 0.0661, step) * s)
    z = dome(uu, vv)
    top = np.c_[uu[z > 0.0005], vv[z > 0.0005], z[z > 0.0005]]
    body = np.vstack([top, np.c_[top[:, :2], np.zeros(len(top))]])
    rim = np.array([(-0.022, 0.030), (-0.034, 0.026), (-0.042, 0.012), (-0.042, -0.010), (-0.035, -0.024), (-0.022, -0.030)]) * s
    wing = np.vstack([np.c_[rim, np.zeros(len(rim))], np.c_[(rim - [-0.022 * s, 0]) * [0.8, 0.8] + [-0.022 * s, 0], np.full(len(rim), 0.012 * s)]])
    graphite = [0.13, 0.13, 0.14, 1]
    wheel_z = float(dome(np.array(0.004 * s), np.array(0.032 * s)))
    return [{"type": "mesh", "vertices": np.round(body, 5).tolist(), "name": "body", "rgba": graphite},
            {"type": "mesh", "vertices": np.round(wing, 5).tolist(), "name": "thumb_wing", "rgba": graphite},
            {"type": "cylinder", "size": [0.0115 * s, 0.0035], "pos": [0.004 * s, 0.032 * s, wheel_z - 0.006], "euler_deg": [0, 90, 0],
             "name": "scroll_wheel", "rgba": [0.55, 0.56, 0.58, 1], "collide": False},
            {"type": "cylinder", "size": [0.0065, 0.0025], "pos": [-0.0235 * s, 0.008 * s, 0.021 * s], "euler_deg": [90, 0, 0],
             "name": "thumb_wheel", "rgba": [0.35, 0.35, 0.37, 1], "collide": False}]


def desk_top():
    th = np.radians(DESK_YAW)
    e, n = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    p0 = np.array([0.0, -0.1643])
    s_left, s_right, depth = -0.99 / e[0], 0.69 / e[0], 0.86  # window sill inner face to right partition, edge to back partition
    c = p0 + e * (s_left + s_right) / 2 + n * depth / 2
    return {"name": "desk_top", "class": "static", "pos": [c[0], c[1], 0], "yaw_deg": DESK_YAW, "rgba": [0.9, 0.9, 0.88, 1],
            "parts": [box([s_right - s_left, depth, 0.03], (0, 0, -0.015))],
            "later": "same; real top is 3 cm thick laminate on a white sled frame"}


def laptop():
    # keyboard-deck plane fitted to the dense cloud: 50.6 deg tilt, hinge axis yaw 20.6 deg
    n = np.array([0.272, -0.724, 0.634]); n /= np.linalg.norm(n)
    h = np.cross([0, 0, 1], n); h /= np.linalg.norm(h)
    u = np.cross(n, h)
    c_top = np.array([-0.438, 0.385, 0.214]) + 0.01 * h - 0.0175 * u
    depth, width, th = 0.235, 0.357, 0.018
    base_c = c_top - th / 2 * n
    hinge = c_top + depth / 2 * u
    lid_n0 = np.cross(h, [0, 0, 1.0])  # horizontal, towards the user
    lean = np.radians(5)  # lid points sit ~1.3 cm behind the vertical through the hinge at 15 cm up
    up = np.cos(lean) * np.array([0, 0, 1.0]) - np.sin(lean) * lid_n0
    lid_n = np.cross(h, up)  # screen normal, towards the user
    lid_c = hinge + 0.235 / 2 * up - 0.0035 * lid_n
    # aluminium stand: plate on the desk under the deck, one sloped arm up to the deck's underside
    foot = np.array([base_c[0], base_c[1], 0]) + 0.02 * np.array([u[0], u[1], 0])
    arm_top = base_c - 0.012 * n
    stand = {"name": "laptop_stand", "class": "static", "pos": [0, 0, 0], "rgba": METAL,
             "parts": [box([0.16, 0.14, 0.006], (foot[0], foot[1], 0.003), euler_deg=[0, 0, np.degrees(np.arctan2(h[1], h[0]))]),
                       rod((foot[0], foot[1], 0.006), arm_top, 0.018)],
             "later": "same (approx shape, folding stand)"}
    lid = {"name": "laptop_lid", "class": "hinge", "pos": [0, 0, 0], "mass": 0.6, "rgba": [0.62, 0.64, 0.67, 1],
           "hinge": {"pos": hinge.round(4).tolist(), "axis": h.round(4).tolist(), "range_deg": [-60, 40],
                     # ~1 N m hinge holds the lid at any angle (gravity on it is at most 0.7 N m); the
                     # hard solimpfriction stops MuJoCo's soft friction from letting it sink
                     "frictionloss": 1.0, "damping": 0.5, "armature": 0.02, "solimpfriction": [0.999, 0.9999, 0.001, 0.5, 2]},
           "parts": [{"type": "box", "size": [width / 2, 0.235 / 2, 0.0035], "pos": lid_c.round(4).tolist(),
                      "xyaxes": h.round(4).tolist() + up.round(4).tolist()},
                     {"type": "box", "size": [width / 2 - 0.01, 0.235 / 2 - 0.01, 0.0005], "name": "screen",
                      "pos": (lid_c + 0.0036 * lid_n).round(4).tolist(), "xyaxes": h.round(4).tolist() + up.round(4).tolist(), "rgba": BLACK}]}
    base = {"name": "laptop", "class": "static", "pos": [0, 0, 0], "rgba": [0.62, 0.64, 0.67, 1],
            "parts": [{"type": "box", "size": [width / 2, depth / 2, th / 2], "pos": base_c.round(4).tolist(),
                       "xyaxes": h.round(4).tolist() + u.round(4).tolist()},
                      # key field and trackpad on the deck (appearance only, photo A/00754)
                      {"type": "box", "size": [0.163, 0.064, 0.0003], "pos": (c_top + 0.022 * u + 0.0003 * n).round(4).tolist(),
                       "xyaxes": h.round(4).tolist() + u.round(4).tolist(), "name": "keys", "rgba": [0.5, 0.52, 0.55, 1], "collide": False},
                      {"type": "box", "size": [0.060, 0.036, 0.0003], "pos": (c_top - 0.03 * h - 0.08 * u + 0.0003 * n).round(4).tolist(),
                       "xyaxes": h.round(4).tolist() + u.round(4).tolist(), "name": "trackpad", "rgba": [0.7, 0.72, 0.74, 1], "collide": False}],
            "children": [lid],
            "later": "deck fixed on the stand, lid on a hinge with friction (already a hinge here)"}
    return [stand, base]


def monitors():
    yaw = DESK_YAW
    # black screen gives no points: right bezel front at y 0.479 (x 0.25), and the panel must sit behind the
    # laptop lid's right end (x -0.237, y 0.538), so the panel is turned -8.1 deg
    myaw = -8.1
    centre = {"name": "centre_monitor", "class": "static", "pos": [0.0, 0.0, 0.0], "rgba": BLACK,
              "parts": [box([0.22, 0.17, 0.012], (0.0, 0.475, 0.104), euler_deg=[0, 0, myaw], name="foot"),
                        box([0.06, 0.03, 0.26], (0.0, 0.575, 0.24), euler_deg=[0, 0, myaw], name="neck"),
                        box([0.615, 0.035, 0.364], (0.0, 0.533, 0.385), euler_deg=[0, 0, myaw], name="panel", rgba=DARK)],
              "later": "same; screen is a texture"}
    dyaw = -34.0  # panel's horizontal axis, from the dense band (0.288, 0.492) to (0.624, 0.263)
    d = np.radians(dyaw)
    back = np.array([np.sin(d), -np.cos(d)]) * -1  # away from the user
    pc = np.array([0.456, 0.378])
    stand = pc + 0.09 * back
    dell = {"name": "dell_monitor", "class": "static", "pos": [0, 0, 0], "rgba": BLACK,
            "parts": [box([0.33, 0.04, 0.53], (pc[0], pc[1], 0.158 + 0.265), euler_deg=[0, 0, dyaw], name="panel", rgba=DARK),
                      box([0.22, 0.17, 0.012], (stand[0], stand[1], 0.006), euler_deg=[0, 0, dyaw], name="foot"),
                      box([0.07, 0.03, 0.36], (stand[0], stand[1], 0.19), euler_deg=[0, 0, dyaw], name="neck")],
            "later": "same; top half placed from the 24 inch portrait size (black screen gave no points)"}
    riser = {"name": "monitor_riser", "class": "static", "pos": [0.0205, 0.4325, 0], "yaw_deg": yaw, "rgba": [0.62, 0.82, 0.77, 0.75],
             "parts": [box([0.553, 0.165, 0.01], (0, 0, 0.093), name="glass"),
                       box([0.015, 0.16, 0.088], (-0.266, 0, 0.044), name="leg_l", rgba=WHITE),
                       box([0.015, 0.16, 0.088], (0.266, 0, 0.044), name="leg_r", rgba=WHITE)],
             "later": "same"}
    return [riser, centre, dell]


def partitions():
    return [
        {"name": "right_partition", "class": "static", "pos": [0, 0, 0], "rgba": FABRIC,
         "parts": [box([0.05, 1.12, 0.45 - FLOOR_Z], (0.69, 0.14, (0.45 + FLOOR_Z) / 2)),
                   box([0.055, 1.12, 0.02], (0.69, 0.14, 0.44), name="rail", rgba=WHITE)],
         "later": "same"},
        {"name": "back_partition", "class": "static", "pos": [0, 0, 0], "rgba": FABRIC,
         "parts": [box([1.72, 0.05, 0.565 - FLOOR_Z], (-0.14, 0.715, (0.565 + FLOOR_Z) / 2)),
                   box([1.72, 0.055, 0.02], (-0.14, 0.715, 0.555), name="rail", rgba=WHITE)],
         "later": "same"},
        {"name": "window_sill", "class": "static", "pos": [0, 0, 0], "rgba": [0.72, 0.67, 0.6, 1],
         "parts": [box([0.14, 0.84, 0.08], (-1.06, 0.27, 0.01))], "later": "same"},
        {"name": "window_wall", "class": "visual", "pos": [0, 0, 0], "rgba": [0.95, 0.95, 0.95, 1],
         "parts": [box([0.05, 0.84, 1.2], (-1.155, 0.27, 0.65))], "later": "background (window view not modelled)"},
        {"name": "floor", "class": "static", "pos": [0, 0, FLOOR_Z], "rgba": [0.45, 0.45, 0.47, 1],
         "parts": [box([3.0, 3.0, 0.02], (0, 0, -0.01))], "later": "same; height assumed (73 cm desk)"},
    ]


def desk_items():
    free = []

    def add(name, parts, mass, rgba, later="same", pos=(0, 0, 0), yaw=0.0, cls="free"):
        free.append({"name": name, "class": cls, "pos": list(pos), "yaw_deg": yaw, "mass": mass, "rgba": rgba, "parts": parts, "later": later})

    add("keyboard", keyboard(), 1.0, [0.05, 0.05, 0.06, 1], "same (keys could become sliders with springs)",
        pos=(0.034, 0.303, 0), yaw=-0.9)
    # bamboo wedge (dense profile): 13 mm at the user's side rising to 19.5 mm, rounded back edge
    rest = rounded_prism(0.445, [(-0.0425, 0), (-0.0425, 0.009), (-0.039, 0.0128), (0.033, 0.0195), (0.038, 0.019),
                                 (0.0425, 0.014), (0.0425, 0)], 0.012)
    add("wrist_rest", [{"type": "mesh", "vertices": rest, "name": "bamboo"}], 0.40, [0.8, 0.64, 0.41, 1], pos=(0.024, 0.170, 0))
    # black on a black pad: pose and size from a depth fit (recon/dense_mouse close-up + main dense), sim/mouse_fit.json
    fit = json.loads((ROOT / "sim/mouse_fit.json").read_text())
    add("mouse", mx_master(fit["H"], fit["scale"]), 0.141, BLACK, "same (MX Master 3S, 141 g)", pos=(fit["x"], fit["y"], PAD_TOP),
        yaw=fit["yaw_deg"])
    # cover edges from the dense point density: x -0.336..-0.205 plus the spiral to -0.346, y 0.204..0.357
    add("notebook", notebook(0.130, 0.152, 0.018), 0.25, [0.06, 0.06, 0.07, 1], "covers could hinge on the spiral",
        pos=(-0.2705, 0.2805, 0))
    # tapered profile from Astra (sim/astra/tumbler/r2), built hollow with an open top
    prof = json.loads((ROOT / "sim/astra/tumbler/r2/result.json").read_text())
    add("tumbler", hollow_tumbler(prof), 0.35, [0.065, 0.07, 0.08, 1], "same (hollow, open top)", pos=(0.369, -0.018, 0))
    # photos B/01450, B/01665: green 4-colour multi-pen, gray gel pen, blue highlighter (all with clips)
    for nm, c, yaw, spec in (("pen_green", (0.139, 0.057), -66, ([0.55, 0.72, 0.68, 0.9], [0.4, 0.55, 0.52, 1], 0.145, 0.0060)),
                             ("pen_gray", (0.165, 0.057), -70, ([0.68, 0.68, 0.7, 1], [0.6, 0.6, 0.62, 1], 0.145, 0.0055)),
                             ("pen_blue", (0.210, 0.052), -86, ([0.25, 0.65, 0.9, 0.95], [0.75, 0.77, 0.8, 1], 0.148, 0.0062))):
        roll = {"pen_green": 125, "pen_gray": 123, "pen_blue": 126}[nm]  # clip angle where each pen comes to rest (settle test)
        add(nm, pen(*spec, roll=roll), 0.012 if nm != "pen_green" else 0.018, spec[0], "same (clip stops it rolling)", pos=(*c, 0), yaw=yaw)
    add("car_key", [box([0.075, 0.032, 0.018], (0, 0, 0.009)),
                    {"type": "cylinder", "size": [0.012, 0.002], "pos": [-0.048, 0, 0.002], "name": "ring", "rgba": METAL}],
        0.03, BLACK, "ring could become a free ring body", pos=(0.285, -0.014, 0), yaw=-46)
    add("power_bank", [box([0.088, 0.042, 0.032], (0, 0, 0.016))], 0.13, WHITE, "its USB cable loop becomes a VBD rod",
        pos=(-0.298, -0.021, 0), yaw=20)
    add("keyboard_brush", [box([0.085, 0.03, 0.022], (0, 0, 0.011), name="head"),
                           {"type": "capsule", "size": [0.007, 0.045], "pos": [0, 0.065, 0.009], "euler_deg": [90, 0, 0], "name": "handle"}],
        0.03, WHITE, pos=(-0.198, -0.075, 0))
    # Vaseline lip balm standing on its white base (photos B/00763, B/00960): blue cap with a domed top
    add("blue_stick", [{"type": "cylinder", "size": [0.0112, 0.007], "pos": [0, 0, 0.007], "name": "base", "rgba": [0.95, 0.95, 0.95, 1]},
                       {"type": "cylinder", "size": [0.0117, 0.024], "pos": [0, 0, 0.038], "name": "cap"},
                       {"type": "ellipsoid", "size": [0.0117, 0.0117, 0.0065], "pos": [0, 0, 0.062], "name": "dome"}],
        0.012, [0.1, 0.25, 0.75, 1], pos=(-0.285, 0.106, 0))
    for nm, c, yaw, rgba in (("candy_yellow", (-0.256, 0.153), 51, [0.95, 0.8, 0.15, 1]), ("candy_red", (-0.220, 0.127), 90, [0.85, 0.15, 0.15, 1]),
                             ("candy_pink", (-0.250, 0.088), 0, [0.9, 0.25, 0.5, 1])):
        # wrapped hard candy: oval body with the twisted wrapper ends lying flat (43-50 mm tip to tip)
        # pillow pack (photos B/00873, B/00900): 26 mm body, crimped flaps lifted a little at each end
        add(nm, [{"type": "ellipsoid", "size": [0.013, 0.0095, 0.0055], "pos": [0, 0, 0.0055], "name": "body"},
                 box([0.016, 0.017, 0.006], (0, 0, 0.003), name="core"),
                 box([0.009, 0.018, 0.0012], (-0.0195, 0, 0.0018), euler_deg=[0, 8, 0], name="end_l"),
                 box([0.009, 0.018, 0.0012], (0.0195, 0, 0.0018), euler_deg=[0, -8, 0], name="end_r")],
            0.006, rgba, "wrapper ends could be cloth", pos=(*c, 0), yaw=yaw)
    add("white_case", [{"type": "ellipsoid", "size": [0.08, 0.032, 0.0175], "pos": [0, 0, 0.0175]}], 0.06, WHITE,
        "identity unclear (glasses case?)", pos=(-0.812, 0.051, 0), yaw=-56)
    return free


def soft_and_hanging():
    out = []
    # depth: stitched edge circle centre (0.339, 0.207), r 98.3 mm, 6-8 mm high; the gel wrist cushion is
    # a lobe at the front left, about 19 mm high (photo B/02527)
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    outline = np.r_[np.c_[0.339 + 0.0983 * np.cos(t), 0.207 + 0.0983 * np.sin(t)],
                    [(0.265, 0.12), (0.272, 0.096), (0.29, 0.085), (0.33, 0.082), (0.37, 0.088), (0.40, 0.102)]]
    outline[:, 0] = np.maximum(outline[:, 0], 0.2475)  # its left edge meets the wrist rest's end (x 0.2465)
    pad = np.vstack([np.c_[outline, np.zeros(len(outline))], np.c_[outline, np.full(len(outline), PAD_TOP)]])
    cushion = [[0.330 + 0.055 * np.cos(a) * k, 0.122 + 0.032 * np.sin(a) * k, z] for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)
               for k, z in ((1.0, PAD_TOP), (0.85, 0.014), (0.6, 0.018), (0.3, 0.019))]
    out.append({"name": "mouse_pad", "class": "static", "pos": [0, 0, 0], "rgba": BLACK,
                "parts": [{"type": "mesh", "vertices": np.round(pad, 5).tolist(), "name": "pad"},
                          {"type": "mesh", "vertices": np.round(cushion, 5).tolist(), "name": "cushion", "rgba": [0.08, 0.08, 0.09, 1]}],
                "later": "foam; stays static (the gel cushion could be a soft body)"})
    out.append({"name": "charuco_paper", "class": "deformable", "pos": [0, 0, 0], "rgba": [0.85, 0.85, 0.85, 1],
                "parts": [box([0.297, 0.210, 0.0004], (0, 0, 0.0002), name="sheet"),
                          # 7 x 5 squares of 35 mm with the board's ArUco markers as a texture
                          box([0.245, 0.175, 0.0002], (0, 0, 0.0005), name="board", material="charuco", rgba=[1, 1, 1, 1], collide=False)],
                "later": "cloth/shell sheet"})
    out.append({"name": "lens_cloth", "class": "deformable", "pos": [0.234, -0.106, 0], "rgba": [0.88, 0.9, 0.93, 1],
                # square microfibre cloth lying flat with one tented fold in its right half (photos B/02299, B/02324)
                "parts": [box([0.14, 0.13, 0.0015], (0, 0, 0.00075), name="sheet"),
                          {"type": "ellipsoid", "size": [0.012, 0.026, 0.026], "pos": [0.02, 0.03, 0], "euler_deg": [0, 0, 15], "name": "fold_top"},
                          {"type": "ellipsoid", "size": [0.011, 0.022, 0.018], "pos": [0.03, -0.002, 0], "euler_deg": [0, 0, 25], "name": "fold_mid"},
                          {"type": "ellipsoid", "size": [0.009, 0.018, 0.010], "pos": [0.045, -0.027, 0], "euler_deg": [0, 0, 40], "name": "fold_end"}],
                "later": "cloth (crumpled microfibre, up to 2.5 cm high)"})
    for nm, c, yaw in (("note_riser_left", (-0.21, 0.383, 0.058), DESK_YAW), ("note_riser_right", (0.291, 0.357, 0.066), DESK_YAW),
                       ("note_dell", (0.554, 0.255, 0.132), -34.0)):
        out.append({"name": nm, "class": "deformable", "pos": list(c), "yaw_deg": yaw, "rgba": [0.6, 0.9, 0.8, 1],
                    "parts": [box([0.076, 0.001, 0.076])], "later": "cloth (sticky note, one edge glued)"})
    # AirPods Max in the smart case, standing on its cups with the case's back
    # leaning 8 deg onto the right partition (face x = 0.668) and the headband
    # arching up against the fabric. Dense cloud: case x 0.603-0.657, y -0.012..0.182,
    # top 0.12; band top 0.207. Parts are tilted about the line where the cups meet the desk.
    tilt, x0, yc = 8.0, 0.625, 0.085
    s, c = np.sin(np.radians(tilt)), np.cos(np.radians(tilt))
    on_tilt = lambda zl: (x0 + zl * s, zl * c)  # local height above the desk contact -> (x, z)
    cup_x, cup_z = on_tilt(0.051)
    flap_x, flap_z = on_tilt(0.095)
    arch = [(yc + 0.08 * np.cos(a), 0.125 + 0.072 * np.sin(a)) for a in np.radians([180, 150, 120, 90, 60, 30, 0])]
    band = [rod((0.652, *arch[i]), (0.652, *arch[i + 1]), 0.012, name=f"band{i + 1}") for i in range(len(arch) - 1)]
    stems = [rod((on_tilt(0.10)[0], y, 0.10), (0.652, y, 0.125), 0.008, name=f"stem_{side}", rgba=METAL)
             for side, y in (("l", yc - 0.08), ("r", yc + 0.08))]
    out.append({"name": "headphones", "class": "hanging", "pos": [0, 0, 0], "rgba": [0.17, 0.19, 0.24, 1],
                "parts": [{"type": "cylinder", "size": [0.047, 0.022], "pos": [cup_x, y, cup_z], "euler_deg": [0, 90 + tilt, 0],
                           "name": f"cup_{side}"} for side, y in (("l", yc - 0.048), ("r", yc + 0.048))]
                         + [box([0.044, 0.17, 0.05], (flap_x, yc, flap_z), euler_deg=[0, tilt, 0], name="case_flap")]
                         + stems + band,
                "later": "free rigid body (cups + band) leaning on the partition; headband slider and cup swivel as joints"})
    # dense cloud: tray x 0.633-0.665, y -0.240..-0.011, z 0.362-0.395; hook pegs every 4.3 cm
    # J hooks: the arm rises away from the plate and the tip turns up (photos B/03602, B/04035)
    hook_y = -0.016 - 0.043 * np.arange(6)
    hooks = sum(([rod((0.663, y, 0.337), (0.642, y, 0.345), 0.0025, name=f"hook{i + 1}_arm"),
                  rod((0.642, y, 0.345), (0.636, y, 0.355), 0.0025, name=f"hook{i + 1}_tip")] for i, y in enumerate(hook_y)), [])
    out.append({"name": "hook_shelf", "class": "static", "pos": [0, 0, 0], "rgba": WHITE, "solref": WIRE_SOLREF, "solimp": WIRE_SOLIMP,
                "parts": [box([0.032, 0.232, 0.033], (0.649, -0.1255, 0.3785), name="tray"),
                          box([0.012, 0.225, 0.03], (0.659, -0.1255, 0.350), name="bar")] + hooks,
                "later": "same; open tray with thin walls if objects are put in it"})
    out += airpods_chain(hook_y[2])
    return out


def airpods_chain(y, x=0.6485):
    """AirPods case hanging from hook 3 as linked free bodies: S-biner on the hook arm, split
    ring through the biner's lower loop and through the eyelet on the case's top. Loops
    alternate between the yz and xz planes so each passes through the next. Heights are
    set so each link rests on the one above (dense cloud: case z 0.205-0.265)."""
    rw, rr, re = 0.002, 0.0013, 0.0015       # wire radii: biner, ring, eyelet
    hl, a, R, Re = 0.031, 0.0075, 0.008, 0.004
    arm_z = 0.337 + (0.663 - x) / 0.021 * 0.008
    top = arm_z + 0.0025 + rw                # biner's top wire rests on the hook arm
    zb = top - hl                            # biner centre (two loops of wire height hl)
    bot = top - 2 * hl
    zr = bot + rw + rr - R                   # ring centre: its top wire rests on the biner's bottom wire
    ze = zr - R + rr + re - Re               # eyelet centre
    case_top = ze - Re - re + 0.0007
    metal = METAL
    stiff = {"solref": WIRE_SOLREF, "solimp": WIRE_SOLIMP}
    return [
        {"name": "carabiner", "class": "free", "pos": [x, y, zb], "mass": 0.008, "rgba": metal, **stiff,
         "parts": loop((0, 0, hl / 2), (a, hl / 2), rw, name="top") + loop((0, 0, -hl / 2), (a, hl / 2), rw, name="bottom"),
         "later": "same (rigid S-biner, gates closed)"},
        {"name": "key_ring", "class": "free", "pos": [x, y, zr], "mass": 0.003, "rgba": metal, **stiff,
         "parts": loop((0, 0, 0), (R, R), rr, plane="xz", n=14, name="ring"), "later": "same"},
        {"name": "airpods_case", "class": "free", "pos": [x, y, case_top - 0.030], "mass": 0.06, "rgba": [0.95, 0.95, 0.95, 1], **stiff,
         "parts": [box([0.024, 0.046, 0.060], name="case")]
                  + loop((0, 0, 0.030 + Re + re - 0.0007), (Re, Re), re, n=10, name="eyelet", rgba=[0.85, 0.87, 0.9, 1]),
         "later": "same"},
    ]


def electronics():
    return [
        {"name": "mini_pc", "class": "static", "pos": [-0.69, 0.377, 0], "rgba": [0.12, 0.12, 0.13, 1],
         "parts": [box([0.18, 0.22, 0.095], (0, 0, 0.0475))], "later": "same"},
        {"name": "power_brick", "class": "static", "pos": [-0.84, 0.46, 0], "yaw_deg": 30, "rgba": [0.1, 0.1, 0.1, 1],
         "parts": [box([0.15, 0.065, 0.035], (0, 0, 0.0175)), box([0.11, 0.035, 0.015], (0, 0, 0.0425), name="usb_hub", rgba=[0.3, 0.3, 0.33, 1])],
         "later": "same (approx position)"},
        {"name": "cables", "class": "visual", "pos": [0, 0, 0], "rgba": [0.05, 0.05, 0.05, 1],
         "parts": [rod((-0.69, 0.49, 0.03), (-0.66, 0.66, 0.02), 0.003, name="pc_back"),
                   rod((-0.84, 0.50, 0.04), (-0.78, 0.66, 0.02), 0.003, name="brick_back"),
                   rod((-0.80, 0.44, 0.05), (-0.62, 0.30, 0.15), 0.0025, name="hub_laptop"),
                   rod((-0.90, 0.38, 0.03), (-0.98, 0.20, 0.01), 0.003, name="to_sill"),
                   ],
         "later": "VBD rods in Newton (approx paths, visual only now)"},
    ]


def robot_pedestal(front_y, width=0.16, depth=0.14):
    # the PiPER base (y -0.263..-0.162) hangs off the front edge, so it stands on a
    # block from the floor up to the desk top, flush against the edge
    th = np.radians(DESK_YAW)
    n = np.array([-np.sin(th), np.cos(th)])  # desk inward normal
    c = np.array([0.0, front_y]) - n * depth / 2
    return {"name": "piper_pedestal", "class": "static", "pos": [c[0], c[1], 0], "yaw_deg": DESK_YAW, "rgba": [0.32, 0.33, 0.35, 1],
            "parts": [box([width, depth, -FLOOR_Z], (0, 0, FLOOR_Z / 2))],
            "later": "same (a real setup would clamp the PiPER to the desk edge instead)"}


SIZE_LEN = {"box": 3, "ellipsoid": 3, "sphere": 1, "cylinder": 2, "capsule": 2}
# Sliding friction against the desk. MuJoCo uses the larger value of the two geoms, so the
# environment gets a low 0.3 and each object brings its own; objects touching each other
# take the larger of the two. Torsional 2 mm (condim 4) keeps grasped items from spinning.
ENV_FRICTION = [0.3, 0.002, 0.0001]
FRICTION = {"keyboard": 0.5, "wrist_rest": 0.6, "mouse": 0.25, "notebook": 0.4, "tumbler": 0.5, "pen_green": 0.35,
            "pen_gray": 0.35, "pen_blue": 0.35, "car_key": 0.4, "power_bank": 0.4, "keyboard_brush": 0.4, "blue_stick": 0.4,
            "candy_yellow": 0.45, "candy_red": 0.45, "candy_pink": 0.45, "white_case": 0.4, "carabiner": 0.3, "key_ring": 0.3,
            "airpods_case": 0.35}
ROUND = {"pen_green", "pen_gray", "pen_blue"}  # rolling friction too (condim 6)


def contact_settings(objects):
    for o in objects:
        if o["class"] == "free":
            o.setdefault("friction", [FRICTION[o["name"]], 0.002, 0.0001])
            o.setdefault("condim", 6 if o["name"] in ROUND else 4)
        elif o["class"] != "visual":
            o.setdefault("friction", ENV_FRICTION)


def apply_astra(objects):
    """Replace parts with Astra's refined shapes (sim/astra/<name>.json from astra_shape.py).
    The pose is the packet frame, which is the measured pose for posed objects."""
    for o in objects:
        f = ROOT / "sim/astra" / f"{o['name']}.json"
        if not f.exists():
            continue
        a = json.loads(f.read_text())
        parts = []
        for p in a["parts"]:
            q = {"type": p["type"], "name": p["name"], "size": p["size"], "rgba": p["rgba"]}
            want = 1 if p["fromto"] else SIZE_LEN[p["type"]]
            if len(p["size"]) != want:
                raise ValueError(f"{o['name']}/{p['name']}: {p['type']} needs {want} sizes, got {p['size']}")
            if p["fromto"]:
                q["fromto"] = p["fromto"]
            else:
                q["pos"] = p["pos"]
                if any(p["euler_deg"]):
                    q["euler_deg"] = p["euler_deg"]
            parts.append(q)
        o.update(pos=a["frame"]["origin"], yaw_deg=a["frame"]["yaw_deg"], parts=parts, identity=a["identity"],
                 shape_source=f"astra {a['model']} round {a['round']}")


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "sim/scene_v1.json")
    front_y = -0.1643
    objects = ([desk_top()] + partitions() + monitors() + laptop() + electronics() + soft_and_hanging() + desk_items()
               + [robot_pedestal(front_y)])
    apply_astra(objects)
    contact_settings(objects)
    scene = {
        "frame": "desk frame: origin ChArUco board centre, X right, Y towards the monitors, Z up, metres",
        "robot": {"model": "agilex_piper (mujoco_menagerie c78175e)", "pos": [0.0, front_y - 0.04, 0.0], "yaw_deg": 90 + DESK_YAW,
                  "note": "front edge centre (confirmed by the user 2026-12-17), base on piper_pedestal at desk height"},
        # B/03245-03269 and B/03407-03529 are registered about 20 cm off in y (a ghost copy of the
        # headphones in sparse_desk_v3), so the headphone check uses B/03239 from just before that stretch
        "cameras": [{"name": n.replace("/", "_").replace(".jpg", ""), "image": n} for n in
                    ("A/00001.jpg", "A/02160.jpg", "A/00647.jpg", "A/01089.jpg", "B/03239.jpg", "B/03659.jpg")],
        "objects": objects,
        # the printed board itself (charuco/boards.json, drawn by OpenCV 4.13 like the print), path relative to sim/
        "materials": [{"name": "charuco", "texture": {"file": "textures/charuco_A4_7x5.png"}, "texrepeat": [1, 1]}],
    }
    out.write_text(json.dumps(scene, indent=1, default=lambda x: float(x)))
    counts = {}
    for o in objects + [c for o in objects for c in o.get("children", [])]:
        counts[o["class"]] = counts.get(o["class"], 0) + 1
    print(f"wrote {out}: {len(objects)} top-level objects, by class {counts}")


if __name__ == "__main__":
    main()
