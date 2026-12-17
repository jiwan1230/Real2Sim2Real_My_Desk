"""Astra shape pass for one object: build a view packet, ask Astra (Codex CLI on
the ChatGPT login) for a better primitive composition, and store the answer as
an override that make_scene_v1.py applies on top of the measured pose.

Packet (sim/astra/<object>/r<round>/):
    view_k.jpg   photo crops from the views that see the object best; left the
                 photo, right the same crop with the current model's silhouette
                 (red) and part boundaries (yellow)
    topdown.jpg  dense cloud seen from above in the object frame, 0.5 mm/px,
                 1 cm grid, current footprint in red; left colour, right height
    prompt.md    frame, measured size, current parts, view geometry, the task
    result.json  Astra's answer (also copied to sim/astra/<object>.json)

    python astra_shape.py mouse [--round 1] [--views 4] [--model gpt-6.3-astra] [--dry]

Views come from sparse_desk_v3 minus the mis-registered B stretches. Visibility
is a MuJoCo segmentation render of the scene without the robot, so other
modelled objects occlude as in the photo.
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pycolmap

import build_mjcf as bm
from topdown import read_points

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "recon/colmap/sparse_desk_v3"
CODEX = Path.home() / ".local/bin/codex"
GHOST = [(3245, 3269), (3407, 3529)]  # B frames registered ~20 cm off in y
MEASURE_NAME = {"white_case": "white_oval", "keyboard_brush": "brush"}
SCORE_SIZE, BIG_SIZE, CROP = (270, 480), (1080, 1920), 640
GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["identity", "parts", "notes"],
    "properties": {
        "identity": {"type": "string"},
        "notes": {"type": "string"},
        "parts": {"type": "array", "minItems": 1, "maxItems": 14, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["name", "type", "size", "pos", "euler_deg", "fromto", "rgba"],
            "properties": {
                "name": {"type": "string"},
                "type": {"type": "string", "enum": ["box", "cylinder", "capsule", "sphere", "ellipsoid"]},
                "size": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 3},
                "pos": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "euler_deg": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "fromto": {"type": "array", "items": {"type": "number"}, "maxItems": 6},
                "rgba": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            }}},
    },
}


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def scene_model(sc):
    """MuJoCo model of the scene objects only (no robot), with one movable probe camera."""
    xml = ['<mujoco model="packet">', '  <compiler angle="radian"/>',
           # no multisampling: blended edge pixels of thin parts decode to segment ids that do not exist
           f'  <visual><global offwidth="{BIG_SIZE[1]}" offheight="{BIG_SIZE[0]}"/><quality offsamples="0"/></visual>', "  <asset>"]
    xml += [f'    <mesh name="{n}" vertex="{bm.fmt(np.ravel(p["vertices"]))}"/>' for o in sc["objects"] for n, p in bm.mesh_parts(o)]
    xml += [f'    <material name="{mat["name"]}"/>' for mat in sc.get("materials", [])]  # untextured: only ids matter here
    xml += ["  </asset>", "  <worldbody>",
           '    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.7 0.7 0.7"/>',
           '    <camera name="probe" pos="0 0 1" fovy="45"/>']
    for o in sc["objects"]:
        xml += bm.body_xml(o)
    xml += ["  </worldbody>", "</mujoco>"]
    return mujoco.MjModel.from_xml_string("\n".join(xml))


def object_geoms(m, name):
    root = m.body(name).id
    bodies = {b for b in range(m.nbody) if any(a == root for a in ancestors(m, b))}
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]


def ancestors(m, b):
    while True:
        yield b
        if b == 0:
            return
        b = m.body_parentid[b]


def geom_corners(m, d, geoms):
    out = []
    for g in geoms:
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        loc = c + h * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        out.append(loc @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.vstack(out)


def geom_samples(m, d, g, n=48):
    """Points filling the geom's volume, in world coordinates."""
    c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
    ax = [np.linspace(c[i] - h[i], c[i] + h[i], n) for i in range(3)]
    p = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    s, t = m.geom_size[g], m.geom_type[g]
    T = mujoco.mjtGeom
    if t == T.mjGEOM_SPHERE:
        p = p[np.linalg.norm(p, axis=1) <= s[0]]
    elif t == T.mjGEOM_ELLIPSOID:
        p = p[((p / s) ** 2).sum(1) <= 1]
    elif t == T.mjGEOM_CYLINDER:
        p = p[(p[:, 0] ** 2 + p[:, 1] ** 2 <= s[0] ** 2) & (np.abs(p[:, 2]) <= s[1])]
    elif t == T.mjGEOM_CAPSULE:
        z = np.clip(p[:, 2], -s[1], s[1])
        p = p[(p[:, 0] ** 2 + p[:, 1] ** 2 + (p[:, 2] - z) ** 2) <= s[0] ** 2]
    elif t == T.mjGEOM_MESH:  # convex hull: inside every face plane (faces wind outwards)
        k = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        F = V[m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]]
        nrm = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0])
        p = p[(p @ nrm.T - (nrm * F[:, 0]).sum(1) <= 1e-9).all(1)]
    return p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def set_probe(m, d, img, cam):
    T = img.cam_from_world()
    R = T.rotation.matrix()
    Rw = R.T
    mat = np.stack([Rw[:, 0], -Rw[:, 1], -Rw[:, 2]], 1)  # MuJoCo camera: x right, y up, looks along -z
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.flatten())
    m.cam_pos[0], m.cam_quat[0] = -Rw @ T.translation, q
    m.cam_fovy[0] = math.degrees(2 * math.atan(cam.height / 2 / cam.params[0]))
    mujoco.mj_forward(m, d)
    return -Rw @ T.translation


def project(img, cam, P):
    T = img.cam_from_world()
    X = P @ T.rotation.matrix().T + T.translation
    f, cx, cy = cam.params[:3]
    return np.stack([f * X[:, 0] / X[:, 2] + cx, f * X[:, 1] / X[:, 2] + cy], 1), X[:, 2]


def is_ghost(name):
    if not name.startswith("B/"):
        return False
    k = int(Path(name).stem)
    return any(a <= k <= b for a, b in GHOST)


def object_frame(obj, corners, origin=None):
    if origin is not None:
        return np.array(origin, float), 0.0
    if any(abs(v) > 1e-9 for v in obj.get("pos", [0, 0, 0])) or obj["class"] == "free":
        return np.array(obj["pos"], float), float(obj.get("yaw_deg", 0))
    lo, hi = corners.min(0), corners.max(0)
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(lo[2], 0.0)]), 0.0


def parts_local(obj, origin, yaw):
    """Current parts expressed in the packet frame (same as the body frame for posed objects)."""
    body = np.array(obj.get("pos", [0, 0, 0]), float)
    Rb, Rf = rot_z(obj.get("yaw_deg", 0)), rot_z(yaw)
    out = []
    for p in obj["parts"]:
        q = dict(p)
        tf = lambda v: (Rf.T @ (body + Rb @ np.asarray(v, float) - origin)).round(5).tolist()
        if "fromto" in p:
            q["fromto"] = tf(p["fromto"][:3]) + tf(p["fromto"][3:])
        else:
            q["pos"] = tf(p.get("pos", [0, 0, 0]))
        if abs(obj.get("yaw_deg", 0) - yaw) > 1e-6:
            q["euler_deg"] = list(np.add(p.get("euler_deg", [0, 0, 0]), [0, 0, obj.get("yaw_deg", 0) - yaw]))
        out.append(q)
    return out


def square_crop(bbox, W, H, scale=2.0, min_side=160):
    x0, y0, x1, y1 = bbox
    side = int(min(max(max(x1 - x0, y1 - y0) * scale, min_side), W, H))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    ax = int(np.clip(cx - side // 2, 0, W - side))
    ay = int(np.clip(cy - side // 2, 0, H - side))
    return ax, ay, side


def build_packet(name, out, n_views, origin=None, round_no=1, frames=None, note=""):
    sc = json.loads((ROOT / "sim/scene_v1.json").read_text())
    obj = next(o for o in sc["objects"] if o["name"] == name)
    m = scene_model(sc)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geoms = object_geoms(m, name)
    corners = geom_corners(m, d, geoms)
    origin, yaw = object_frame(obj, corners, origin)
    centre = (corners.min(0) + corners.max(0)) / 2
    lut = np.full(m.ngeom, -1)
    lut[geoms] = np.arange(len(geoms))

    rec = pycolmap.Reconstruction(str(MODEL_DIR))
    small = mujoco.Renderer(m, *SCORE_SIZE)
    small.enable_segmentation_rendering()
    cands = []
    for img in rec.images.values():
        if is_ghost(img.name):
            continue
        cam = rec.cameras[img.camera_id]
        uv, z = project(img, cam, corners)
        if (z < 0.05).any():
            continue
        lo, hi = uv.min(0), uv.max(0)
        if hi[0] < 0 or hi[1] < 0 or lo[0] > cam.width or lo[1] > cam.height:
            continue
        C = set_probe(m, d, img, cam)
        small.update_scene(d, camera="probe")
        seg = small.render()
        mask = np.isin(seg[..., 0], geoms) & (seg[..., 1] == GEOM)
        # objects cut by the frame edge give misleading crops
        if mask.sum() < 30 or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            continue
        v = C - centre
        cands.append((int(mask.sum()), img.name, v / np.linalg.norm(v)))
    small.close()
    cands.sort(key=lambda c: -c[0])
    chosen = [c for c in cands if c[1] in frames] if frames else []
    if frames:
        cands = []
    while cands and len(chosen) < n_views:
        def score(c):
            if not chosen:
                return c[0]
            ang = min(math.degrees(math.acos(np.clip(c[2] @ s[2], -1, 1))) for s in chosen)
            return c[0] * min(1.0, ang / 35.0)
        best = max(cands, key=score)
        chosen.append(best)
        cands.remove(best)

    out.mkdir(parents=True, exist_ok=True)
    big = mujoco.Renderer(m, *BIG_SIZE)
    big.enable_segmentation_rendering()
    Rf = rot_z(yaw)
    views = []
    for k, (_, iname, _) in enumerate(chosen, 1):
        img = next(i for i in rec.images.values() if i.name == iname)
        cam = rec.cameras[img.camera_id]
        C = set_probe(m, d, img, cam)
        big.update_scene(d, camera="probe")
        seg = big.render()
        ids = np.where(seg[..., 1] == GEOM, seg[..., 0], -1)
        part = np.where(ids >= 0, lut[np.clip(ids, 0, None)], -1)
        mask = part >= 0
        ys, xs = np.nonzero(mask)
        ax, ay, side = square_crop((xs.min(), ys.min(), xs.max(), ys.max()), BIG_SIZE[1], BIG_SIZE[0])
        s = cam.width / BIG_SIZE[1]
        photo = cv2.imread(str(ROOT / "capture/frames" / iname))
        crop = cv2.resize(photo[int(ay * s):int((ay + side) * s), int(ax * s):int((ax + side) * s)], (CROP, CROP))
        pc = cv2.resize(part[ay:ay + side, ax:ax + side].astype(np.int16), (CROP, CROP), interpolation=cv2.INTER_NEAREST)
        ov = crop.copy()
        edge = np.zeros_like(pc, bool)
        edge[1:, :] |= pc[1:, :] != pc[:-1, :]
        edge[:, 1:] |= pc[:, 1:] != pc[:, :-1]
        inner = edge & (pc >= 0) & np.roll(pc >= 0, 1, 0) & np.roll(pc >= 0, 1, 1)
        ov[cv2.dilate(inner.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 230, 255)
        cnts, _ = cv2.findContours((pc >= 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnts, -1, (0, 0, 255), 2)
        sheet = np.hstack([crop, ov])
        cv2.putText(sheet, f"view {k}: {iname}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"view_{k}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        v = Rf.T @ (C - origin)
        dist = float(np.linalg.norm(C - centre))
        views.append({"file": f"view_{k}.jpg", "frame": iname,
                      "camera_in_object_frame_m": v.round(3).tolist(),
                      "azimuth_deg": round(math.degrees(math.atan2(v[1], v[0])), 1),
                      "elevation_deg": round(math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))), 1),
                      "distance_m": round(dist, 3),
                      "mm_per_crop_px": round(dist * 1000 / cam.params[0] * side * s / CROP, 3)})
    big.close()

    # top-down crop of the dense cloud in the object frame, with the model footprint
    loc_c = (corners - origin) @ Rf
    ext = np.abs(loc_c[:, :2]).max(0) + 0.03
    top = float(loc_c[:, 2].max())
    xyz, rgb = read_points(ROOT / "recon/dense/fused.ply")
    L = (xyz - origin) @ Rf
    sel = (np.abs(L[:, 0]) < ext[0]) & (np.abs(L[:, 1]) < ext[1]) & (L[:, 2] > -0.006) & (L[:, 2] < top + 0.04)
    L, rgb = L[sel], rgb[sel]
    res = 0.0005
    Wt, Ht = int(2 * ext[0] / res), int(2 * ext[1] / res)
    u = np.clip(((L[:, 0] + ext[0]) / res).astype(int), 0, Wt - 1)
    w = np.clip(((ext[1] - L[:, 1]) / res).astype(int), 0, Ht - 1)
    o = np.argsort(L[:, 2])
    col = np.full((Ht, Wt, 3), 35, np.uint8)
    col[w[o], u[o]] = rgb[o][:, ::-1]
    hz = np.full((Ht, Wt), np.nan)
    hz[w[o], u[o]] = L[o, 2]
    hmax = top + 0.01
    import matplotlib.cm as cm
    hc = (cm.turbo(np.clip(np.nan_to_num(hz, nan=0) / hmax, 0, 1))[:, :, :3] * 255).astype(np.uint8)[:, :, ::-1].copy()
    hc[np.isnan(hz)] = 35
    fp = np.zeros((Ht, Wt), np.uint8)
    for g in geoms:
        P = (geom_samples(m, d, g) - origin) @ Rf
        fu = np.clip(((P[:, 0] + ext[0]) / res).astype(int), 0, Wt - 1)
        fw = np.clip(((ext[1] - P[:, 1]) / res).astype(int), 0, Ht - 1)
        cv2.fillConvexPoly(fp, cv2.convexHull(np.stack([fu, fw], 1).astype(np.int32)), 1)  # each primitive projects convex
    cnts, _ = cv2.findContours(fp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for im in (col, hc):
        for gx in np.arange(math.ceil(-ext[0] * 100), ext[0] * 100 + 1e-9) / 100:
            x = int((gx + ext[0]) / res)
            cv2.line(im, (x, 0), (x, Ht), (0, 200, 200) if abs(gx) < 1e-9 else (0, 90, 90), 1)
        for gy in np.arange(math.ceil(-ext[1] * 100), ext[1] * 100 + 1e-9) / 100:
            y = int((ext[1] - gy) / res)
            cv2.line(im, (0, y), (Wt, y), (0, 200, 200) if abs(gy) < 1e-9 else (0, 90, 90), 1)
        cv2.drawContours(im, cnts, -1, (0, 0, 255), 2)
    sheet = np.hstack([col, hc])
    sc_ = min(3.0, 1400 / sheet.shape[1])
    sheet = cv2.resize(sheet, None, fx=sc_, fy=sc_)
    cv2.putText(sheet, f"top view, object frame: +x right, +y up, 1 cm grid, height 0-{hmax * 1000:.0f} mm",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(out / "topdown.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])

    meas = {}
    for f in ("recon/measure_v1.json", "recon/measure_small.json"):
        meas.update(json.loads((ROOT / f).read_text()))
    mm = meas.get(MEASURE_NAME.get(name, name))
    frame = {"origin": origin.round(5).tolist(), "yaw_deg": yaw}
    (out / "frame.json").write_text(json.dumps(frame))
    prompt = PROMPT.format(
        name=name, cls=obj["class"], origin=frame["origin"], yaw=yaw, later=obj.get("later", ""),
        measured=(f"dense cloud footprint {mm['long'] * 1000:.0f} x {mm['short'] * 1000:.0f} mm "
                  f"(includes about 5 mm of edge spread per side), top at {(mm['z_top'] - origin[2]) * 1000:.0f} mm above the frame origin"
                  if mm else "no separate measurement; use the top view"),
        parts=json.dumps(parts_local(obj, origin, yaw), indent=1),
        views="\n".join(f"- {v['file']} ({v['frame']}): camera at azimuth {v['azimuth_deg']} deg, elevation "
                        f"{v['elevation_deg']} deg, {v['distance_m']} m away; {v['mm_per_crop_px']} mm per crop pixel"
                        for v in views),
        round_note=("" if round_no == 1 else
                    f"\nThis is round {round_no}: the red silhouette and yellow boundaries show your previous answer "
                    "applied in the scene. Correct what still disagrees with the photos.\n") + (f"\nNote: {note}\n" if note else ""))
    (out / "prompt.md").write_text(prompt)
    return [out / v["file"] for v in views] + [out / "topdown.jpg"], prompt, frame


PROMPT = """You are refining one object of a real-to-sim MuJoCo scene of an office desk.
Object: {name} (scene class {cls}; later engine plan: {later}).
{round_note}
Object frame (metres): origin {origin} in the desk frame, rotated {yaw} deg about z. Axes: +z up; z = 0 is
the surface the object rests on. The desk frame has X to the right of the seated user, Y towards the
monitors. The object's position comes from the dense reconstruction, so keep its overall footprint centre
within about 5 mm of where the current model is; change the shape and the arrangement of parts.

Measured: {measured}.

Current parts (MuJoCo conventions, object frame):
{parts}

Images attached:
{views}
- topdown.jpg: the dense point cloud seen from straight above in the object frame (0.5 mm per pixel,
  1 cm grid, the brighter lines are x = 0 and y = 0), left colour, right height. Red outline: the current
  model's footprint. Dense points spread about 5 mm past real edges and are missing on black or shiny
  surfaces.
In each view image the left half is the photo, the right half is the same crop with the current model's
silhouette in red and its part boundaries in yellow, rendered from the photo's calibrated camera pose.

Task: return a primitive composition that matches the real object in every view as closely as you can
(silhouette within about 2 mm), for both appearance and grasping.
- Parts: box, cylinder, capsule, sphere, ellipsoid; at most 14. MuJoCo sizes: box half extents [hx, hy, hz];
  cylinder and capsule [radius, half_length] along the part's local z; sphere [r]; ellipsoid radii [rx, ry, rz].
- pos is the part centre in the object frame; euler_deg rotates the part about its own x, then y, then z
  (intrinsic, degrees). For a capsule or cylinder between two points you may instead give fromto
  [x1, y1, z1, x2, y2, z2] with size [radius]; otherwise use fromto [].
- The lowest point must sit at z = 0 (within 1 mm) and parts must not leave the measured footprint by more
  than a few millimetres.
- rgba per part from the photo (0-1 floats).
- identity: what the object actually is (brand or model if you can tell).
- notes: one or two sentences on what you changed and anything uncertain.
"""


def run_astra(files, prompt, out, model, effort):
    schema = out / "schema.json"
    schema.write_text(json.dumps(SCHEMA))
    cmd = [str(CODEX), "exec", "-m", model, "-s", "read-only", "--skip-git-repo-check", "-C", str(out),
           "-c", f"model_reasoning_effort={effort}", "-c", "approval_policy=never", "--output-schema", str(schema), "-o", str(out / "answer.txt")]
    for f in files:
        cmd += ["-i", str(f)]
    cmd += ["--", prompt]
    t = time.time()
    with open(out / "codex.log", "w") as log:
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"codex exit {rc} in {time.time() - t:.0f} s")
    if rc:
        raise SystemExit((out / "codex.log").read_text()[-2000:])
    return json.loads((out / "answer.txt").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--origin", type=float, nargs=3, help="frame origin for objects placed in world coordinates")
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--dry", action="store_true", help="build the packet only")
    ap.add_argument("--frames", nargs="+", help="use these views instead of choosing (for before/after checks)")
    ap.add_argument("--out", help="packet folder name instead of r<round>")
    ap.add_argument("--note", default="", help="extra hint for Astra, e.g. where the measurement is unreliable")
    args = ap.parse_args()
    out = ROOT / "sim/astra" / args.object / (args.out or f"r{args.round}")
    files, prompt, frame = build_packet(args.object, out, args.views, args.origin, args.round, args.frames, args.note)
    print(f"packet: {out} ({len(files) - 1} views)")
    if args.dry:
        return
    ans = run_astra(files, prompt, out, args.model, args.effort)
    result = {"object": args.object, "model": args.model, "effort": args.effort, "round": args.round,
              "frame": frame, **ans}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    shutil.copy(out / "result.json", ROOT / "sim/astra" / f"{args.object}.json")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
