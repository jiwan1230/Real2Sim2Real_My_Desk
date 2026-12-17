"""Astra review of the whole scene: render the desk from calibrated photo poses region by
region, put each render next to its photo with object names on it, and ask Astra which
objects disagree with the photos most and how to fix them. The answer is a ranked issue
list; shape issues then go to astra_shape.py one object at a time.

Packet (sim/astra/review/<out>/):
    region_<name>_<k>.jpg  left the photo crop, right the same crop rendered (robot hidden),
                           every object labelled at the middle of what is visible of it
    prompt.md, schema.json, answer.txt, codex.log, result.json

    python astra_review.py [--out r1] [--model gpt-6.3-astra] [--effort medium] [--dry]
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pycolmap

import astra_shape as ash

ROOT = Path(__file__).resolve().parents[1]
CROP = 768
# desk regions (centre, half size in metres) that together cover every object
REGIONS = {
    "left": ((-0.38, 0.25, 0.08), 0.24),  # laptop, stand, notebook, mini PC
    "centre": ((0.0, 0.32, 0.06), 0.24),  # keyboard, wrist rest, riser, monitor feet
    "right": ((0.36, 0.12, 0.05), 0.2),  # mouse and pad, pens, tumbler, cloth
    "front": ((-0.12, -0.04, 0.02), 0.2),  # candies, lip balm, brush, power bank, white case, ChArUco
    "partition": ((0.6, 0.0, 0.2), 0.2),  # headphones, hook shelf, AirPods case chain, car key
}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["issues", "missing", "summary"],
    "properties": {
        "summary": {"type": "string"},
        "missing": {"type": "array", "items": {"type": "string"}},
        "issues": {"type": "array", "maxItems": 20, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["object", "kind", "severity", "images", "problem", "fix"],
            "properties": {
                "object": {"type": "string"},
                "kind": {"type": "string", "enum": ["shape", "size", "position", "orientation", "colour", "resting", "missing_part"]},
                "severity": {"type": "integer", "minimum": 1, "maximum": 5},
                "images": {"type": "array", "items": {"type": "string"}},
                "problem": {"type": "string"},
                "fix": {"type": "string"},
            }}},
    },
}
PROMPT = """You are reviewing a real-to-sim MuJoCo scene of an office desk against photos of the real desk.
The scene will be used for a virtual PiPER robot arm to pick and place the objects, so what matters is
each object's outer shape and size (for grasping and contact), its pose on the desk, and its colour.

Images: each has the photo on the left and the same crop rendered from the photo's calibrated camera on
the right (the robot arm is hidden in the render). Every object in the render is labelled with its scene
name; use those names. Renders have no texture except the ChArUco board, so judge shape, size, pose and
colour, not texture.
{images}

Scene objects (name, class, current model):
{objects}

Classes: free = rigid body that falls and can be picked; static = fixed; hinge = laptop lid; hanging =
fixed, hung on the partition; deformable = fixed sheet for now; visual = no contact.

Task: list the discrepancies between photo and render that matter most, worst first (at most 20).
- object: scene name; kind: shape, size, position, orientation, colour, resting (floating, sunk or
  leaning wrongly) or missing_part; severity 1-5 (5 = clearly wrong for grasping or contact).
- images: the file names where it shows; problem: what differs, in mm or degrees when you can estimate it
  (use known object sizes, the 35 mm ChArUco squares and the 19 mm keyboard key pitch as scale).
- fix: a concrete change (dimension, offset, rotation, a part to add).
- missing: real objects in the photos that the scene does not have at all.
- summary: two sentences on the scene's overall state.
Do not report the robot arm, the textures, the monitor screens' content or the window view.
"""


def object_summary(o):
    kinds = {}
    for p in o["parts"]:
        kinds[p["type"]] = kinds.get(p["type"], 0) + 1
    shape = ", ".join(f"{n} {t}" for t, n in kinds.items())
    src = o.get("shape_source") or o.get("identity") or ""
    return f"- {o['name']} ({o['class']}): {shape}" + (f"; {src}" if src else "")


def pick_frames(rec, centre, half, n=2):
    """Frames that see the whole region box, closest first, then spread in azimuth."""
    c = np.array(centre)
    box = c + half * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.3, 0.3)])
    cands = []
    for img in rec.images.values():
        if ash.is_ghost(img.name):
            continue
        cam = rec.cameras[img.camera_id]
        uv, z = ash.project(img, cam, box)
        if (z < 0.1).any() or uv.min() < 0 or (uv[:, 0] > cam.width).any() or (uv[:, 1] > cam.height).any():
            continue
        T = img.cam_from_world()
        C = -T.rotation.matrix().T @ T.translation
        v = C - c
        # prefer the box filling the frame and a camera looking down at 35-70 degrees
        fill = (np.ptp(uv[:, 0]) * np.ptp(uv[:, 1])) / (cam.width * cam.height)
        elev = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
        cands.append((fill * (1.0 if 35 <= elev <= 70 else 0.6), img.name, v / np.linalg.norm(v)))
    cands.sort(key=lambda t: -t[0])
    chosen = []
    for cand in cands:
        if all(math.degrees(math.acos(np.clip(cand[2] @ s[2], -1, 1))) > 30 for s in chosen):
            chosen.append(cand)
        if len(chosen) == n:
            break
    return [c[1] for c in chosen]


def label(img, text, xy):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x, y = int(xy[0] - w / 2), int(xy[1])
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 255), 1, cv2.LINE_AA)


def build(out):
    sc = json.loads((ROOT / "sim/scene_v1.json").read_text())
    spec = mujoco.MjSpec.from_file(str(ROOT / "sim/desk_v1.xml"))
    spec.worldbody.add_camera(name="probe", pos=[0, 0, 1])
    for b in spec.bodies:  # the attached robot's geoms are unnamed: hide them by body
        if b.name.startswith("piper"):
            for g in b.geoms:
                g.rgba = [0, 0, 0, 0]
    spec.visual.quality.offsamples = 0
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    cam_id = m.camera("probe").id
    H, W = 1080, 1920
    r = mujoco.Renderer(m, H, W)
    # top-level object of every geom, for labels
    names = [o["name"] for o in sc["objects"]]
    top = np.full(m.ngeom, -1)
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        while b and m.body_parentid[b] and m.body(b).name not in names:
            b = m.body_parentid[b]
        if m.body(b).name in names:
            top[g] = names.index(m.body(b).name)
    rec = pycolmap.Reconstruction(str(ash.MODEL_DIR))
    by_name = {i.name: i for i in rec.images.values()}
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for region, (centre, half) in REGIONS.items():
        for k, fname in enumerate(pick_frames(rec, centre, half), 1):
            img = by_name[fname]
            cam = rec.cameras[img.camera_id]
            T = img.cam_from_world()
            Rw = T.rotation.matrix().T
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.stack([Rw[:, 0], -Rw[:, 1], -Rw[:, 2]], 1).flatten())
            m.cam_pos[cam_id], m.cam_quat[cam_id] = -Rw @ T.translation, q
            m.cam_fovy[cam_id] = math.degrees(2 * math.atan(cam.height / 2 / cam.params[0]))
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam_id)
            px = r.render()[:, :, ::-1].copy()
            r.enable_segmentation_rendering()
            r.update_scene(d, camera=cam_id)
            seg = r.render()
            r.disable_segmentation_rendering()
            ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
            obj = np.where(ids >= 0, top[np.clip(ids, 0, None)], -1)
            photo = cv2.resize(cv2.imread(str(ROOT / "capture/frames" / fname)), (W, H), interpolation=cv2.INTER_AREA)
            s = W / cam.width
            uv, z = ash.project(img, cam, np.array([centre]))
            hpx = min(int(half / z[0] * cam.params[0] * s * 1.15), H // 2)
            x0 = int(np.clip(uv[0, 0] * s - hpx, 0, W - 2 * hpx))
            y0 = int(np.clip(uv[0, 1] * s - hpx, 0, H - 2 * hpx))
            sl = (slice(y0, y0 + 2 * hpx), slice(x0, x0 + 2 * hpx))
            a = cv2.resize(photo[sl], (CROP, CROP), interpolation=cv2.INTER_AREA)
            b = cv2.resize(px[sl], (CROP, CROP), interpolation=cv2.INTER_AREA)
            oc = cv2.resize(obj[sl].astype(np.int16), (CROP, CROP), interpolation=cv2.INTER_NEAREST)
            for i, nm in enumerate(names):
                ys, xs = np.nonzero(oc == i)
                if len(xs) < 150 or sc["objects"][i]["class"] == "visual" or nm in ("desk_top", "floor"):
                    continue
                j = np.argmin((xs - np.median(xs)) ** 2 + (ys - np.median(ys)) ** 2)  # a visible pixel near the middle
                label(b, nm, (xs[j], ys[j]))
            sheet = np.hstack([a, b])
            fn = f"region_{region}_{k}.jpg"
            cv2.putText(sheet, f"{fn}  ({fname})", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imwrite(str(out / fn), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            files.append((out / fn, fname, region))
    r.close()
    prompt = PROMPT.format(
        images="\n".join(f"- {f.name}: {reg} region, frame {fn}" for f, fn, reg in files),
        objects="\n".join(object_summary(o) for o in sc["objects"] if o["class"] != "visual"))
    (out / "prompt.md").write_text(prompt)
    return [f for f, _, _ in files], prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="r1")
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--dry", action="store_true", help="build the packet only")
    args = ap.parse_args()
    out = ROOT / "sim/astra/review" / args.out
    files, prompt = build(out)
    print(f"packet: {out} ({len(files)} images)")
    if args.dry:
        return
    ash.SCHEMA = SCHEMA  # run_astra writes the module's schema
    ans = ash.run_astra(files, prompt, out, args.model, args.effort)
    (out / "result.json").write_text(json.dumps({"model": args.model, "effort": args.effort, **ans}, indent=1))
    for i in sorted(ans["issues"], key=lambda i: -i["severity"]):
        print(f"[{i['severity']}] {i['object']:16s} {i['kind']:12s} {i['problem']}\n      fix: {i['fix']}")
    print("missing:", ans["missing"])
    print("summary:", ans["summary"])


if __name__ == "__main__":
    main()
