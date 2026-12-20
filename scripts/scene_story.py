"""Media for the Notion page on building the scene (sim/render_v1/notion/story/): how far plain RGB video gets.

    orbit   one camera path around the desk, three panels: SfM points with the capture paths, dense MVS points,
            the MuJoCo scene (robot hidden) -> scene_orbit.mp4, plus the dense panel alone as scene_dense.gif
    still   bird's-eye view of the dense points with the two capture paths -> scene_paths.png
    xfade   photo / render cross-fades at COLMAP frames -> scene_xfade.gif / .mp4
    strips  one object across its versions, same photo view each time (mouse, headphones) -> strip_*.png

    MUJOCO_GL=egl python scene_story.py [orbit] [still] [xfade] [strips]
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pycolmap
from PIL import Image, ImageDraw, ImageFont

from topdown import read_ply

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sim/render_v1/notion/story"
MODEL = ROOT / "recon/colmap/sparse_desk_v3"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
A_COL, B_COL = (235, 104, 52), (42, 120, 214)            # capture paths: A wide video, B close-up video
BG = (26, 26, 25)


def font(size):
    return ImageFont.truetype(BOLD, size)


def label(img, text, xy=(12, 8), size=22, fill=(255, 255, 255), shadow=True):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    if shadow:
        dr.text((xy[0] + 1, xy[1] + 1), text, font=font(size), fill=(0, 0, 0))
    dr.text(xy, text, font=font(size), fill=fill)
    return np.asarray(im).copy()


def look(eye, target):
    """OpenCV camera axes (x right, y down, z forward) as columns, looking from eye at target, z up."""
    f = np.subtract(target, eye)
    f = f / np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f], 1)


def splat(P, C, eye, R, fpx, W, H, r=0, bg=BG):
    """Nearest point per pixel (z-buffer by sorting); r > 0 draws (2r+1)^2 squares."""
    pc = (P - eye) @ R
    k = pc[:, 2] > 0.05
    pc, C = pc[k], C[k]
    u = np.round(fpx * pc[:, 0] / pc[:, 2] + W / 2).astype(np.int64)
    v = np.round(fpx * pc[:, 1] / pc[:, 2] + H / 2).astype(np.int64)
    z = pc[:, 2]
    if r:
        off = np.array([(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)])
        u = (u[:, None] + off[:, 0]).ravel()
        v = (v[:, None] + off[:, 1]).ravel()
        z = np.repeat(z, len(off))
        C = np.repeat(C, len(off), 0)
    k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    idx, z, C = v[k] * W + u[k], z[k], C[k]
    o = np.lexsort((z, idx))
    first = np.r_[True, idx[o][1:] != idx[o][:-1]]
    img = np.empty((H * W, 3), np.uint8)
    img[:] = bg
    img[idx[o][first]] = C[o][first]
    return img.reshape(H, W, 3)


def paths(img, centres, eye, R, fpx, scale=1.0, dot=3):
    """Draw the two capture paths (camera centres in frame order) onto an image."""
    H, W = img.shape[:2]
    for pts, col in ((centres["A"], A_COL), (centres["B"], B_COL)):
        pc = (pts - eye) @ R
        ok = pc[:, 2] > 0.1                                          # behind or at the viewer: not drawn
        z = np.where(ok, pc[:, 2], 1.0)
        uv = np.stack([fpx * pc[:, 0] / z + W / 2 / scale, fpx * pc[:, 1] / z + H / 2 / scale], 1) * scale
        uv = np.round(np.clip(uv, -1e4, 1e4)).astype(np.int32)
        for i in range(len(uv) - 1):
            if ok[i] and ok[i + 1]:
                cv2.line(img, tuple(uv[i]), tuple(uv[i + 1]), tuple(int(c * 0.7) for c in col), 1, cv2.LINE_AA)
        for p in uv[ok]:
            cv2.circle(img, tuple(p), dot, col, -1, cv2.LINE_AA)
    return img


def load_points():
    rec = pycolmap.Reconstruction(str(MODEL))
    sp = np.array([p.xyz for p in rec.points3D.values()])
    sc = np.array([p.color for p in rec.points3D.values()], np.uint8)
    cen = {"A": [], "B": []}
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        T = im.cam_from_world()
        cen[im.name[0]].append(-T.rotation.matrix().T @ T.translation)
    cen = {k: np.array(v) for k, v in cen.items()}
    dp, dc = read_ply(ROOT / "recon/dense/fused.ply")
    print(f"points: sparse {len(sp)}, dense {len(dp)} (before the crop)")
    keep = lambda p: (p[:, 2] > -0.08) & (np.abs(p[:, 0]) < 1.3) & (p[:, 1] > -0.7) & (p[:, 1] < 1.4)
    k1, k2 = keep(sp), keep(dp)
    return sp[k1], sc[k1], dp[k2], dc[k2].astype(np.uint8), cen


def scene_model(extra_cam=True):
    spec = mujoco.MjSpec.from_file(str(ROOT / "sim/desk_v1.xml"))
    spec.worldbody.add_camera(name="probe", pos=[0, 0, 1])
    m = spec.compile()
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    robot = [b for b in range(m.nbody) if m.body(b).name.startswith("piper")]
    m.geom_rgba[np.isin(m.geom_bodyid, robot), 3] = 0          # not in the photos
    mujoco.mj_forward(m, d)
    return m, d


def set_cam(m, d, eye, R, fpx, H):
    cid = m.camera("probe").id
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([R[:, 0], -R[:, 1], -R[:, 2]], 1).flatten())
    m.cam_pos[cid], m.cam_quat[cid] = eye, q
    m.cam_fovy[cid] = math.degrees(2 * math.atan(H / 2 / fpx))
    mujoco.mj_forward(m, d)
    return cid


def mp4(frames, path, fps=30, crf=24):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                          "-preset", "slow", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def gif(frames, path, fps=12, width=None, colors=128):
    h, w = frames[0].shape[:2]
    sc = f"scale={width}:-2:flags=lanczos," if width else ""
    vf = (f"{sc}split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
          "[b][p]paletteuse=dither=bayer:bayer_scale=4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-vf", vf, str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def orbit(n=240, W=480, H=360, target=(-0.1, 0.3, 0.08), dist=1.6, elev=34, sweep=65):
    sp, sc, dp, dc, cen = load_points()
    m, d = scene_model()
    ren = mujoco.Renderer(m, H, W)
    fpx = (H / 2) / math.tan(math.radians(25))
    frames, dense = [], []
    titles = [f"1. SfM: 사진 {sum(len(v) for v in cen.values())}장의 카메라 자세 + 점 22.7만 개",
              "2. Dense MVS: 점 268만 개", "3. MuJoCo 장면 (물체 42개)"]
    for i in range(n):
        th = math.radians(sweep * math.sin(2 * math.pi * i / n))
        e = math.radians(elev)
        eye = np.add(target, dist * np.array([math.cos(e) * math.sin(th), -math.cos(e) * math.cos(th), math.sin(e)]))
        R = look(eye, target)
        a = splat(sp, sc, eye, R, fpx * 2, W * 2, H * 2, r=1)
        a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
        a = paths(a, cen, eye, R, fpx, dot=2)
        b = splat(dp, dc, eye, R, fpx * 1.5, int(W * 1.5), int(H * 1.5))
        b = cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA)
        cid = set_cam(m, d, eye, R, fpx, H)
        ren.update_scene(d, camera=cid)
        c = ren.render().copy()
        dense.append(paths(b.copy(), cen, eye, R, fpx, dot=2))
        panels = [label(x, t, size=17) for x, t in zip((a, b, c), titles)]
        frames.append(np.hstack([np.pad(p, ((0, 0), (0, 4 if j < 2 else 0), (0, 0)), constant_values=252)
                                 for j, p in enumerate(panels)]))
        if i % 40 == 0:
            print("orbit", i, flush=True)
    ren.close()
    mp4(frames, OUT / "scene_orbit.mp4")
    gif([label(f, "RGB 영상만으로 만든 점 268만 개, 주황 A 전체 영상, 파랑 B 근접 영상", size=15) for f in dense[::3]],
        OUT / "scene_dense.gif", fps=12, colors=160)
    print("wrote scene_orbit.mp4, scene_dense.gif")


def still(W=1600, H=1000):
    _, _, dp, dc, cen = load_points()
    eye, target = np.array([-0.12, -1.35, 2.05]), np.array([-0.15, -0.12, 0.15])
    R = look(eye, target)
    fpx = (H / 2) / math.tan(math.radians(25))
    img = splat(dp, dc, eye, R, fpx * 1.5, int(W * 1.5), int(H * 1.5))
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    front = np.array([-0.1, 0.3, 0.08]) + 1.6 * np.array([0, -math.cos(math.radians(34)), math.sin(math.radians(34))])
    Rf = look(front, [-0.1, 0.3, 0.08])
    f2 = 450 / math.tan(math.radians(25))
    clean = splat(dp, dc, front, Rf, f2 * 1.5, 1800, 1350)
    Image.fromarray(cv2.resize(clean, (1200, 900), interpolation=cv2.INTER_AREA)).save(OUT / "dense_front.png")
    img = paths(img, cen, eye, R, fpx, dot=4)
    img = label(img, f"주황: A 책상 전체 영상 ({len(cen['A'])}장)", (20, 16), 30, A_COL)
    img = label(img, f"파랑: B 근접 영상 ({len(cen['B'])}장)", (20, 56), 30, B_COL)
    Image.fromarray(img).save(OUT / "scene_paths.png")
    print("wrote scene_paths.png")


def xfade(frames=("A/00001.jpg", "A/02160.jpg", "B/03286.jpg", "B/01268.jpg"), W=768, H=432, hold=16, fade=10):
    m, d = scene_model()
    ren = mujoco.Renderer(m, 1080, 1920)
    rec = pycolmap.Reconstruction(str(MODEL))
    by = {i.name: i for i in rec.images.values()}
    out = []
    for name in frames:
        img = by[name]
        cam = rec.cameras[img.camera_id]
        T = img.cam_from_world()
        Rw = T.rotation.matrix().T
        cid = set_cam(m, d, -Rw @ T.translation, Rw, cam.params[0] * 1080 / cam.height, 1080)
        ren.update_scene(d, camera=cid)
        r = cv2.resize(ren.render(), (W, H), interpolation=cv2.INTER_AREA)
        p = cv2.resize(cv2.imread(str(ROOT / "capture/frames" / name))[:, :, ::-1], (W, H), interpolation=cv2.INTER_AREA)
        P, Rr = label(p, f"사진 {name}", size=22), label(r, "시뮬레이션 렌더 (같은 카메라 자세)", size=22)
        seq = [P] * hold + [(P * (1 - t) + Rr * t).astype(np.uint8) for t in np.linspace(0, 1, fade)] + [Rr] * hold \
            + [(Rr * (1 - t) + P * t).astype(np.uint8) for t in np.linspace(0, 1, fade)]
        out += seq
    ren.close()
    gif(out, OUT / "scene_xfade.gif", fps=12, width=640)
    mp4(out, OUT / "scene_xfade.mp4", fps=12)
    print("wrote scene_xfade.gif/.mp4")


def find_crop(photo, crop, small=160):
    """Where a saved square packet crop sits in the full photo: (x, y, side) in photo pixels."""
    g = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    t = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (small, small), interpolation=cv2.INTER_AREA)
    best = (-1, 0, 0, 0)
    for side in range(240, min(g.shape), 6):
        f = small / side
        r = cv2.matchTemplate(cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), t, cv2.TM_CCOEFF_NORMED)
        _, v, _, loc = cv2.minMaxLoc(r)
        if v > best[0]:
            best = (v, round(loc[0] / f), round(loc[1] / f), side)
    return best


def outline_now(obj, frame, box):
    """The current scene's object drawn like astra_shape.build_packet (red silhouette, yellow part borders) on the
    photo crop box = (x, y, side) in photo pixels."""
    import astra_shape as A
    sc = json.loads((ROOT / "sim/scene_v1.json").read_text())
    m = A.scene_model(sc)
    d = mujoco.MjData(m)
    geoms = A.object_geoms(m, obj)
    lut = np.full(m.ngeom, -1)
    lut[geoms] = np.arange(len(geoms))
    rec = pycolmap.Reconstruction(str(MODEL))
    img = next(i for i in rec.images.values() if i.name == frame)
    cam = rec.cameras[img.camera_id]
    A.set_probe(m, d, img, cam)
    big = mujoco.Renderer(m, *A.BIG_SIZE)
    big.enable_segmentation_rendering()
    big.update_scene(d, camera="probe")
    seg = big.render()
    big.close()
    ids = np.where(seg[..., 1] == A.GEOM, seg[..., 0], -1)
    part = np.where(ids >= 0, lut[np.clip(ids, 0, None)], -1)
    s = cam.width / A.BIG_SIZE[1]
    x, y, side = (round(v / s) for v in box)
    photo = cv2.imread(str(ROOT / "capture/frames" / frame))
    crop = cv2.resize(photo[box[1]:box[1] + box[2], box[0]:box[0] + box[2]], (A.CROP, A.CROP), interpolation=cv2.INTER_AREA)
    pc = cv2.resize(part[y:y + side, x:x + side].astype(np.int16), (A.CROP, A.CROP), interpolation=cv2.INTER_NEAREST)
    edge = np.zeros_like(pc, bool)
    edge[1:, :] |= pc[1:, :] != pc[:-1, :]
    edge[:, 1:] |= pc[:, 1:] != pc[:, :-1]
    inner = edge & (pc >= 0) & np.roll(pc >= 0, 1, 0) & np.roll(pc >= 0, 1, 1)
    crop[cv2.dilate(inner.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (0, 230, 255)
    cnts, _ = cv2.findContours((pc >= 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(crop, cnts, -1, (0, 0, 255), 2)
    return crop


def strips():
    """One object across its versions on one photo view: the right halves of the saved Astra packets (that round's
    model outline on the photo), then the scene as it is now, drawn the same way on the last packet's crop."""
    A = ROOT / "sim/astra"
    sets = {
        "mouse": [("B/02576.jpg", [("mouse/r1/view_2.jpg", "처음: 타원체 1개"), ("mouse/r2/view_1.jpg", "Astra 1차 후"),
                                   ("mouse/final/view_1.jpg", "Astra 2차 후"), (None, "지금: depth에 맞춘 돔")]),
                  ("B/02625.jpg", [("mouse/r1/view_3.jpg", "처음: 타원체 1개"), ("mouse/r2/view_3.jpg", "Astra 1차 후"),
                                   ("mouse/final/view_2.jpg", "Astra 2차 후"), (None, "지금: depth에 맞춘 돔")])],
        "headphones": [("B/03286.jpg", [("headphones/r2/view_1.jpg", "Astra 1차 후"), ("headphones/r3/view_1.jpg", "2차 후"),
                                        ("headphones/r4/view_1.jpg", "3차 후"), ("headphones/after_r4/view_1.jpg", "4차 후"),
                                        ("headphones/after_r5/view_1.jpg", "5차 후 (dense 치수 힌트)"),
                                        (None, "지금 (밴드 곡선화)")])],
    }
    T = 400
    for obj, rows in sets.items():
        out = []
        for frame, items in rows:
            photo = cv2.imread(str(ROOT / "capture/frames" / frame))
            last = cv2.imread(str(A / items[-2][0]))
            h = last.shape[0]
            score, *box = find_crop(photo, last[:, :h])
            print(obj, frame, "crop", box, f"match {score:.3f}")
            tiles = [label(cv2.resize(last[:, :h], (T, T), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy(),
                           f"사진 {frame}", (10, T - 40), 22)]
            for f, t in items:
                im = cv2.imread(str(A / f))[:, h:] if f else outline_now(obj, frame, box)
                tiles.append(label(cv2.resize(np.ascontiguousarray(im), (T, T), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                                   .copy(), t, (10, T - 40), 22))
            gap = np.full((T, 6, 3), 252, np.uint8)
            out.append(np.hstack(sum([[t, gap] for t in tiles], [])[:-1]))
        sheet = np.vstack(sum([[r, np.full((6, r.shape[1], 3), 252, np.uint8)] for r in out], [])[:-1])
        Image.fromarray(sheet).save(OUT / f"strip_{obj}.png")
        print("wrote", f"strip_{obj}.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["still", "xfade", "strips", "orbit"]:
        globals()[name]()
