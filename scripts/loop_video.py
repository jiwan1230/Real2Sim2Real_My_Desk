"""Video of one loop_hang_eval scene (privileged pick, the grasp scorer): the pick, then the hang in each branch
from the same held state, the wide view and the hook's profile side by side, labelled. Writes

    <out>_<branch>.mp4    the pick, then that branch's hang (H.264, plays in a browser)
    <out>_cmp.mp4         the branches' hangs stacked, started together (when there are two or more)
    <out>_<branch>.gif    that branch's hang, 2x speed, small (for pages that show GIFs inline)
    <out>.json            each branch's result (loop_hang.run_hang's keys)

Branches as loop_hang_eval: A (hang_key's insertion), F (fixed order), L (the insertion scorer's pick).

    python loop_video.py --variant key_big_ring --seed 890003 --branches A,L --out sim/render_v1/notion/big_ring_890003
"""
import argparse
import json
import os
import pickle
import subprocess

import cv2
import mujoco
import numpy as np

H, W_ = 540, 480                                                  # one view
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS
WIDE = ([0.33, -0.12, 0.17], 0.95, 62, -20)                       # piper_hang_demo's wide view
CLOSE = ([0.0, 0.0, 0.0], 0.25, 60, -20)                           # offset from the hook tip, distance, azimuth, elevation
LABEL = {"A": "A: default insertion (hang_key's)", "F": "F: default, else the next in fixed order",
         "L": "L: insertion scorer's pick", "C": "C: loop curve from the pick"}


class Recorder:
    """Keeps the simulator state every 1/30 s of simulated time while on (arm.step wrapped), to render afterwards
    from any camera (render)."""

    def __init__(self, m, d, arm):
        self.m, self.d = m, d
        self.size = mujoco.mj_stateSize(m, FULL)
        self.states, self.on, self.n = [], False, 0
        self.every = max(1, round(1 / (30 * m.opt.timestep)))
        step = arm.step

        def wrapped(q_ref, grip):
            step(q_ref, grip)
            if self.on:
                self.n += 1
                if self.n % self.every == 0:
                    self.grab()
        arm.step = wrapped

    def grab(self):
        s = np.empty(self.size)
        mujoco.mj_getState(self.m, self.d, s, FULL)
        self.states.append(s)

    def take(self):
        s, self.states, self.n = self.states, [], 0
        return s


def cameras(hook, wide=WIDE, close=CLOSE):
    """The wide view and the hook close-up (lookat, distance, azimuth, elevation; the close-up's lookat is the
    hook's tip region)."""
    y = -0.016 - 0.043 * (hook - 1)
    out = []
    for lookat, dist, az, el in (wide, ([0.625 + close[0][0], y + close[0][1], 0.335 + close[0][2]], *close[1:])):
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, dist, az, el
        out.append(cam)
    return out


def render(m, states, cams, text=""):
    m.geom_rgba[m.geom_bodyid == m.body("top_cam").id, 3] = 0     # the top camera's column stands in the wide view
    r, dr = mujoco.Renderer(m, H, W_), mujoco.MjData(m)
    frames = []
    for s in states:
        mujoco.mj_setState(m, dr, s, FULL)
        mujoco.mj_forward(m, dr)
        views = []
        for cam in cams:
            r.update_scene(dr, camera=cam)
            views.append(r.render().copy())
        f = np.concatenate(views, axis=1)
        put(f, text, (12, 32))
        frames.append(f)
    r.close()
    return frames


def put(img, text, org, scale=0.8):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def outcome(r):
    """What happened, from run_hang's result (lost: the first phase the pinch was more than 8 mm off the wire)."""
    lost = r.get("lost") or ""
    if "plan_failed" in r:
        return "no plan", (200, 200, 200)
    if r.get("after"):
        return "hung (2 s at home)", (80, 220, 80)
    if lost == "rise":
        return "slipped out while lifting", (240, 90, 80)
    if lost in ("aside", "carry"):
        return "slipped out during the carry", (240, 90, 80)
    if lost.startswith("way"):
        return "slipped out while threading", (240, 90, 80)
    if r.get("placed"):
        return "fell off after the hand left", (240, 90, 80)
    return ("came off at release" if r.get("carried") else "missed the hook"), (240, 90, 80)


def ending(frames, r, secs=1.5):
    """The last frame held, the result written on it."""
    last = frames[-1].copy() if frames else np.zeros((H, 2 * W_, 3), np.uint8)
    text, col = outcome(r)
    cv2.putText(last, text, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(last, text, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)
    return frames + [last] * int(30 * secs)


def mp4(frames, path, crf=27):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                          "-preset", "slow", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def gif(frames, path, width=560, speed=2.0, fps=12):
    h, w = frames[0].shape[:2]
    vf = (f"setpts=PTS/{speed},fps={fps},scale={width}:-2:flags=lanczos,split[a][b];"
          "[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", "30", "-i", "-", "-vf", vf, path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def simulate(a):
    """Runs the scene; returns the model, the kept states (pick, then each branch's hang) and the results."""
    import key_pick_eval as pe
    import key_skill as ks
    import loop_hang as lh
    import loop_hang_eval as he
    from hang_test import loop_points, ring_frame
    pe.init(str(ks.ROOT / "data/key_kp_drop/model.pt"), None, "wide", "drop", True, None, str(ks.ROOT / a.scorer), None, True)
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    body = m.body("car_key").id
    hook = he.HOOKS[a.seed % len(he.HOOKS)]
    rec = Recorder(m, d, arm)
    assert ks.random_scene(m, d, np.random.default_rng(a.seed), place="wide", ring="drop", physics=True), "scene rejected"
    q = d.qpos[:6].copy()
    ce, ne = ring_frame(m, d)
    desk_z = ks.desk_height(m, d, pe.W["views"], ce)
    plan = pe.choose(arm, ce, ne, q, -1.0, pe.fob_points_true(m, d), loop_points(m, d)[0])
    assert plan is not None, "no grasp"
    rec.on = True
    rec.grab()
    q = pe.execute(arm, q, *plan)
    rec.on = False
    states = {"pick": rec.take()}
    res = {"variant": a.variant, "seed": a.seed, "hook": hook, "picked": bool(pe.held(m, d, arm, ce[2]))}
    print(f"{a.variant} {a.seed}: picked {res['picked']}")
    if not res["picked"]:
        return m, states, res
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    scorer = pickle.load(open(ks.ROOT / a.insert_scorer, "rb"))
    for name in a.branches.split(","):
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        arm.reset_counts()
        p, R = arm.tcp()
        P_hand, body_hand = lh.loop_in_hand(loop_points(m, d)[0], p, R), R.T @ (d.xipos[body] - p)
        rec.on = True
        rec.grab()
        try:
            if name == "A":
                r = lh.hang_held(m, d, arm, hook, q, P_hand, body_hand, desk_z, pe.GRIP)
            else:
                lifts = lh.lift_paths(arm, q, desk_z)
                hp, info = lh.choose_insertion(m, d, arm, hook, P_hand, body_hand, lifts, scorer if name == "L" else None, seed=a.seed)
                r = {**lh.run_hang(m, d, arm, hook, q, hp, pe.GRIP), "choice": info}
        except (AssertionError, ValueError) as e:
            r = {"carried": False, "placed": False, "after": False, "plan_failed": str(e)[:80]}
        rec.on = False
        states[name] = rec.take()
        res[name] = {k: v for k, v in r.items() if isinstance(v, (bool, int, float, str, list, dict))}
        print(f"  {name}: {outcome(r)[0]}")
    return m, states, res


def probe(m, states, hook, out):
    """A sheet of candidate close-up cameras (rows) at five moments of the first branch's hang (columns)."""
    cands = [([0.007, 0, 0.007], 0.15, 100, -15), ([0, 0, 0], 0.30, 30, -5), ([0, 0, 0], 0.30, 45, 10),
             ([0, 0, 0], 0.25, 60, -20), ([0, 0, -0.01], 0.28, 15, 0), ([0, -0.02, 0], 0.30, 135, -10),
             ([0, 0, -0.02], 0.30, 20, 25)]
    hang = next(v for k, v in states.items() if k != "pick")
    idx = np.linspace(0.3, 0.95, 5) * (len(hang) - 1)
    rows = []
    for c in cands:
        cam = cameras(hook, close=c)[1]
        fr = render(m, [hang[int(i)] for i in idx], [cam], f"{c[1]:.2f} az {c[2]} el {c[3]}")
        rows.append(np.concatenate(fr, 1))
    wide = [WIDE, ([0.45, -0.10, 0.25], 0.75, 40, -18), ([0.40, -0.15, 0.22], 0.85, 75, -25)]
    for w in wide:
        fr = render(m, [hang[int(i)] for i in idx], [cameras(hook, wide=w)[0]], f"wide {w[1]} az {w[2]}")
        rows.append(np.concatenate(fr, 1))
    sheet = np.concatenate(rows, 0)
    cv2.imwrite(out, cv2.resize(sheet[:, :, ::-1], None, fx=0.3, fy=0.3), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--branches", default="A,L")
    ap.add_argument("--scorer", default="data/loops/grasp_scorer_loop.pkl")
    ap.add_argument("--insert-scorer", default="data/loops/insert_scorer.pkl")
    ap.add_argument("--close", type=float, nargs=6, default=None, help="close-up: dx dy dz distance azimuth elevation")
    ap.add_argument("--probe", action="store_true", help="only a sheet of candidate cameras")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["LOOP_VARIANT"] = a.variant
    kept = f"{a.out}_states.npz"
    if os.path.exists(kept):                                      # simulated before: render only
        import key_skill as ks
        m = ks.load().m
        z = np.load(kept, allow_pickle=True)
        states = {k: list(z[k]) for k in z.files if k != "res"}
        res = json.loads(str(z["res"]))
    else:
        m, states, res = simulate(a)
        np.savez_compressed(kept, res=json.dumps(res, default=str), **{k: np.array(v) for k, v in states.items()})
        json.dump(res, open(f"{a.out}.json", "w"), indent=1, default=str)
    hook = res["hook"]
    if a.probe:
        probe(m, states, hook, f"{a.out}_probe.jpg")
        return
    close = (list(a.close[:3]), *a.close[3:]) if a.close else CLOSE
    cams = cameras(hook, close=close)
    pick = render(m, states["pick"], cams, f"{a.variant}  pick")
    hangs = {}
    for name in [k for k in states if k != "pick"]:
        frames = ending(render(m, states[name], cams, f"{a.variant}  {LABEL[name]}"), res[name])
        hangs[name] = frames
        mp4(pick + frames, f"{a.out}_{name}.mp4")
        if not a.no_gif:
            gif(frames, f"{a.out}_{name}.gif")
        idx = np.linspace(0, len(frames) - 1, 8).astype(int)
        sheet = np.concatenate([np.concatenate([frames[i] for i in idx[:4]], 1), np.concatenate([frames[i] for i in idx[4:]], 1)], 0)
        cv2.imwrite(f"{a.out}_{name}.jpg", cv2.resize(sheet[:, :, ::-1], None, fx=0.4, fy=0.4), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not hangs:
        mp4(ending(pick, {"after": False}), f"{a.out}_pick.mp4")
    if len(hangs) > 1:
        n = max(len(f) for f in hangs.values())
        rows = [f + [f[-1]] * (n - len(f)) for f in hangs.values()]
        mp4([np.concatenate(fs, 0) for fs in zip(*rows)], f"{a.out}_cmp.mp4", crf=29)


if __name__ == "__main__":
    main()
