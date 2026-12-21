"""Video of a whole truth-free pick and hang (loop_hang_eval --truth-free, one branch, K by default: the loop curve
from the pick, the insertion scorer) from four views at once, each frame labelled with the step:

    wide view (loop_video's)  | object close-up, from the carry the hook
    wrist D435i ("wrist")     | top D435i ("top")

Writes per seed, in --out:

    <variant>_<seed>.mp4     the whole episode, 1280 x 720, H.264, real time
    <variant>_<seed>.json    loop_hang_eval's result for that scene
    <variant>_<seed>.npz     the kept states (--render-only renders them again; --sim-only keeps them only)

    python pick_hang_video.py --variant key --seeds 820003 820009 --out ../sim/render_v1/video
"""
import argparse
import json
import multiprocessing as mp
import os

import cv2
import mujoco
import numpy as np

import key_pick_eval as pe
import key_skill as ks
import loop_hang as lh
import loop_hang_eval as he
import perception as pc
from loop_video import Recorder, cameras, mp4, outcome, put

PW, PH = 640, 360                                                 # one panel
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS
PICK = {"scene": "0 the object dropped on the desk", "look": "1 look: wrist camera views, SAM3 fits the loop", "approach": "2 pick: approach",
        "descend": "2 pick: descend", "close": "2 pick: close the fingers", "lift": "2 pick: lift", "hold": "2 pick: lift"}
CARRY = "3 carry to the hook (planned from the pick's loop curve)"
THREAD = "4 thread the hook through the loop"
RELEASE = "5 let go, back out"
HOME = "6 home: still hanging 5 s later?"
FOLLOW = 0.35, 300, -35                                          # object close-up: distance, azimuth, elevation
HOOK = ([0.0, 0.0, 0.0], 0.35, 330, -20)                          # hook close-up (loop_video.cameras): beside the arm
VIEWS = ("wide view", "hook close-up", "wrist camera (D435i)", "top camera (D435i)")


class Tagged(Recorder):
    """loop_video's Recorder, each kept state with the step it was in (stage when set, else the arm's phase)."""

    def __init__(self, m, d, arm):
        super().__init__(m, d, arm)
        self.arm, self.stage, self.tags = arm, None, []

    def grab(self):
        super().grab()
        self.tags.append(self.stage or PICK.get(getattr(self.arm, "phase", ""), ""))


def tag_hang(rec):
    """The hang's steps from loop_hang's own calls: carry(), then threaded() after the threading moves, then the
    first hung() after backing out."""
    carry, threaded, hung = lh.carry, lh.threaded, lh.hung

    def carry_(*a, **k):
        rec.stage = CARRY
        q = carry(*a, **k)
        rec.stage = THREAD
        return q

    def threaded_(*a, **k):
        if rec.stage == THREAD:
            rec.stage = RELEASE
        return threaded(*a, **k)

    def hung_(*a, **k):
        if rec.stage == RELEASE:
            rec.stage = HOME
        return hung(*a, **k)
    lh.carry, lh.threaded, lh.hung = carry_, threaded_, hung_


def simulate(seed, rec):
    rec.stage, rec.states, rec.tags, rec.n = None, [], [], 0
    rec.arm.phase = "scene"
    rec.on = True
    rec.grab()
    try:
        res = he.episode(seed)
    finally:
        rec.on = False
    return res, rec.states, rec.tags


def frames_of(m, states, tags, hook, title):
    """The 2 x 2 grid per kept state. The close-up follows the object (smoothed) through the pick, then shows the
    hook."""
    m.geom_rgba[m.geom_bodyid == m.body("top_cam").id, 3] = 0     # the top camera's column stands in the wide view
    wide, hook_cam = cameras(hook, close=HOOK)
    follow = mujoco.MjvCamera()
    follow.distance, follow.azimuth, follow.elevation = FOLLOW
    body = m.body("car_key").id
    r, dr = mujoco.Renderer(m, PH, PW), mujoco.MjData(m)
    out, look = [], None
    for s, tag in zip(states, tags):
        mujoco.mj_setState(m, dr, s, FULL)
        mujoco.mj_forward(m, dr)
        look = dr.xipos[body].copy() if look is None else 0.85 * look + 0.15 * dr.xipos[body]
        follow.lookat[:] = look
        close = follow if tag[:1] in "012" else hook_cam
        views = []
        for cam, name in zip((wide, close, "wrist", "top"), VIEWS):
            r.update_scene(dr, camera=cam)
            v = np.ascontiguousarray(r.render())
            put(v, name if cam is not follow else "object close-up", (10, PH - 14), 0.6)
            views.append(v)
        f = np.concatenate([np.concatenate(views[:2], 1), np.concatenate(views[2:], 1)], 0)
        f[:76] = (f[:76] * 0.55).astype(np.uint8)                 # a dark band under the labels
        put(f, title, (12, 30), 0.75)
        put(f, tag, (12, 62), 0.75)
        out.append(f)
    r.close()
    return out


def ending(frames, r, secs=2.0):
    last = frames[-1].copy()
    text, col = outcome(r)
    if r.get("after"):
        text = "hung: still on the hook after 5 s at home" if r.get("home5") else "hung, but fell off within 5 s"
    for c, t in (((0, 0, 0), 6), (col, 2)):
        cv2.putText(last, text, (12, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, t, cv2.LINE_AA)
    return frames + [last] * int(30 * secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--branch", default="K")
    ap.add_argument("--model", default="data/key_kp_drop/model.pt")
    ap.add_argument("--scorer", default="data/loops/grasp_scorer_loop.pkl")
    ap.add_argument("--insert-scorer", default="data/loops/insert_scorer.pkl")
    ap.add_argument("--render-only", action="store_true", help="render the kept states again")
    ap.add_argument("--sim-only", action="store_true", help="keep the states, render later (no ffmpeg here)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.environ["LOOP_VARIANT"] = a.variant
    os.environ["INSERT_SCORER"] = str(ks.ROOT / a.insert_scorer)
    he.BRANCHES = [a.branch]
    base = lambda seed: os.path.join(a.out, f"{a.variant}_{seed}")
    if a.render_only:
        m = ks.load().m
    else:
        sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill")
        ready = mp.Event()
        mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start()
        if not ready.wait(600):
            raise SystemExit("SAM3 server did not start")
        pe.init(str(ks.ROOT / a.model), None, "wide", "drop", True, sam, str(ks.ROOT / a.scorer), None, True)
        m = pe.W["m"]
        rec = Tagged(m, pe.W["d"], pe.W["arm"])
        tag_hang(rec)
    for seed in a.seeds:
        if a.render_only:
            z = np.load(base(seed) + ".npz", allow_pickle=True)
            states, tags, res = list(z["states"]), [str(t) for t in z["tags"]], json.loads(str(z["res"]))
        else:
            res, states, tags = simulate(seed, rec)
            json.dump(res, open(base(seed) + ".json", "w"), indent=1, default=str)
            np.savez_compressed(base(seed) + ".npz", states=np.array(states), tags=np.array(tags),
                                res=json.dumps(res, default=str))
        r = res.get(a.branch)
        print(f"{a.variant} {seed}: picked {res.get('picked')}, {a.branch} {outcome(r)[0] if r else '-'}, "
              f"{len(states)} frames", flush=True)
        if a.sim_only or not states or "hook" not in res:
            continue
        title = f"{a.variant}  seed {seed}  hook {res['hook']}  (no simulator truth: SAM3 + fitted loop)"
        frames = frames_of(m, states, tags, res["hook"], title)
        mp4(ending(frames, r) if r else frames, base(seed) + ".mp4", crf=26)


if __name__ == "__main__":
    main()
