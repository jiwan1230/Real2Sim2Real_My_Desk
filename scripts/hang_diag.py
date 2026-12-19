"""Branch A of key_hang_eval (true shelf, ring measured in the hand) on given seeds, recording every step: the jaw
gap, the TCP's distance to the ring's wire, the ring's turn in the hand since the lift, and which part of
hang_key was running (its log lines). Prints where each key was lost.

    MUJOCO_GL=egl python hang_diag.py "[300009, 300013]" out.json [--reg big] [--truth-free]
"""
import argparse
import json
import os
import sys

import numpy as np

import key_hang_eval as he
import key_pick_eval as pe
import key_skill as ks
import piper_hang_demo as hang
from hang_test import ring_frame


class Rec:
    def __init__(self):
        self.rows, self.mark = [], "start"

    def step(self, arm, q_ref, grip):
        m, d = arm.m, arm.d
        p, R = arm.tcp()
        c, n = ring_frame(m, d)
        v = p - c
        h = v @ n
        wire = float(np.hypot(np.linalg.norm(v - h * n) - ks.RING_R, h))
        if int(round(d.time / 0.02)) != int(round((d.time - m.opt.timestep) / 0.02)):   # every 20 ms
            self.rows.append((round(d.time, 3), self.mark, round((d.qpos[6] - d.qpos[7]) * 1e3, 2), round(wire * 1e3, 1),
                              (R.T @ n).round(3).tolist(), round(float(d.xpos[m.body("car_key").id][2]), 4)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds")
    ap.add_argument("out")
    ap.add_argument("--reg", default="big")
    ap.add_argument("--truth-free", action="store_true")
    args = ap.parse_args()
    sam = None
    if args.truth_free:
        import multiprocessing as mp
        import perception as pc
        sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill")
        ready = mp.Event()
        mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start()
        ready.wait(600)
    he.init(str(ks.ROOT / "data/key_kp_drop/model.pt"), "near", "stand", True, sam, he.REG_BIG if args.reg == "big" else he.REG)
    he.BRANCHES = {"A": he.BRANCHES["A"]}
    arm = pe.W["arm"]
    real = hang.hang_key
    res = []
    for seed in json.loads(args.seeds):
        rec = Rec()

        def logged(*a, **k):                                   # perceive() resets arm.logger, so set it here
            k["log"] = lambda s: setattr(rec, "mark", s[:48])
            arm.logger = rec
            return real(*a, **k)
        hang.hang_key = logged
        out = he.episode(seed)
        arm.logger = None
        rows = rec.rows
        i0 = next((i for i, r in enumerate(rows) if r[1].startswith("grasped")), len(rows))
        lost = next((r for r in rows[i0:] if r[3] > 6), None)
        a = out.get("A", {})
        print(seed, "after", a.get("after"), "plan_failed", a.get("plan_failed"), "| lost at", lost and lost[:4], flush=True)
        res.append({"seed": seed, "A": a, "rows": rows})
    hang.hang_key = real
    json.dump(res, open(args.out, "w"))


if __name__ == "__main__":
    main()
