"""Privileged pinch on drop-scene seeds with contact logging: what each finger touches in each phase (approach,
descend, close, lift, hold), where the top wire sits in the TCP frame when each phase starts, and the jaw gap.

    MUJOCO_GL=egl python pinch_diag.py data/key_kp_drop/eval2_drop_truthfree_calib.json out.json [--workers 12]
"""
import argparse
import json
from multiprocessing import Pool

import mujoco
import numpy as np

import key_pick_eval as pe
import key_skill as ks
from hang_test import ring_frame, ring_geoms


class Rec:
    """arm.logger stand-in: contacts per phase and a snapshot when a phase starts."""

    def __init__(self, m):
        self.ring = set(ring_geoms(m)[1])
        kb = m.body("car_key").id
        self.fob = {b for b in range(m.nbody) if m.body_rootid[b] == kb} - {m.body("car_key_ring").id}
        self.slot = m.body("car_key_ring").id
        self.touch, self.snap, self.phase = {}, {}, None

    def step(self, arm, q_ref, grip):
        m, d = arm.m, arm.d
        if arm.phase != self.phase:
            self.phase = arm.phase
            p, R = arm.tcp()
            c, n = ring_frame(m, d)
            top = ks.landmarks(c, n)[0]
            self.snap[arm.phase] = {"top_tcp_mm": (R.T @ (top - p) * 1e3).round(1).tolist(),
                                    "slot_tcp_mm": (R.T @ (d.xpos[self.slot] - p) * 1e3).round(1).tolist(),
                                    "axis_tcp": (R.T @ n).round(2).tolist(), "gap_mm": round((d.qpos[6] - d.qpos[7]) * 1e3, 2),
                                    "approach_from_down_deg": round(float(np.degrees(np.arccos(-R[2, 2]))), 1)}
        seen = self.touch.setdefault(arm.phase, {})
        for c in d.contact[:d.ncon]:
            for g, h in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g in arm.finger_geoms:
                    bh = m.geom_bodyid[h]
                    other = ("ring" if h in self.ring else "fob" if bh in self.fob else "desk" if bh in arm.desk
                             else m.body(m.body_rootid[bh]).name)
                    k = m.body(m.geom_bodyid[g]).name[-1] + ":" + other
                    seen[k] = seen.get(k, 0) + 1


def run(seed):
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    out, est = pe.perceive(seed, True)
    if est is None:
        return out
    ce, ne, c0, desk_z, q, _ = est
    c, n = ring_frame(m, d)
    rec = Rec(m)
    arm.logger, arm.occ = rec, None
    arm.reset_counts()
    ok = pe.pick(arm, c, n, q, -1.0)
    arm.logger = None
    return {"seed": seed, "state": out["ring_state"], "elev": round(out["elev_true"], 1), "planned": ok, "cand": arm.candidate,
            "held": bool(ok and pe.held(m, d, arm, c[2])), "gap_mm": round((d.qpos[6] - d.qpos[7]) * 1e3, 2),
            "touch": rec.touch, "snap": rec.snap}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--states", default="stand,tilt,flat")
    args = ap.parse_args()
    src = [r for r in json.load(open(args.src)) if r.get("ring_state") in args.states.split(",")]
    with Pool(args.workers, initializer=pe.init, initargs=(str(ks.ROOT / "data/key_kp_drop/model.pt"), None, "wide", "drop",
                                                         True, None)) as pool:
        res = pool.map(run, [r["seed"] for r in src], chunksize=1)
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"{sum(r.get('held', False) for r in res)}/{len(res)} held")


if __name__ == "__main__":
    main()
