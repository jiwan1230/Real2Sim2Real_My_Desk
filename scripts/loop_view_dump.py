"""Wrist look images of one loop object (LOOP_VARIANT, loop_objects.py) with its loop drawn from sim truth, for
testing loop perception that knows nothing of the object (SAM3 prompts, a curve fit). The skill's own looks
(key_pick_eval.perceive, coarse key from the GT mask), dropped object, no hand-eye error.

Saved per view: the RGB image, the wrist camera (K, R, t), the loop centreline (world, N_SEG points in order) and
projected (px), the wire radius (m, and px at the loop's depth), and the coarse object centre the looks aimed at.

    MUJOCO_GL=egl python loop_view_dump.py --variant disc --seeds 3 --out data/loops/views_disc.npz
"""
import argparse
import os

import numpy as np

import loop_objects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(loop_objects.VARIANTS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=790000)
    ap.add_argument("--model", default="data/key_kp_drop/model.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["LOOP_VARIANT"] = a.variant
    import key_pick_eval as pe
    import key_skill as ks
    from hang_test import loop_points
    pe.init(str(ks.ROOT / a.model), None, "wide", ring="drop", physics=True)
    W = pe.W
    m, d, views = W["m"], W["d"], W["views"]
    render, shots, coarse = views.render, [], ks.coarse_key

    def coarse_key(*args, **kw):                                 # keep where the looks aimed
        W["c0"] = coarse(*args, **kw)
        return W["c0"]
    ks.coarse_key = coarse_key

    def wrist(dd, cam):
        out = render(dd, cam)
        if cam == "wrist":
            c = ks.camera(m, d, "wrist")
            P, r = loop_points(m, d)
            uv, z = ks.project(c, P)
            shots.append(dict(rgb=out[0], K=c[0], R=c[1], t=c[2], uv=uv, r_px=c[0][0] * r / np.median(z), seed=seed,
                              state=ks.ring_state(m, d), P=P, r=r, c0=W["c0"]))
        return out
    views.render = wrist
    for seed in range(a.seed0, a.seed0 + a.seeds):
        rec, _ = pe.perceive(seed, calib=False)
        print(seed, {k: rec.get(k) for k in ("rejected", "look_unreachable", "ring_state", "rms_px")}, len(shots), flush=True)
    np.savez_compressed(ks.ROOT / a.out, rgb=np.array([s["rgb"] for s in shots]), K=np.array([s["K"] for s in shots]),
                        R=np.array([s["R"] for s in shots]), t=np.array([s["t"] for s in shots]),
                        uv=np.array([s["uv"] for s in shots]), r_px=np.array([s["r_px"] for s in shots]),
                        seed=np.array([s["seed"] for s in shots]), state=np.array([s["state"] for s in shots]),
                        P=np.array([s["P"] for s in shots]), r=np.array([s["r"] for s in shots]), c0=np.array([s["c0"] for s in shots]))


if __name__ == "__main__":
    main()
