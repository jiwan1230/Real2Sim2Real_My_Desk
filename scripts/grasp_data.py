"""Training data for the grasp scorer: on each dropped-key scene, perceive the ring and the key (truth-free, with
the calibration error, as in key_pick_eval), list every pinch candidate (key_pick_eval.candidates) with its
features, then run each one from the same state (approach, descend, close, lift, 1 s hold) and label it with the
simulator: held or not. Features come from perception only; the label is the only use of the simulator's truth.

--loop (with --variant): any loop object (loop_objects.py), perceived by key_pick_eval's --loop (SAM3 "loop" masks
and the shape-free curve fit), candidates along the curve, with their loop features (key_pick_eval.LOOP_FEATURES).

    MUJOCO_GL=egl python grasp_data.py --seed0 760000 --scenes 150 --out data/key_kp_drop/grasp_data_a.json
    MUJOCO_GL=egl python grasp_data.py --loop --variant box_heavy --seed0 800000 --scenes 80 --max-cands 20 --out data/loops/grasp_box_heavy.json
"""
import argparse
import json
import os
from multiprocessing import Pool

import mujoco
import numpy as np

import key_pick_eval as pe
import key_skill as ks
import perception as pc
from hang_test import ring_frame

MAX_CANDS = 40


def run(seed):
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    try:
        out, est = pe.perceive(seed, True)
    except AssertionError:
        return {"seed": seed, "error": "perceive"}
    if est is None:
        return {"seed": seed, **{k: out.get(k) for k in ("rejected", "not_found", "look_unreachable")}}
    ce, ne, c0, desk_z, q, _ = est
    head = {"seed": seed, "variant": os.environ.get("LOOP_VARIANT", "key"), "ring_state": out["ring_state"], "elev_true": out["elev_true"],
            "elev_fit": out["elev_fit"], "restage": out["restage"], "rms_px": out["rms_px"], "axis_err_deg": out["axis_err_deg"],
            "top_err_mm": out["top_err_mm"], **{k: out[k] for k in ("curve_err_mm", "perimeter_ratio") if k in out}}
    curve = pe.W.get("curve")
    if pe.W["loop"] and (curve is None or out["rms_px"] > pe.LOOP_ABSTAIN_PX):
        return {**head, "abstain": True}
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    z0 = ring_frame(m, d)[0][2]
    reach = np.linalg.norm(curve - ce, axis=1).max() if curve is not None else ks.RING_R
    occ = pe.W["occ"].without(ce, reach + 0.008)
    arm.occ = occ
    cands = pe.candidates(arm, ce, ne, q, desk_z, curve=curve)
    rng = np.random.default_rng(seed)
    if len(cands) > MAX_CANDS:
        cands = [cands[i] for i in sorted(rng.choice(len(cands), MAX_CANDS, replace=False))]
    rows = []
    for x in cands:
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        arm.reset_counts()
        near = arm.near(np.r_[[q + s * (x["q_up"] - q) for s in np.linspace(0, 1, 21)], x["down"]])
        try:
            pe.execute(arm, q, x["q_up"], x["down"], hold_s=1.0)
            ok, ok_top = pe.held(m, d, arm, z0), pe.held(m, d, arm, z0, top=True)
        except AssertionError:
            ok = ok_top = False
        rows.append({"rim": x["rim"], "turn": x["turn"], "tilt": x["tilt"], "sgn": x["sgn"], "feat": x["feat"].round(4).tolist(), "near": len(near),
                     "loop_feat": None if x["loop_feat"] is None else x["loop_feat"].round(4).tolist(),
                     "held": bool(ok), "held_top": bool(ok_top), "gap_mm": round((d.qpos[6] - d.qpos[7]) * 1e3, 2),
                     "robot_hit": sorted(arm.robot_hit)})
    return {**head, "cands": rows}


def main():
    global MAX_CANDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=760000)
    ap.add_argument("--scenes", type=int, default=150)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--ring", default="drop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--max-cands", type=int, default=MAX_CANDS)
    args = ap.parse_args()
    MAX_CANDS = args.max_cands                                   # the workers fork with it
    if args.variant:
        os.environ["LOOP_VARIANT"] = args.variant
    import multiprocessing as mp
    sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill")
    ready = mp.Event()
    mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start()
    if not ready.wait(600):
        raise SystemExit("SAM3 server did not start")
    with Pool(args.workers, initializer=pe.init, initargs=(str(ks.ROOT / "data/key_kp_drop/model.pt"), None, "wide",
                                                         args.ring, True, sam, None, None, args.loop)) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(run, range(args.seed0, args.seed0 + args.scenes))):
            res.append(r)
            if i % 10 == 9:
                json.dump(res, open(ks.ROOT / args.out, "w"))
                print(f"{i + 1} scenes, {sum(len(x.get('cands', [])) for x in res)} candidates, "
                      f"{sum(c['held'] for x in res for c in x.get('cands', []))} held", flush=True)
    json.dump(res, open(ks.ROOT / args.out, "w"))
    run_ = [x for x in res if x.get("cands") is not None]
    print(f"done: {len(run_)} scenes run, {sum(len(x['cands']) for x in run_)} candidates, any held in "
          f"{sum(any(c['held'] for c in x['cands']) for x in run_)} scenes")


if __name__ == "__main__":
    main()
