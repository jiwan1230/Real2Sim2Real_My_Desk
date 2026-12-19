"""Pick with the failure monitor in the loop (key_monitor.KeyMonitor, ReKep-style path constraints), truth-free:
the robot judges its grasp from its own jaw gap and, when it sees it, the fob (SAM3 + depth, wrist or top camera), and
backs off as the monitor says: a missed grasp re-locates the key (S2: coarse key, looks, ring fit) and tries again;
a confirmed drop goes back to S0 the same way; three failures abort. The simulator's state only scores the run.

--drop: once the grasp is confirmed, the pads' and the ring's friction is cut to 2 % for the rest of the hold (a slip the
pads cannot stop), restored before the retry, to measure drop detection and recovery.

    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 python key_pick_monitor.py \\
        --place wide --ring drop --physics --calib --model data/key_kp_drop/model.pt --scenes 100 --workers 12 [--drop]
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
import piper_hang_demo as hang
from hang_test import ring_frame
from key_monitor import KeyMonitor, MonitorCfg, Obs

# the fob hangs below the pinched ring, so it rises far less than the TCP: judge the lift after 40 mm and ask the
# fob for 12 % of it, not Astra's default 60 % of a 15 mm test lift; after the lift the fob hangs under the fingers,
# out of the wrist camera and hidden from the top camera by the arm (fob_view, seed 750001), so the jaw gap alone
# decides when the fob is not seen (1.2-2.6 mm = the 1.8 mm wire; empty jaws -0.4 mm, the housing 15 mm)
CFG = MonitorCfg(lift_mm=40.0, lift_fraction=0.12, fob_required=False)
DT = 0.05                                                       # monitor rate during the hold (20 Hz)


def jaw_gap(d):
    return float(d.qpos[6] - d.qpos[7])


def fob_seen(m, d, arm, calib):
    """Fob centre as the robot believes it: SAM3 "key fob" + depth in the wrist camera, else the top camera (the arm
    may hide it there), whichever finds it with the higher score, within 12 cm of the TCP in xy."""
    near_tcp = lambda xy: np.linalg.norm(xy - arm.tcp()[0][:2]) < 0.12
    best = (None, 0.0)
    for name in ("wrist", "top"):
        rgb, depth, _ = pe.W["views"].render(d, name)
        K, R, t = ks.camera(m, d, name)
        if calib and name == "wrist":
            dR, dt, f = pe.W["cam_err"]
            K, R, t = K * np.r_[f, f, 1, 1], R @ dR, t + R @ dt
        elif calib:
            R, t = R @ pe.W["top_err"][0], t + pe.W["top_err"][1]
        k = pc.key_from_top(pe.W["sam"], rgb, depth, (K, R, t), region=near_tcp, text=pe.KEY_TEXT, threshold=pe.KEY_TH)
        if k and k["score"] > best[1]:
            best = (k["c"], k["score"])
    return best


def obs(m, d, arm, stage, calib, t0, see_fob=True):
    p, R = arm.tcp()
    fob, conf = fob_seen(m, d, arm, calib) if see_fob else (None, 0.0)
    return Obs(t=d.time - t0, stage=stage, tcp_pos=p, tcp_R=R, jaw_gap=jaw_gap(d), jaw_cmd_closed=True,
               ring_c=None, ring_n=None, ring_conf=0.0, fob_c=fob, fob_conf=conf, hook_index=None, hook_occupied=None, hung=None)


def pick_monitored(m, d, arm, mon, est, sam_score, calib, drop, rec):
    """pe.pick() (pe.choose()) with the monitor and a straight-up lift: returns the monitor's reason ("held", "grasp_missed",
    "dropped", ...). The fob reference is the top camera's key centroid from step 1 (on the desk, before the
    grasp), the ring reference the fitted ring; neither is re-observed in the hand (no in-hand ring head yet), so
    during the hold only the jaw gap speaks."""
    ce, ne, c0, desk_z, q, _ = est
    plan = pe.choose(arm, ce, ne, q, desk_z)
    if plan is None:
        return "no_plan"
    q_up, down = plan
    rec.update(candidate=arm.candidate, rim_turn=arm.rim_turn, score=arm.score, crowded=len(arm.plan_near))
    t0 = d.time
    q = arm.move(np.array([q, q_up]), 2.5, pe.W["aperture"])
    q = arm.move(down, 1.2, pe.W["aperture"])
    arm.hold(q, 0.6, pe.W["aperture"], pe.GRIP)
    arm.hold(q, 0.4, pe.GRIP)
    o = obs(m, d, arm, "S3_pinch", calib, t0, see_fob=False)
    o.ring_c, o.ring_n, o.ring_conf = ce, ne, 1.0
    o.fob_c, o.fob_conf = c0, sam_score
    mon.set_reference(o, target_hook=5)
    p, R = arm.tcp()
    try:
        lift = arm.line(p, R, p + [0, 0, 0.06], R, q)
    except AssertionError:                                      # straight up out of reach: back up the descent
        lift = down[::-1]
    q = arm.move(lift, 1.5, pe.GRIP)
    v = None
    for _ in range(4):                                          # lifted: settle, then the acquisition check
        arm.hold(q, 0.25, pe.GRIP)
        o = obs(m, d, arm, "S3_pinch", calib, t0)
        v = mon.update(o)
        if v.status == "FAIL" or mon._acquired:
            break
    rec["gap_mm"] = round(jaw_gap(d) * 1e3, 2)
    rec["fob_rise_mm"] = None if o.fob_c is None else round(float(o.fob_c[2] - c0[2]) * 1e3, 1)
    rec["fob_score"] = round(float(o.fob_conf), 2)
    if not mon._acquired:
        return v.reason if v.status == "FAIL" else "acq_unknown_" + v.reason
    fric = m.geom_friction.copy()
    t_cut = None
    for i in range(int(2.0 / DT)):                              # hold at 20 Hz, monitored on the jaw gap
        if drop and i == 10:                                    # the pads and the ring lose their grip
            t_cut = d.time
            m.geom_friction[pe.W["ring_geoms"] + arm.finger_geoms, :] *= 0.02
        arm.hold(q, DT, pe.GRIP)
        v = mon.update(obs(m, d, arm, "S4_carry", calib, t0, see_fob=False))
        if v.status == "FAIL":
            if t_cut is not None:
                rec["detect_ms"] = round((d.time - t_cut) * 1e3)
            m.geom_friction[:] = fric
            return v.reason
    m.geom_friction[:] = fric
    return "held"


def episode(args):
    try:
        return _episode(*args)
    except AssertionError as e:                                 # a planner dead end: recorded, the run goes on
        return {"seed": args[0], "rejected": False, "error": str(e)[:120]}


def _episode(seed, calib, drop):
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    out, est = pe.perceive(seed, calib)
    if est is None:
        return out
    mon = KeyMonitor(CFG)
    attempts = []
    while est is not None:
        rms = out["rms_px"]
        rec = {"rms_px": round(rms, 2), "restage": out["restage"], "ring_state": out["ring_state"]}
        if rms > pe.ABSTAIN_PX or out["restage"]:
            rec["reason"] = "abstain_restage"
            attempts.append(rec)
            break
        arm.occ = pe.W["occ"].without(est[0], ks.RING_R + 0.008)
        z0 = ring_frame(m, d)[0][2]
        rec["reason"] = pick_monitored(m, d, arm, mon, est, out["sam_score"], calib, drop and len(attempts) == 0, rec)
        rec["truth_held"] = pe.held(m, d, arm, z0)
        attempts.append(rec)
        if rec["reason"] in ("held", "no_plan") or mon._failures >= CFG.max_failures:
            break
        if rec["reason"] in ("grasp_missed", "dropped", "slip"):  # back off: open, rise 8 cm, re-locate
            p, R = arm.tcp()
            arm.hold(d.qpos[:6].copy(), 0.5, pe.GRIP, hang.OPEN)
            try:
                arm.move(arm.line(p, R, p + [0, 0, 0.08], R, d.qpos[:6].copy()), 1.0, hang.OPEN)
            except AssertionError:
                pass
            arm.move(np.array([d.qpos[:6].copy(), arm.home]), 2.0, hang.OPEN)
            out2, est = pe.locate(seed, np.random.default_rng(seed + 7 * len(attempts)), calib)
            if est is None:
                attempts.append({"reason": "relocate_failed", **{k: v for k, v in out2.items() if k in ("not_found", "look_unreachable")}})
                break
            out = {**out, **{k: out2[k] for k in ("rms_px", "restage", "ring_state", "sam_score")}}
        else:
            break
    out["attempts"] = attempts
    out["final"] = attempts[-1]["reason"] if attempts else None
    out["final_truth_held"] = bool(attempts and attempts[-1].get("truth_held"))
    return out


def init(model, place, ring, physics, sam, scorer=None, aperture=None):
    pe.init(model, None, place, ring, physics, sam, scorer, aperture)
    m = pe.W["m"]
    pe.W["ring_geoms"] = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "car_key_ring"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--drop", action="store_true")
    ap.add_argument("--model", default="data/key_kp_drop/model.pt")
    ap.add_argument("--place", default="wide")
    ap.add_argument("--ring", default="drop")
    ap.add_argument("--physics", action="store_true")
    ap.add_argument("--seed0", type=int, default=740_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scorer", default=None, help="grasp scorer (grasp_score.py): candidates best first")
    ap.add_argument("--aperture", type=float, default=None, help="finger travel each side on the way down (m)")
    args = ap.parse_args()
    import multiprocessing as mp
    sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill")
    ready = mp.Event()
    mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start()
    if not ready.wait(600):
        raise SystemExit("SAM3 server did not start")
    with Pool(args.workers, initializer=init, initargs=(str(ks.ROOT / args.model), args.place, args.ring, args.physics, sam,
                                                         args.scorer and str(ks.ROOT / args.scorer), args.aperture)) as pool:
        res = pool.map(episode, [(s, args.calib, args.drop) for s in range(args.seed0, args.seed0 + args.scenes)], chunksize=1)
    json.dump(res, open(ks.ROOT / args.out, "w"), indent=1)
    run = [r for r in res if r.get("attempts")]
    print(f"scenes {len(res)}, run {len(run)}, planner errors {sum('error' in r for r in res)} ({'drop injected' if args.drop else 'no injection'})")
    first = [r["attempts"][0] for r in run if "truth_held" in r["attempts"][0]]
    tp = sum(a["reason"] == "held" and a["truth_held"] for a in first)
    fp = sum(a["reason"] == "held" and not a["truth_held"] for a in first)
    fn = sum(a["reason"] != "held" and a["truth_held"] for a in first)
    tn = sum(a["reason"] != "held" and not a["truth_held"] for a in first)
    print(f"first attempt, monitor 'held' vs truth: TP {tp}  FP {fp}  FN {fn}  TN {tn}  (drop runs: truth after the drop)")
    print("first-attempt reasons:", {k: sum(r["attempts"][0]["reason"] == k for r in run) for k in sorted({r["attempts"][0]["reason"] for r in run})})
    print(f"final held (truth): {sum(r['final_truth_held'] for r in run)}/{len(run)}; with a retry: "
          f"{sum(r['final_truth_held'] and len(r['attempts']) > 1 for r in run)}")
    dm = [a["detect_ms"] for r in run for a in r["attempts"] if "detect_ms" in a]
    if dm:
        print(f"drop detection: {len(dm)} detected, latency median {np.median(dm):.0f} ms, P95 {np.percentile(dm, 95):.0f} ms")
    rise = [a["fob_rise_mm"] for a in first if a.get("fob_rise_mm") is not None]
    if rise:
        held_rise = [a["fob_rise_mm"] for a in first if a.get("fob_rise_mm") is not None and a["truth_held"]]
        miss_rise = [a["fob_rise_mm"] for a in first if a.get("fob_rise_mm") is not None and not a["truth_held"]]
        print(f"fob rise after the 60 mm lift: held {np.percentile(held_rise, [5, 50]).round(1).tolist() if held_rise else []} (P5, median), "
              f"missed {np.percentile(miss_rise, [50, 95]).round(1).tolist() if miss_rise else []} (median, P95)")


if __name__ == "__main__":
    main()
