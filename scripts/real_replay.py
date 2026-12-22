"""Round 7 stage 0 (sim/astra/skill_design/r7_real2sim/merged.md): every real fit of 2026-12-21 (real/pick/1221_*)
replayed through the real planner (real_pick.Planner: the real base, encoder limits, D455, hooks; no arm), with the
pick candidates of key_pick_eval.candidates() as run (LOOP_RIM_DEG 35, 4 mm, 7 points, TURN, TILT at the top point)
against an expanded set (more rim points, approach turns and tilts at every point, pinch depths), counting how many
survive each check in order: generated, open plates clear of the ring, IK 6 cm above, the straight line down, fingers
above FLOOR, links and D455 over the desk on the way down (real_pick: 4 mm, fingers apart), the move to the top from
the look pose (LINK_CLEAR). Then each real hang re-planned (branch K, the scorer's order) for the same insertion.

The overview's key points (fob features, and the side for a flat loop) were not saved, so none are used here: the
grasp scorer's choice may differ from the run's. The hook map is today's (hook_tips_close.json), which 1723/1727 did
not have.

    python real_replay.py                       # all fits, both candidate sets, all hangs -> real/replay/r7_stage0
    python real_replay.py --runs 1221_1855 --no-hang
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

import key_pick_eval as kpe
import key_skill as ks
import loop_hang as lh
import piper_hang_demo as hang
import real_pick as rp

PICK = rp.ROOT / "real/pick"
TIP = {"1221_1928": 3.0, "1221_1936": 3.0}           # --tip of each run (mm); the rest ran with 0
STAGES = ("generated", "plates clear", "IK above", "line down", "floor", "desk on the way down", "move to the top")
CURRENT = dict(rim_deg=35.0, rim_step=0.004, rim_n=7, turns=kpe.TURN, tilts=kpe.TILT, tilt_all=False, tips=None)
EXPANDED = dict(rim_deg=90.0, rim_step=0.002, rim_n=99, turns=(0, 0.25, 0.5, 0.75, 1), tilts=(20, -20, 40, -40),
                tilt_all=True, tips=(0.0, 2.0, 4.0))   # tips: pinch 5, 3, 1 mm in from the finger ends


def set_tip(P, tip):
    """The TCP (pinch point) tip mm nearer the finger ends than hang.TCP (real_pick --tip)."""
    P.m.site_pos[P.arm.sid][2] = hang.TCP + tip / 1000
    P.set_q(P.d.qpos[:6].copy())


def fit_q(run, n):
    """Model joints the grasp was planned from: the last look before fit_NN (capture NN-1)."""
    for k in range(n - 1, -1, -1):
        f = run / f"{k:02d}_look.json"
        if f.exists():
            return np.array(json.load(open(f))["q_deg"])
    raise FileNotFoundError(f"{run.name}: no look before fit_{n:02d}")


def ways(n, r, top_k, conf):
    """(turn fraction, tilt deg, approach, closing axis) at a rim point with outward normal r: the in-plane approach
    tilted about the ring axis n, then turned about the wire's tangent toward straight down (key_pick_eval's TURN and
    TILT; TILT only at the top point unless conf tilt_all)."""
    t = np.cross(n, r)
    out = []
    for tl in (0,) + (tuple(conf["tilts"]) if conf["tilt_all"] or top_k else ()):
        a0 = kpe._turn(-r, n, np.radians(tl))
        a1 = -ks.Z + (ks.Z @ t) * t
        a1 /= np.linalg.norm(a1)
        p0 = a0 - (a0 @ t) * t                                   # the approach's part the turn about t moves
        beta = float(np.arctan2(np.cross(p0, a1) @ t, p0 @ a1)) if np.linalg.norm(p0) > 1e-6 else 0.0
        fs = conf["turns"] if abs(beta) > np.radians(10) else (0,)
        if tl and not conf["tilt_all"]:                          # as run: tilts only untwisted
            fs = (0,)
        for f in fs:
            out.append((f, tl, kpe._turn(a0, t, f * beta), kpe._turn(n, t, f * beta)))
    return out


def survive(P, F, q, conf, desk_z=0.0):
    """Counts per stage (STAGES) over the candidates conf generates for fit F from model joints q, and the
    survivors [(rim, turn, tilt, sgn, tip, q_up, down)]."""
    arm, (c, n, curve) = P.arm, (F["c"], F["n"], F["P"])
    saved = kpe.LOOP_RIM_DEG, kpe.LOOP_RIM_STEP, kpe.LOOP_RIM_N
    kpe.LOOP_RIM_DEG, kpe.LOOP_RIM_STEP, kpe.LOOP_RIM_N = conf["rim_deg"], conf["rim_step"], conf["rim_n"]
    up = ks.Z - (ks.Z @ n) * n
    away = up / np.linalg.norm(up) if np.degrees(np.arcsin(min(1.0, abs(n[2])))) < kpe.FLAT_ELEV else None
    rims = kpe.rim_points(curve, n, away)
    kpe.LOOP_RIM_DEG, kpe.LOOP_RIM_STEP, kpe.LOOP_RIM_N = saved
    count, alive = dict.fromkeys(STAGES, 0), []
    rng = np.random.default_rng(0)
    seeds = [q, arm.home] + [rng.uniform(arm.lo, arm.hi) for _ in range(4)]
    warm = []                                                    # the last solution found: the nearest candidate's
    for tip in conf["tips"] or (P.tip,):
        set_tip(P, tip)
        P.set_q(q)
        p0, R0 = arm.tcp()
        rel = [(R0.T @ (bc - p0), R0.T @ Rb, h) for bc, Rb, h in arm.boxes(None, arm.finger_geoms)]
        shut = (arm.d.qpos[6] - arm.d.qpos[7]) / 2 - kpe.W["aperture"]
        rel = [(bc - [0, np.sign(bc[1]) * shut, 0], Rb, h) for bc, Rb, h in rel]
        for k, (rim, top, r) in enumerate(rims):
            top = top.copy()
            if k == 0:
                top[2] = max(top[2], desk_z + kpe.FINGER_CLEAR)
            for f, tl, a, close in ways(n, r, k == 0, conf):
                above = top - 0.06 * a
                for sgn in (1, -1):
                    count["generated"] += 1
                    Rg = hang.frame(a, sgn * close)
                    if not kpe.fingers_clear(rel, a, Rg, top, [(curve, kpe.RING_WIRE + 0.0005)]):
                        continue
                    count["plates clear"] += 1
                    for s in warm[-1:] + seeds:                  # key_skill.ik (bounded least squares), as the
                        q_up, ok = ks.ik(arm, above, Rg, s)      # looks use: far faster than Arm.ik on misses
                        if ok:
                            warm.append(q_up)
                            break
                    else:
                        continue
                    count["IK above"] += 1
                    try:
                        down = arm.line(above, Rg, top, Rg, q_up)
                    except AssertionError:
                        continue
                    count["line down"] += 1
                    if arm.finger_floor(down[-1]) < desk_z + kpe.FLOOR:
                        continue
                    count["floor"] += 1
                    if not P.path_ok(down, need=0.004, fingers=False)[0] or P.check_enc(q_up)[1] or P.check_enc(down[-1])[1]:
                        continue
                    count["desk on the way down"] += 1
                    if not P.path_ok(P.joint_path(q, q_up))[0]:
                        continue
                    count["move to the top"] += 1
                    alive.append(dict(rim=round(float(rim)), turn=round(float(f), 2), tilt=tl, sgn=sgn, tip=tip,
                                      q_up=q_up, down=down))
    set_tip(P, P.tip)
    return count, alive


PK = None


def worker_init(out):
    global PK
    PK = make_pick(out)


def make_pick(out):
    args = argparse.Namespace(out=str(Path(out) / "pick"), dry=True, dry_hang="", hook="", hook_check="", obj=kpe.KEY_TEXT,
                              air_test=False, can="can0")
    pk = rp.Pick(args)
    pk.P.tip = 0.0
    kpe.W["key_pts"] = None
    return pk


def replay_fits(runs, out, workers):
    jobs = [(str(run), int(f.stem[4:])) for run in runs for f in sorted(run.glob("fit_*.json"))]
    with mp.Pool(workers, initializer=worker_init, initargs=(str(out),)) as pool:
        rows = []
        for row in pool.imap_unordered(replay_fit, jobs):
            rows.append(row)
            rows.sort(key=lambda r: (r["run"], r["fit"]))
            json.dump(rows, open(out / "fits.json", "w"), indent=1, default=str)
    return rows


def replay_fit(job):
    """One fit (run folder, NN): the real and replayed plan, and both candidate sets' survival counts."""
    P = PK.P
    run, n = Path(job[0]), job[1]
    P.tip = TIP.get(run.name, 0.0)
    f = run / f"fit_{n:02d}.json"
    F = {k: np.array(v) for k, v in json.load(open(f)).items()}
    q = P.model_q(fit_q(run, n))
    plan_f = run / f"plan_{n:02d}.json"
    real = json.load(open(plan_f)) if plan_f.exists() else None
    elev = float(np.degrees(np.arcsin(min(1.0, abs(F["n"][2])))))
    outward = (F["c"] - P.base)[:2] / np.linalg.norm((F["c"] - P.base)[:2])
    facing = float(abs(F["n"][:2] @ outward) / max(np.linalg.norm(F["n"][:2]), 1e-9))
    row = dict(run=run.name, fit=n, tip=P.tip, elev=round(elev), facing=round(facing, 2),
               dist_mm=round(float(np.linalg.norm(F["c"][:2] - P.base[:2])) * 1e3),
               real_plan=real is not None, real_rim_turn=real and real["rim_turn"])
    set_tip(P, P.tip)
    P.set_q(q)
    t0 = time.time()
    plan = kpe.choose(P.arm, F["c"], F["n"], q, 0.0, fob=None, curve=F["P"])
    row["replay_plan"] = plan is not None
    row["replay_rim_turn"] = list(P.arm.rim_turn) if plan is not None else None
    for name, conf in (("current", CURRENT), ("expanded", EXPANDED)):
        t1 = time.time()
        count, alive = survive(P, F, q, conf)
        row[name] = count
        row[name + "_s"] = round(time.time() - t1)
        if name == "expanded":
            row["expanded_by_tip"] = {str(t): sum(a["tip"] == t for a in alive) for t in conf["tips"]}
            row["expanded_by_tilt"] = {str(t): sum(a["tilt"] == t for a in alive) for t in (0,) + conf["tilts"]}
            row["expanded_rims"] = sorted({a["rim"] for a in alive})
    print(f"{run.name} fit_{n:02d} tip {P.tip:.0f} elev {elev:.0f} facing {facing:.2f}: real plan {real is not None}, "
          f"replay {plan is not None}; current {list(row['current'].values())}, expanded "
          f"{list(row['expanded'].values())} ({time.time() - t0:.0f} s)", flush=True)
    return row


def replay_hangs(pk, runs, out):
    """Each real hang re-planned from its fit and plan: the same insertion rank and P(hang)?"""
    P, rows = pk.P, []
    q_ov = None
    for run in runs:
        for res in sorted(run.glob("*_hung_result.json")):
            k = int(res.name[:2])
            plans = sorted(int(f.stem[5:]) for f in run.glob("plan_*.json") if int(f.stem[5:]) < k)
            n = plans[-1]
            F = {kk: np.array(v) for kk, v in json.load(open(run / f"fit_{n:02d}.json")).items()}
            g = {kk: np.array(v) for kk, v in json.load(open(run / f"plan_{n:02d}.json")).items() if kk in ("q_up", "down")}
            real = json.load(open(res))
            P.tip = TIP.get(run.name, 0.0)
            set_tip(P, P.tip)
            if q_ov is None:
                q_ov = pk.overview_q()[0]
            t0 = time.time()
            try:
                plan, info, tried = pk.hang_plan(real["hook"], F, g, F["c0"], g["q_up"], q_ov)
                rep = dict(rank=info["rank"], p=round(info["p"], 3), sign=plan["sign"], fails={w: tried.count(w) for w in set(tried) if w != "ok"})
            except AssertionError as e:
                rep = dict(error=str(e))
            row = dict(run=run.name, result=res.name, fit=n, hook=real["hook"], tip=P.tip, hung=real["hung"],
                       real_rank=real["info"]["rank"], real_p=round(real["info"]["p"], 3), shift_mm=real.get("shift_mm"),
                       replay=rep)
            print(f"{run.name} {res.name}: hook {real['hook']} hung {real['hung']}; real rank {row['real_rank']} P "
                  f"{row['real_p']}; replay {rep} ({time.time() - t0:.0f} s)", flush=True)
            rows.append(row)
            json.dump(rows, open(out / "hangs.json", "w"), indent=1, default=str)
    set_tip(P, 0.0)
    return rows


def table(out):
    """summary.md from fits.json and hangs.json: survivors at each stage per fit, both candidate sets."""
    lines = []
    if (out / "fits.json").exists():
        rows = json.load(open(out / "fits.json"))
        short = ("gen", "plates", "IK", "line", "floor", "desk", "move")
        lines += ["| run | fit | tip | elev | facing | real plan | replay | current " + " / ".join(short) + " | expanded "
                  + " / ".join(short) + " | expanded by tip (5/3/1 mm in) | rims |", "|" + "---|" * 10]
        for r in rows:
            lines.append(f"| {r['run'][5:]} | {r['fit']} | {r['tip']:.0f} | {r['elev']} | {r['facing']} | "
                         f"{'yes' if r['real_plan'] else 'no'} | {'yes' if r['replay_plan'] else 'no'} | "
                         + " / ".join(str(v) for v in r["current"].values()) + " | "
                         + " / ".join(str(v) for v in r["expanded"].values()) + " | "
                         + " / ".join(str(v) for v in r["expanded_by_tip"].values()) + " | "
                         + (f"{min(r['expanded_rims'])}..{max(r['expanded_rims'])}" if r["expanded_rims"] else "-") + " |")
    if (out / "hangs.json").exists():
        rows = json.load(open(out / "hangs.json"))
        lines += ["", "| run | result | hook | tip | hung | shift mm | real rank / P | replay rank / P |", "|" + "---|" * 8]
        for r in rows:
            rep = r["replay"]
            lines.append(f"| {r['run'][5:]} | {r['result'][:2]} | {r['hook']} | {r['tip']:.0f} | {'yes' if r['hung'] else 'no'} | "
                         f"{r['shift_mm'] or '-'} | {r['real_rank']} / {r['real_p']} | "
                         + (f"{rep['rank']} / {rep['p']}" if "rank" in rep else rep.get("error", "")) + " |")
    open(out / "summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="", help="comma-separated run folders (default: every 1221_* with a fit)")
    ap.add_argument("--out", default=str(rp.ROOT / "real/replay/r7_stage0"))
    ap.add_argument("--no-hang", action="store_true")
    ap.add_argument("--no-fits", action="store_true")
    ap.add_argument("--workers", type=int, default=6, help="processes over the fits (laptop: at most 6)")
    ap.add_argument("--table", action="store_true", help="only summary.md from the saved fits.json / hangs.json")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.table:
        return table(out)
    runs = [PICK / r for r in a.runs.split(",")] if a.runs else sorted(r for r in PICK.glob("1221_*") if any(r.glob("fit_*.json")))
    if not a.no_fits:
        replay_fits(runs, out, a.workers)
    if not a.no_hang:
        replay_hangs(make_pick(out), runs, out)
    table(out)


if __name__ == "__main__":
    main()
