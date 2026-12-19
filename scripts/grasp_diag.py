"""Why grasps() finds no plan (per candidate: ik / line / floor / ok), privileged ring pose, and what the wrist and
top cameras see of the fob after a monitored lift (images)."""
import json, os, sys
import multiprocessing as mp
import numpy as np, cv2
sys.path.insert(0, os.path.expanduser("~/real2sim/desk_sim/scripts"))
import key_pick_eval as pe, key_skill as ks, perception as pc, piper_hang_demo as hang
from hang_test import ring_frame

def reasons(arm, c, n, q, desk_z):
    top = ks.landmarks(c, n)[0]; top[2] = max(top[2], desk_z + pe.FINGER_CLEAR)
    up = ks.Z - (ks.Z @ n) * n; up /= np.linalg.norm(up)
    wire = np.cross(n, up); lean = float(np.arccos(np.clip(up[2], -1, 1)))
    s = 1 if pe._turn(-up, wire, lean)[2] < pe._turn(-up, wire, -lean)[2] else -1
    fam = {"inplane0": [(-up, n)], "turned": [(pe._turn(-up, wire, s*f*lean), pe._turn(n, wire, s*f*lean)) for f in (1/3, 2/3, 1)],
           "inplane_tilt": [(pe._turn(-up, n, t), n) for t in np.radians([15, -15, 30, -30])]}
    rng = np.random.default_rng(0); seeds = [q, arm.home] + [rng.uniform(arm.lo, arm.hi) for _ in range(10)]
    out = {}
    for name, cands in fam.items():
        r = []
        for a, close in cands:
            above = top - 0.06 * a
            for sgn in (1, -1):
                Rg = hang.frame(a, sgn * close)
                for sd in seeds:
                    q_up, ok = arm.ik(above, Rg, sd, 1000, check=False)
                    if ok: break
                if not ok: r.append("ik"); continue
                try: down = arm.line(above, Rg, top, Rg, q_up)
                except AssertionError: r.append("line"); continue
                fl = arm.finger_floor(down[-1]) - desk_z
                r.append("floor%.0f" % (fl * 1e3) if fl < pe.FLOOR else "ok")
        out[name] = r
    return out

def job(seed):
    out, est = pe.perceive(seed, True)
    if est is None: return {"seed": seed, "skip": True}
    m, d = pe.W["m"], pe.W["d"]; c, n = ring_frame(m, d)
    return {"seed": seed, "state": out["ring_state"], "elev": round(out["elev_true"], 1), "top_z_mm": round(float(ks.landmarks(c, n)[0][2] - est[3]) * 1e3, 1),
            "why": reasons(pe.W["arm"], c, n, est[4], est[3])}

if __name__ == "__main__":
    seeds = json.loads(sys.argv[1]); ring = sys.argv[2]
    sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill"); ready = mp.Event()
    mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start(); ready.wait(600)
    with mp.Pool(8, initializer=pe.init, initargs=(str(ks.ROOT / "data/key_kp_drop/model.pt"), None, "wide", ring, True, sam)) as pool:
        for r in pool.imap(job, seeds):
            print(json.dumps(r), flush=True)
