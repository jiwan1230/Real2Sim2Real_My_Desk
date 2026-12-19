"""Privileged pick on given seeds (drop scenes); close-up frames at: above, pinch (open), closed, lifted+held."""
import json, os, sys
import multiprocessing as mp
import numpy as np, cv2, mujoco
sys.path.insert(0, os.path.expanduser("~/real2sim/desk_sim/scripts"))
import key_pick_eval as pe, key_skill as ks, perception as pc, piper_hang_demo as hang
from hang_test import ring_frame

def shot(m, d, r, look, az):
    cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance = 0.16; cam.azimuth = az; cam.elevation = -25
    r.update_scene(d, cam); return r.render().copy()

def run(seed, r):
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    out, est = pe.perceive(seed, True)
    if est is None: return None, None
    ce, ne, c0, desk_z, q, _ = est
    c, n = ring_frame(m, d)
    z0 = c[2] + 0; look = ks.landmarks(c, n)[0]
    arm.occ = None
    plans = []
    for q_up, down in pe.grasps(arm, c, n, q, -1.0):
        near = arm.near(np.r_[[q + s * (q_up - q) for s in np.linspace(0, 1, 21)], down]); plans.append((len(near), len(plans), q_up, down, near))
        if not near: break
    nn, cand, q_up, down, near = min(plans, key=lambda p: p[:2])
    rel = (c - look)
    az = float(np.degrees(np.arctan2(n[1], n[0]))) + 90
    frames = []
    q = arm.move(np.array([q, q_up]), 2.5, hang.OPEN); frames.append(shot(m, d, r, look, az))
    q = arm.move(down, 1.2, hang.OPEN); frames.append(shot(m, d, r, look, az))
    arm.hold(q, 0.6, hang.OPEN, pe.GRIP); arm.hold(q, 0.4, pe.GRIP); frames.append(shot(m, d, r, look, az))
    gap = (d.qpos[6] - d.qpos[7]) * 1e3
    q = arm.move(down[::-1], 1.5, pe.GRIP); arm.hold(q, 2.0, pe.GRIP); frames.append(shot(m, d, r, look + [0, 0, 0.04], az))
    ok = pe.held(m, d, arm, ring_frame(m, d)[0][2] * 0 + ks.landmarks(c, n)[0][2])
    info = dict(seed=seed, state=out["ring_state"], elev=round(out["elev_true"], 1), cand=cand, near=sorted(near)[:4], gap_mm=round(gap, 2), held=bool(ok),
                touched=sorted(arm.touched - arm.robot_hit - {"desk_top"}) if hasattr(arm, "touched") else None)
    im = np.hstack([cv2.resize(f, (320, 240)) for f in frames])
    cv2.putText(im, f"{seed} {out['ring_state']} {out['elev_true']:.0f}deg cand {cand} gap {gap:.1f} held {ok}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return info, im

if __name__ == "__main__":
    seeds = json.loads(sys.argv[1])
    sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill"); ready = mp.Event()
    mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start(); ready.wait(600)
    pe.init(str(ks.ROOT / "data/key_kp_drop/model.pt"), None, "wide", "drop", True, sam)
    r = mujoco.Renderer(pe.W["m"], 480, 640)
    rows = []
    for s in seeds:
        info, im = run(s, r)
        print(json.dumps(info), flush=True)
        if im is not None: rows.append(im)
    cv2.imwrite(sys.argv[2], cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
