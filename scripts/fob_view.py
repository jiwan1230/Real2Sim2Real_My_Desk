"""Seed -> perceive, pinch, lift 6 cm straight up; save wrist and top views with SAM3 "key fob" masks."""
import os, sys
import multiprocessing as mp
import numpy as np, cv2
sys.path.insert(0, os.path.expanduser("~/real2sim/desk_sim/scripts"))
import key_pick_eval as pe, key_skill as ks, perception as pc, piper_hang_demo as hang

def main(seed, ring):
    sam_addr = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill"); ready = mp.Event()
    mp.Process(target=pc.serve_sam3, args=(*sam_addr, ready), daemon=True).start(); ready.wait(600)
    pe.init(str(ks.ROOT / "data/key_kp_drop/model.pt"), None, "wide", ring, True, sam_addr)
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    out, est = pe.perceive(seed, True)
    ce, ne, c0, desk_z, q, _ = est
    arm.occ = pe.W["occ"].without(ce, ks.RING_R + 0.008)
    plans = []
    for q_up, down in pe.grasps(arm, ce, ne, q, desk_z):
        near = arm.near(np.r_[[q + s * (q_up - q) for s in np.linspace(0, 1, 21)], down]); plans.append((len(near), len(plans), q_up, down))
        if not near: break
    _, _, q_up, down = min(plans, key=lambda p: p[:2])
    q = arm.move(np.array([q, q_up]), 2.5, hang.OPEN); q = arm.move(down, 1.2, hang.OPEN)
    arm.hold(q, 0.6, hang.OPEN, pe.GRIP); arm.hold(q, 0.4, pe.GRIP)
    p, R = arm.tcp(); q = arm.move(arm.line(p, R, p + [0, 0, 0.06], R, q), 1.5, pe.GRIP); arm.hold(q, 0.5, pe.GRIP)
    tiles = []
    for name in ("wrist", "top"):
        rgb, depth, _ = pe.W["views"].render(d, name)
        img = rgb.copy()
        for th in (0.2, 0.1, 0.05):
            res = pe.W["sam"](rgb, "key fob", th)
            if res: break
        print(name, "threshold", th, [(round(float(s), 2), int(mk.sum())) for mk, s, b in res])
        for mk, s, b in res[:3]:
            img[mk] = (0.5 * img[mk] + [127, 0, 0]).astype(np.uint8)
        print(name, "depth range in the image", float(depth[depth > 0].min()), float(depth.max()))
        tiles.append(cv2.resize(img, (640, 360)))
    cv2.imwrite(sys.argv[3], cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    print("gap mm", (d.qpos[6] - d.qpos[7]) * 1e3)

if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
