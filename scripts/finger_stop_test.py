"""Do the fingers still cross? Privileged pick on given seeds, with and without hard finger limits: jaw gap and
finger joints after the close, and after reopening.

    MUJOCO_GL=egl python finger_stop_test.py 720000 740083 ...
"""
import sys

import numpy as np

import piper_hang_demo as hang


def run(seeds, stop):
    hang.FINGER_STOP = stop
    import key_pick_eval as pe
    import key_skill as ks
    from hang_test import ring_frame
    pe.init(str(ks.ROOT / "data/key_kp_drop/model.pt"), None, "wide", "drop" if seeds[0] < 740000 else "stand", True, None)
    m, d, arm = pe.W["m"], pe.W["d"], pe.W["arm"]
    for seed in seeds:
        pe.W["ring"] = "drop" if seed < 740000 else "stand"
        out, est = pe.perceive(seed, True)
        if est is None:
            print(seed, "skipped")
            continue
        c, n = ring_frame(m, d)
        q = est[4]
        arm.occ = None
        plans = []
        for q_up, down in pe.grasps(arm, c, n, q, -1.0):
            near = arm.near(np.r_[[q + s * (q_up - q) for s in np.linspace(0, 1, 21)], down])
            plans.append((len(near), len(plans), q_up, down))
            if not near:
                break
        _, _, q_up, down = min(plans, key=lambda p: p[:2])
        q = arm.move(np.array([q, q_up]), 2.5, hang.OPEN)
        q = arm.move(down, 1.2, hang.OPEN)
        arm.hold(q, 0.6, hang.OPEN, pe.GRIP)
        arm.hold(q, 0.4, pe.GRIP)
        closed = d.qpos[6:8].copy()
        q = arm.move(down[::-1], 1.5, pe.GRIP)
        arm.hold(q, 1.0, pe.GRIP)
        lifted = d.qpos[6:8].copy()
        arm.hold(q, 0.5, pe.GRIP, hang.OPEN)
        print(f"stop {stop} seed {seed}: closed q7 q8 {np.round(closed * 1e3, 2)} gap {(closed[0] - closed[1]) * 1e3:.2f} mm; "
              f"lifted gap {(lifted[0] - lifted[1]) * 1e3:.2f}; reopened gap {(d.qpos[6] - d.qpos[7]) * 1e3:.2f}; held {pe.held(m, d, arm, ks.landmarks(c, n)[0][2])}", flush=True)


if __name__ == "__main__":
    run([int(s) for s in sys.argv[2:]], sys.argv[1] == "1")
