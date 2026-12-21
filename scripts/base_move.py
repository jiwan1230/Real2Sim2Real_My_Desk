"""How far the PiPER base moved between two scene captures (scene_register.py folders), from the boards left in place:
each board placement seen in both gives move = board_new . board_old^-1 (new base_link <- old base_link); the
placements must agree if neither board was touched. The old registration (base_in_desk.json) and hook tips
(hook_tips.json) are carried into the new base frame and written to the new folder.

    python base_move.py ../real/scene/1221 ../real/scene/1221b
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    a = ap.parse_args()
    old = json.load(open(os.path.join(a.old, "base_in_desk.json")))
    new = json.load(open(os.path.join(a.new, "base_in_desk.json")))
    moves = []
    for kind in ("desk", "wall"):
        po = [p for p in old["places"] if p["kind"] == kind]
        pn = [p for p in new["places"] if p["kind"] == kind]
        if not po or not pn:
            print(f"{kind}: not in both captures")
            continue
        M = np.array(pn[0]["base_board"]) @ np.linalg.inv(np.array(po[0]["base_board"]))
        moves.append((kind, M))
        rv = Rot.from_matrix(M[:3, :3])
        print(f"{kind} board: base moved (in the new base frame) {(M[:3, 3] * 1e3).round(1)} mm, turned "
              f"{np.degrees(rv.magnitude()):.2f} deg about {rv.as_rotvec().round(4) / max(rv.magnitude(), 1e-9)}")
    assert moves, "no board placement in both captures"
    if len(moves) == 2:
        D = moves[0][1] @ np.linalg.inv(moves[1][1])
        print(f"desk vs wall disagree by {np.linalg.norm(D[:3, 3]) * 1e3:.1f} mm, "
              f"{np.degrees(Rot.from_matrix(D[:3, :3]).magnitude()):.2f} deg (a touched board, or calibration error)")
    M = dict(moves).get("wall", moves[0][1])                         # the wall board sits next to the hooks
    R0, t0 = np.array(old["R_desk_base"]), np.array(old["base_in_desk_m"])
    T_old = np.eye(4)
    T_old[:3, :3], T_old[:3, 3] = R0, t0
    T_new = T_old @ np.linalg.inv(M)                              # desk <- new base
    yaw = np.degrees(np.arctan2(T_new[1, 0], T_new[0, 0]))
    print(f"base_link in the desk frame mm {(T_new[:3, 3] * 1e3).round(1)} (was {(t0 * 1e3).round(1)}; moved "
          f"{((T_new[:3, 3] - t0) * 1e3).round(1)} mm in desk x toward the hook wall, y toward the monitors, z up), yaw {yaw:.2f} deg "
          f"(was {old['yaw_deg']:.2f})")
    out = dict(old, R_desk_base=T_new[:3, :3].round(6).tolist(), base_in_desk_m=T_new[:3, 3].round(5).tolist(),
               yaw_deg=round(float(yaw), 3), **{"from": f"moved from {os.path.abspath(a.old)} by the {'wall' if 'wall' in dict(moves) else moves[0][0]} board"},
               move_new_from_old=M.round(6).tolist(), places=new["places"])
    json.dump(out, open(os.path.join(a.new, "base_in_desk.json"), "w"), indent=1)
    tips_old = os.path.join(a.old, "hook_tips.json")
    if os.path.exists(tips_old):
        X = np.array(json.load(open(tips_old))["tips_base_m"])
        Xn = (M[:3, :3] @ X.T).T + M[:3, 3]
        json.dump({"carried_from": os.path.abspath(tips_old), "tips_base_m": Xn.round(5).tolist()},
                  open(os.path.join(a.new, "hook_tips_carried.json"), "w"), indent=1)
        print("hook tips in the new base frame mm:", (Xn * 1e3).round(1).tolist())
    print("wrote", os.path.join(a.new, "base_in_desk.json"))


if __name__ == "__main__":
    main()
