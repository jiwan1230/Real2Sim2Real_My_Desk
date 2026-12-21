"""Hand-eye capture for the real wrist D455: live view (turned 180 deg) with the ChArUco board's corners found, and
the arm's joint angles read over CAN (read-only: nothing is sent that moves or enables the arm). Drag the arm in
teach mode, hold it still with the board in view, press s: saves the image and a JSON of the joints, the arm's own
end pose and the corners. q quits. Run with the system python3 (OpenCV 4.13, the board's version; piper_sdk).

    python3 handeye_capture.py --out ../real/handeye/1221
"""
import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from piper_sdk import C_PiperInterface_V3

from detect_charuco import make_board
from wrist_preview import colour_device

MIN_CORNERS = 10
STILL_DEG, STILL_S = 0.1, 0.5                                     # joints within this for this long count as still
FLUSH = 6                                                         # frames grabbed before the one saved


def arm_state(piper):
    j = piper.GetArmJointMsgs().joint_state
    e = piper.GetArmEndPoseMsgs().end_pose
    q = np.array([getattr(j, f"joint_{i}") for i in range(1, 7)]) / 1000
    pose = np.array([e.X_axis, e.Y_axis, e.Z_axis, e.RX_axis, e.RY_axis, e.RZ_axis]) / 1000
    return q, pose


def put(img, text, y, col=(255, 255, 255)):
    for c, t in (((0, 0, 0), 5), (col, 2)):
        cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, t, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--board", default="charuco_A4_7x5_35mm")
    ap.add_argument("--can", default="can0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    root = Path(__file__).resolve().parent.parent
    spec_all = json.load(open(root / "charuco/boards.json"))
    spec = next(b for b in spec_all["boards"] if b["name"] == a.board)
    detector = cv2.aruco.CharucoDetector(make_board(spec, spec_all["dictionary"]))
    piper = C_PiperInterface_V3(can_name=a.can)
    piper.ConnectPort()
    time.sleep(1.0)
    if piper.GetCanFps() < 1:
        raise SystemExit("no CAN frames: is can0 up and the arm powered?")
    cap = colour_device()
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    hist, n = deque(), 1 + max([int(f[5:7]) for f in os.listdir(a.out) if f.startswith("pose_") and f.endswith(".json")], default=-1)
    while True:
        ok, im = cap.read()
        if not ok:
            continue
        im = cv2.rotate(im, cv2.ROTATE_180)
        q, pose = arm_state(piper)
        now = time.time()
        hist.append((now, q))
        while hist and now - hist[0][0] > STILL_S:
            hist.popleft()
        still = now - hist[0][0] > 0.8 * STILL_S and np.ptp(np.array([h[1] for h in hist]), axis=0).max() < STILL_DEG
        cc, ci, _, _ = detector.detectBoard(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        k = 0 if ci is None else len(ci)
        view = im.copy()
        if k:
            cv2.aruco.drawDetectedCornersCharuco(view, cc, ci, (0, 255, 0))
        good = k >= MIN_CORNERS and still
        put(view, f"corners {k}/{(spec['squares'][0] - 1) * (spec['squares'][1] - 1)}   {'still' if still else 'moving'}"
                  f"   saved {n}   s: save  q: quit", 34, (80, 255, 80) if good else (80, 160, 255))
        put(view, "joints " + " ".join(f"{x:7.2f}" for x in q), 70)
        cv2.imshow("hand-eye capture (wrist D455, turned 180)", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            if not good:
                print(f"not saved: {k} corners (need {MIN_CORNERS}), {'still' if still else 'arm moving'}", flush=True)
                continue
            q0 = q                                                # a frame taken now, not one the driver queued earlier
            for _ in range(FLUSH):
                cap.grab()
            ok, im = cap.retrieve()
            im = cv2.rotate(im, cv2.ROTATE_180)
            q, pose = arm_state(piper)
            cc, ci, _, _ = detector.detectBoard(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            k = 0 if ci is None else len(ci)
            if not ok or k < MIN_CORNERS or np.abs(q - q0).max() > STILL_DEG:
                print(f"not saved: the fresh frame has {k} corners, joints moved {np.abs(q - q0).max():.3f} deg", flush=True)
                continue
            name = f"pose_{n:02d}"
            cv2.imwrite(os.path.join(a.out, name + ".png"), im)
            json.dump({"q_deg": q.round(3).tolist(), "end_pose_mm_deg": pose.round(3).tolist(), "time": now,
                       "board": a.board, "ids": ci.ravel().tolist(), "xy": cc.reshape(-1, 2).round(3).tolist()},
                      open(os.path.join(a.out, name + ".json"), "w"), indent=1)
            n += 1
            print(f"saved {name}: {k} corners, joints {np.round(q, 2).tolist()}", flush=True)
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
