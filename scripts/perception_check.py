"""Check perception.py against sim truth (truth used only for scoring): over random scenes, SAM3 finds the key
in the top camera image (mask IoU with the fob + ring + tag, centroid error vs the fob's body origin, yaw
error), the desk plane height from depth alone, and the time per call.

    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 \
        python perception_check.py --scenes 40 --place wide [--prompt "car key"]
"""
import argparse
import json
import time

import cv2
import mujoco
import numpy as np

import key_skill as ks
import perception as pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--place", default="wide")
    ap.add_argument("--prompt", default=pc.KEY_PROMPT)
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--seed0", type=int, default=900_000)
    ap.add_argument("--out", default="data/perception_check.json")
    args = ap.parse_args()
    views = ks.load()
    m = views.m
    d = mujoco.MjData(m)
    sam = pc.Sam3()
    key = m.body("car_key").id
    rows, sheet = [], []
    for seed in range(args.seed0, args.seed0 + args.scenes):
        rng = np.random.default_rng(seed)
        if not ks.random_scene(m, d, rng, place=args.place):
            continue
        rgb, depth, obj = views.render(d, "top")
        cam = ks.camera(m, d, "top")
        t = time.time()
        k = pc.key_from_top(sam, rgb, depth, cam, text=args.prompt, threshold=args.threshold)
        dt = time.time() - t
        gt = np.isin(obj, ["car_key", "car_key_ring"])
        truth = d.xpos[key]
        ax = d.xmat[key].reshape(3, 3)[:, 0]
        r = dict(seed=seed, found=k is not None, sam_s=round(dt, 3))
        if k is not None:
            iou = (k["mask"] & gt).sum() / max(1, (k["mask"] | gt).sum())
            yaw_err = np.degrees(np.arccos(min(1.0, abs(k["axis"][:2] @ ax[:2] / np.linalg.norm(ax[:2])))))
            t2 = time.time()
            z, n, share = pc.desk_plane(cam, depth, cv2.dilate(k["mask"].astype(np.uint8), np.ones((15, 15))) > 0, k["c"])
            desk_true = float(np.median(pc.backproject(cam, depth, obj == "desk_top")[:, 2])) if (obj == "desk_top").any() else None
            r.update(score=round(k["score"], 3), iou=round(float(iou), 3),
                     xy_err_mm=round(float(np.linalg.norm(k["c"][:2] - truth[:2]) * 1e3), 2),
                     yaw_err_deg=round(float(yaw_err), 1), desk_z=round(z, 5), desk_inliers=round(share, 2),
                     desk_err_mm=None if desk_true is None else round((z - desk_true) * 1e3, 2), plane_s=round(time.time() - t2, 3))
            if len(sheet) < 12:
                v, u = np.nonzero(gt)
                cy, cx = int(v.mean()), int(u.mean())
                y0, x0 = max(0, cy - 80), max(0, cx - 120)
                im = rgb[y0:y0 + 160, x0:x0 + 240].copy()
                edge = cv2.morphologyEx(k["mask"][y0:y0 + 160, x0:x0 + 240].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
                im[edge] = (255, 0, 0)
                im = cv2.resize(im, (480, 320), interpolation=cv2.INTER_NEAREST)
                cv2.putText(im, f"{seed} IoU {iou:.2f} xy {r['xy_err_mm']} mm", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
                sheet.append(im)
        else:
            best = sam(rgb, args.prompt, 0.02)
            r["best_score_below"] = round(best[0][1], 3) if best else None
            if best:
                g = best[0][0]
                r["best_iou"] = round(float((g & gt).sum() / max(1, (g | gt).sum())), 3)
        rows.append(r)
        print(r, flush=True)
    json.dump(rows, open(ks.ROOT / args.out, "w"), indent=1)
    f = [r for r in rows if r["found"]]
    print(f"prompt {args.prompt!r}: found {len(f)}/{len(rows)}; IoU median {np.median([r['iou'] for r in f]):.2f}, "
          f"xy err {np.median([r['xy_err_mm'] for r in f]):.1f} median / {np.percentile([r['xy_err_mm'] for r in f], 95):.1f} P95 mm, "
          f"yaw err {np.median([r['yaw_err_deg'] for r in f]):.1f} deg; desk err {np.median([abs(r['desk_err_mm']) for r in f if r['desk_err_mm'] is not None]):.2f} mm; "
          f"SAM3 {np.median([r['sam_s'] for r in f]):.2f} s")
    if sheet:
        while len(sheet) % 4:
            sheet.append(np.zeros_like(sheet[0]))
        cv2.imwrite(str(ks.ROOT / args.out).replace(".json", ".jpg"),
                    np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet), 4)])[:, :, ::-1])


if __name__ == "__main__":
    main()
