"""Can SAM3 find the loop of an object it was never told about? On loop_view_dump.py images, per text prompt: the
best instance's overlap with the true wire (the loop centreline drawn r_px wide, closed), as recall (true wire
pixels covered), precision (mask pixels on the wire, dilated 3 px) and the share of views where the best instance
covers half the wire. Writes a sheet of the best prompt's masks.

    CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 python sam_loop_test.py data/loops/views_*.npz --sheet sim/render_v1/sam_loops.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import perception as pc

PROMPTS = ("ring", "key ring", "metal ring", "split ring", "loop", "wire loop", "keychain ring", "hole")


def wire_mask(uv, r_px, shape):
    m = np.zeros(shape, np.uint8)
    cv2.polylines(m, [np.round(uv * 4).astype(np.int32)], True, 1, max(1, int(round(2 * r_px))), cv2.LINE_8, shift=2)
    return m > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--save", default=None, help="npz: every view's best instance for --save-prompt, per file")
    ap.add_argument("--save-prompt", default="loop")
    a = ap.parse_args()
    sam = pc.Sam3()
    stats, tiles, saved = {}, [], {}
    for f in a.files:
        z = np.load(f)
        name = Path(f).stem.replace("views_", "")
        for i in range(len(z["rgb"])):
            rgb = z["rgb"][i]
            gt = wire_mask(z["uv"][i], z["r_px"][i], rgb.shape[:2])
            near = cv2.dilate(gt.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            for p in PROMPTS:
                inst = sam(rgb, p, threshold=a.threshold)
                if inst:
                    mk, s, _ = inst[0]
                    rec, prec = (mk & gt).sum() / max(gt.sum(), 1), (mk & near).sum() / max(mk.sum(), 1)
                else:
                    s, rec, prec = 0.0, 0.0, 0.0
                stats.setdefault((name, p), []).append((rec, prec, s))
                if p == a.save_prompt:
                    saved.setdefault(name, []).append((np.packbits(inst[0][0]) if inst else np.zeros(0, np.uint8), s))
            if i < 2:
                tiles.append((name, i, rgb, gt))
    print(f"{'object':20s} " + " ".join(f"{p[:11]:>11s}" for p in PROMPTS))
    names = sorted({k[0] for k in stats}, key=lambda n: list(stats).index((n, PROMPTS[0])))
    for n in names:
        print(f"{n:20s} " + " ".join(f"{np.mean([r for r, _, _ in stats[n, p]]):4.2f}/{np.mean([q for _, q, _ in stats[n, p]]):4.2f}  "
                                     for p in PROMPTS))
    print("recall/precision of the best instance, mean over views; share of views with recall >= 0.5:")
    for p in PROMPTS:
        v = [r for n in names for r, _, _ in stats[n, p]]
        print(f"  {p:14s} {np.mean(np.array(v) >= 0.5):.2f}")
    if a.save:
        np.savez_compressed(a.save, **{f"{n}_mask": np.array([m for m, _ in v], dtype=object) for n, v in saved.items()},
                            **{f"{n}_score": np.array([s for _, s in v]) for n, v in saved.items()})
    if a.sheet:
        Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
        best = max(PROMPTS, key=lambda p: np.mean([r for n in names for r, _, _ in stats[n, p]]))
        out = []
        for name, i, rgb, gt in tiles:
            inst = sam(rgb, best, threshold=a.threshold)
            im = rgb.copy()
            if inst:
                im[inst[0][0]] = (0.5 * im[inst[0][0]] + [127, 0, 0]).astype(np.uint8)
            im[gt] = (0.5 * im[gt] + [0, 127, 0]).astype(np.uint8)
            im = cv2.resize(im, (320, 240))
            cv2.putText(im, f"{name} {best}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            out.append(im)
        while len(out) % 4:
            out.append(np.zeros_like(out[0]))
        sheet = np.vstack([np.hstack(out[k:k + 4]) for k in range(0, len(out), 4)])
        cv2.imwrite(a.sheet, sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("sheet:", a.sheet, "prompt", best)


if __name__ == "__main__":
    main()
