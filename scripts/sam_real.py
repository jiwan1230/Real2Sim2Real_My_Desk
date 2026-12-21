"""SAM3 on real camera images with the pipeline's prompts ("loop" 0.1 for the wrist looks, "key fob" 0.2 for the
coarse key): per image and prompt, each instance's score and pixel count, an overlay (<out>/<image>_<prompt>.jpg) and
the best instance's mask and box (<out>/<image>_<prompt>.npz).

    python sam_real.py --out ../real/wrist/sam ../real/wrist/*.png
"""
import argparse
import os

import cv2
import numpy as np

import perception as pc

PROMPTS = (("loop", 0.1), ("key fob", 0.2))
COLOURS = ((255, 60, 60), (60, 200, 255), (80, 255, 80), (255, 200, 40))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sam = pc.Sam3()
    for path in a.images:
        rgb = cv2.imread(path)[:, :, ::-1].copy()
        name = os.path.splitext(os.path.basename(path))[0]
        for text, th in PROMPTS:
            res = sorted(sam(rgb, text, th), key=lambda r: -r[1])
            view = rgb.copy()
            for i, (mask, score, box) in enumerate(res[:4]):
                col = np.array(COLOURS[i])
                view[mask] = (0.45 * view[mask] + 0.55 * col).astype(np.uint8)
                x0, y0 = int(box[0]), int(box[1])
                cv2.putText(view, f"{score:.2f}", (x0, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col.tolist(), 2, cv2.LINE_AA)
            cv2.putText(view, f'"{text}" >= {th}: {len(res)} found', (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(a.out, f"{name}_{text.replace(' ', '_')}.jpg"), view[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            if res:
                np.savez_compressed(os.path.join(a.out, f"{name}_{text.replace(' ', '_')}.npz"), mask=res[0][0],
                                    score=res[0][1], box=np.asarray(res[0][2], float))
            found = ", ".join(f"{s:.2f} ({int(m.sum())} px)" for m, s, _ in res[:4]) or "none"
            print(f"{name}  {text!r}: {found}", flush=True)


if __name__ == "__main__":
    main()
