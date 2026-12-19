"""loop_fit.fit_loop on loop_view_dump.py views with the TRUE wire points in each view (resampled, 1 px noise,
optionally a hidden arc): how well the shape-free curve fit recovers each loop object's loop from the skill's own
looks, apart from whatever finds the wire in the image. --masks: the wire points are instead the pixels of SAM3's
best instance in each view (sam_loop_test.py --save), truth-free.

    python loop_fit_test.py data/loops/views_*.npz [--hide 0.25] [--noise 1.0]
    python loop_fit_test.py data/loops/views_*.npz --masks data/loops/sam_masks_loop.npz
"""
import argparse
from pathlib import Path

import numpy as np

import loop_fit as lf


def resample(uv, n=150):
    Q = np.r_[uv, uv[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(u, s, Q[:, 0]), np.interp(u, s, Q[:, 1])]


def perimeter(P):
    return float(np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--hide", type=float, default=0.0, help="share of the wire hidden per view (one arc)")
    ap.add_argument("--masks", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    masks = np.load(a.masks, allow_pickle=True) if a.masks else None
    for f in a.files:
        z = np.load(f)
        if "P" not in z:
            print(Path(f).stem, "no 3-D truth, skipped")
            continue
        errs = []
        name = Path(f).stem.replace("views_", "")
        for s in np.unique(z["seed"]):
            idx = np.nonzero(z["seed"] == s)[0]
            views = []
            for i in idx:
                if masks is not None:
                    pk = np.asarray(masks[f"{name}_mask"][i], np.uint8)
                    if not len(pk):
                        continue
                    h, w = z["rgb"].shape[1:3]
                    v, u = np.nonzero(np.unpackbits(pk)[:h * w].reshape(h, w))
                    Q = np.c_[u, v][rng.permutation(len(u))[:400]].astype(float)
                else:
                    Q = resample(z["uv"][i]) + rng.normal(0, a.noise, (150, 2))
                    if a.hide:
                        k0 = rng.integers(150)
                        Q = np.roll(Q, -k0, axis=0)[int(a.hide * 150):]
                views.append(((z["K"][i], z["R"][i], z["t"][i]), Q))
            if len(views) < 2:
                errs.append((np.nan, np.nan, np.nan, np.nan, np.nan, len(views), str(z["state"][idx[0]])))
                continue
            fit = lf.fit_loop(views, z["c0"][idx[0]])
            P = z["P"][idx[-1]]
            mean, mx = lf.curve_error(fit["P"], P)
            errs.append((mean * 1e3, mx * 1e3, fit["rms_px"], perimeter(fit["P"]) / perimeter(P), abs(fit["n"] @ np.linalg.svd(P - P.mean(0))[2][2]),
                         len(idx), str(z["state"][idx[0]])))
        e = np.array([x[:5] for x in errs])
        print(f"{name:20s} scenes {len(errs)}  curve err mean {np.round(e[:, 0], 2).tolist()} mm, "
              f"max {np.round(e[:, 1], 2).tolist()} mm, rms {np.round(e[:, 2], 2).tolist()} px, perimeter ratio {np.round(e[:, 3], 2).tolist()}, "
              f"|cos| normal {np.round(e[:, 4], 3).tolist()}, views {[x[5] for x in errs]}, states {[x[6] for x in errs]}")


if __name__ == "__main__":
    main()
