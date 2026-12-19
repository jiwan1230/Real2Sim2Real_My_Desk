"""Independent check of Astra's hook_row: index accuracy and tip error vs truth, with depth noise and map shifts."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import hook_row as hr
frames = [dict(np.load(p, allow_pickle=True)) for p in sorted(Path(sys.argv[1], "data").glob("frame_*.npz"))]
def run(noise_mm=0.0, shift=0.0, drop=0, holes=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ok = wrong = amb = 0; err = []; ts = []
    for f in frames:
        depth = f["depth"].copy()
        if noise_mm:
            depth = depth + rng.normal(0, noise_mm / 1000, depth.shape).astype(np.float32) * (depth > 0)
        if holes:
            depth[rng.random(depth.shape) < holes] = 0
        masks, scores = f["masks"], f["scores"]
        if drop:
            keep = np.argsort(scores)[:-drop]
            masks, scores = masks[keep], scores[keep]
        mt = f["map_tip"] + [0, shift, 0]; mb = f["map_base"] + [0, shift, 0]
        t0 = time.perf_counter()
        row = hr.register_row(f["rgb"], depth, f["K"], f["R"], f["t"], masks, scores, mt, mb)
        ts.append(time.perf_counter() - t0)
        if row.ambiguous:
            amb += 1; continue
        for k, h in row.hooks.items():
            e = np.linalg.norm(f["truth_tip"] - h.tip, axis=1)
            if np.argmin(e) + 1 == k and e[k - 1] < 0.0215:
                ok += 1; err.append(e[k - 1] * 1e3)
            else:
                wrong += 1
    err = np.array(err) if err else np.array([np.nan])
    return f"correct {ok:3d} wrong {wrong} ambiguous {amb:2d}/24  tip median {np.nanmedian(err):.2f} P95 {np.nanpercentile(err, 95):.2f} mm  {np.median(ts)*1e3:.0f} ms"
for noise in (0.0, 0.3, 0.6, 1.0, 2.0):
    print(f"depth noise {noise} mm, map 0     :", run(noise))
for shift in (0.043, -0.043, 0.02):
    print(f"depth noise 0 mm,   map {shift:+.3f}:", run(0, shift))
    print(f"depth noise 1 mm,   map {shift:+.3f}:", run(1.0, shift))
print("holes 20 %, noise 0.6 mm          :", run(0.6, holes=0.2))
print("drop top 2, noise 0.6 mm           :", run(0.6, drop=2))
