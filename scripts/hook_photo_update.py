"""The hook map from the hang photos: each run's hook_tips_read.json (tip pixels in its hook / threaded / hung photos),
every hook seen in two or more photos triangulated with the arm model and the wrist camera at each photo's joints,
written to real/scene/1221b/hook_tips_photo.json (base_link, as hook_tips_close.json), which real_pick uses over the
close-up and far maps. 2026-12-22: hooks 2-6 all 10-15 mm -y and 4 mm +x of the 12-21 map (1222_2209, the centre try
threaded between hooks).

    python hook_photo_update.py 1222_2209 [more runs]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import real_pick as rp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "real/scene/1221b/hook_tips_photo.json"


def main():
    P = rp.Planner()
    views = {}                                               # hook -> [(camera, uv, "run/photo")]
    for run in sys.argv[1:]:
        d = ROOT / "real/pick" / run
        for photo, tips in json.load(open(d / "hook_tips_read.json"))["tips_px"].items():
            cam = P.camera(P.model_q(np.array(json.load(open(d / f"{photo}.json"))["q_deg"])))
            for k, uv in tips.items():
                views.setdefault(int(k), []).append((cam, np.array(uv, float), f"{run}/{photo}"))
    tips, info = {}, {}
    for k in sorted(views):
        vs = views[k]
        if len(vs) < 2:
            continue
        E = np.asarray(P.hooks[k][0])
        s = least_squares(lambda X: np.concatenate([P.project(c, X)[0] - uv for c, uv, _ in vs]), E)
        r = np.sqrt((s.fun ** 2).reshape(-1, 2).sum(1))
        tips[str(k)] = ((s.x - P.base) @ P.Rb).round(5).tolist()
        info[str(k)] = dict(photos=[n for _, _, n in vs], residual_px=r.round(1).tolist(),
                            moved_desk_mm=((s.x - E) * 1e3).round(1).tolist())
        print(f"hook {k}: {len(vs)} photos, moved desk mm {np.round((s.x - E) * 1e3, 1)}, residual px {np.round(r, 1)}")
    json.dump({"tips_base_m": tips, "info": info, "runs": sys.argv[1:]}, open(OUT, "w"), indent=1)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
