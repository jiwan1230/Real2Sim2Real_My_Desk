"""Run from data/loops/. fig_inhand_fit.png: what the top camera gives at the hook front. Per case: SAM3's loop pixels (gray), the
pick-time loop carried into the hand (prior, red), the rigid fit about the pinch (blue), the simulator's loop
(truth, black dashed); all projected into the top image. Re-fitted from the stored data (inhand_fit.fit)."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import inhand_fit as hf, loop_fit as lf
from matplotlib import font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
CASES = [("hangR_cylinder.json", 820025, "원통: 맞춤이 법선을 바로잡음\n(11.7° → 1.7°), 문턱에 걸려 안 씀"),
         ("hangR_box_heavy.json", 820003, "무거운 상자: 돌아간 고리\n(40.6° → 21.9°), 씀"),
         ("hangR_key_big_ring.json", 820001, "큰 링: 틀린 맞춤이 문턱 통과\n(11.1° → 51.4°), 씀")]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
for ax, (fn, seed, title) in zip(axs, CASES):
    r = next(x for x in json.load(open(fn)) if x["seed"] == seed)
    mm = r["R"]["measure"][0]
    dd = {k: np.array(v) for k, v in mm["data"].items()}
    cam = (dd["K"], dd["Rc"], dd["tc"])
    x, rms = hf.fit(cam, dd["p"], dd["R"], dd["P0"], dd["Q"])
    proj = lambda P: lf.project(cam, dd["p"] + np.r_[P, P[:1]] @ dd["R"].T)
    Q = dd["Q"]
    ax.scatter(Q[:, 0], Q[:, 1], s=4, c="#9a9a9a", label="SAM3 \"loop\" 픽셀")
    for P, st, lab in ((dd["P0"], dict(c="#d1495b", lw=2), "집을 때 곡선 (사전)"),
                       (hf.move(x, dd["P0"]), dict(c="#2e86ab", lw=2), "다시 맞춘 곡선"),
                       (dd["P_true"], dict(c="k", lw=1.4, ls="--"), "정답 (평가용)")):
        uv = proj(P)
        ax.plot(uv[:, 0], uv[:, 1], **st, label=lab)
    tcp = lf.project(cam, dd["p"][None])[0]
    ax.plot(*tcp, "k+", ms=12, mew=2, label="TCP (집은 곳)")
    c = Q.mean(0)
    ax.set_xlim(c[0] - 60, c[0] + 60); ax.set_ylim(c[1] + 45, c[1] - 45)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11)
    ax.text(0.02, 0.02, f"RMS {mm['rms_prior_px']:.1f} → {mm['rms_px']:.1f} px", transform=ax.transAxes, fontsize=9)
axs[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
fig.suptitle("고리걸이 앞에서 위 카메라 한 장으로 손 안 고리 다시 재기 (위 카메라 영상 좌표, 고리 주변 120 px)", fontsize=12)
fig.tight_layout()
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "fig_inhand_fit.png", dpi=110)
