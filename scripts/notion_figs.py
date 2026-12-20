"""Charts and diagrams for the Real2Sim Notion subpages (sim/render_v1/notion/fig_*.png). The numbers are the ones
in the Notion log (4.24 to 4.28); the in-hand loop and the hook come from data/loops (insert_*.json, hook_pts.json).

    python notion_figs.py
"""
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sim/render_v1/notion"
for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    fm.fontManager.addfont(f)
FONT = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
SURF, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#c9c8c2"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"                     # categorical slots 1-3 (validated, light)
plt.rcParams.update({"font.family": FONT, "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "axes.titlepad": 14})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", name)


def hbars(ax, labels, series, total=None, colors=(S1, S2, S3), names=None, ref=None, ref_name=None, fmt="{:.0f}"):
    """Grouped horizontal bars, top to bottom in label order; ref: a gray bar behind each group (capacity)."""
    n, k = len(labels), len(series)
    h = 0.8 / k
    y = np.arange(n)[::-1]
    if ref is not None:
        ax.barh(y, ref, 0.86, color="#efeee9", edgecolor=NEUTRAL, linewidth=1, label=ref_name, zorder=1)
        for yi, v in zip(y, ref):
            ax.text(v, yi + 0.3, f" {fmt.format(v)}", va="center", ha="left", color=INK2, fontsize=9)
    for j, (vals, c) in enumerate(zip(series, colors)):
        yy = y + 0.4 - h * (j + 0.5)
        vv = [np.nan if v is None else v for v in vals]
        ax.barh(yy, vv, h * 0.86, color=c, label=names[j] if names else None, zorder=2)
        for yi, v in zip(yy, vals):
            if v is not None:
                ax.text(v, yi, f" {fmt.format(v)}", va="center", ha="left", color=INK, fontsize=10, zorder=3)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    if total:
        ax.set_xlim(0, total)


def legend(ax, **kw):
    ax.legend(frameon=False, loc=kw.pop("loc", "lower right"), fontsize=11, **kw)


def fig_pick_key(n=6, name="fig_pick_key.png"):
    """4.24 to 4.25: first-try pick on the same 146 dropped-key scenes, by ring state (the first n rows)."""
    rows = ["링 평면 안 접근만\n(4.24 처음)", "+ 수직 쪽으로 돌린 접근\n(4.24)", "+ 실패 감시, 재시도\n(4.24)",
            "새 후보, 정해진 순서\n(4.25)", "새 후보 + scorer v2\n(4.25)", "+ 실패 감시, 재시도\n(4.25)"]
    stand, tilt, lie = [27, 37, 41, 33, 43, 47], [10, 20, 27, 19, 29, 36], [0, 0, 0, 0, 0, 1]
    rows, stand, tilt, lie = rows[:n], stand[:n], tilt[:n], lie[:n]
    fig, ax = plt.subplots(figsize=(10, 1.4 + 0.7 * n))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for vals, c, nm in ((stand, S1, "서기 (53장면)"), (tilt, S2, "기울기 (75)"), (lie, S3, "눕기 (18)")):
        ax.barh(y, vals, 0.62, left=left, color=c, label=nm, edgecolor=SURF, linewidth=2, zorder=2)
        left += vals
    for yi, t in zip(y, left):
        ax.text(t + 1.5, yi, f"{int(t)}", va="center", color=INK, fontsize=12, fontweight="bold")
    if n > 3:
        ax.axhline(n - 3.5, color=NEUTRAL, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(y, rows)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 146)
    ax.set_xlabel("집은 장면 수 (떨어뜨린 키 146장면, 정답 없이, hand-eye 오차)")
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_title("키 집기: 같은 146장면에서 방법을 바꿀 때마다")
    legend(ax, loc="lower right", title="링 상태", title_fontsize=11)
    save(fig, name)


def fig_pick_key_424():
    fig_pick_key(3, "fig_pick_key_424.png")


def fig_hook_reg():
    rows = ["A 실제 선반 위치 (참고)", "B 지도 그대로 (1~2 cm 틀림)", "F 손목 카메라로 고리 줄 등록"]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    hbars(ax, rows, [[33, 6, 32]], total=50)
    ax.set_xlabel("걸려 남은 장면 (50장면, 선반을 지도에서 1~2 cm, 1~3° 옮김)")
    ax.set_title("똑같은 고리 6개: 고리 줄 등록이 지도 오차를 없앰 (4.24)")
    save(fig, "fig_hook_reg.png")


def fig_hang_key():
    rows = ["4.24: 6 cm 들고 운반", "4.25: 13 cm, 바깥으로 기울여 들기", "+ 내려가는 경로도 막힘 검사"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    hbars(ax, rows, [[33, 38, 43], [32, 32, 37]], total=50, names=["A 정답 선반 위치", "F 손목 카메라로 고리 줄 등록"])
    ax.set_xlabel("걸려 남은 장면 (50장면, 선반이 지도와 1~2 cm, 1~3° 어긋남)")
    ax.set_title("키 걸기: 들어 올리는 높이를 바꾼 효과")
    legend(ax, loc="lower right")
    save(fig, "fig_hang_key.png")


OBJ = ["key", "key_small_ring", "key_big_ring", "key_oval_ring", "box_heavy", "cylinder", "light_tag",
       "key_d_ring", "key_carabiner", "disc", "rigid_loop_cylinder", "flat_loop_box"]


def fig_general_pick():
    base = [15, 4, 5, 8, 3, 3, 8, 3, 2, 7, 1, 0]
    loop = [20, 8, 7, 13, 8, 11, 9, 10, 4, 7, 7, 1]
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    hbars(ax, OBJ, [base, loop], total=40, names=["키 스킬 그대로 (합계 59/480)", "고리 모양 가정 없는 인식 --loop (105/480)"])
    ax.axhline(4.5, color=NEUTRAL, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(39, 4.62, "위: 학습 물체 / 아래: 평가만 하는 물체", ha="right", va="bottom", color=INK2, fontsize=10)
    ax.set_xlabel("집은 장면 (물체마다 40장면, 정답 없이)")
    ax.set_title("12개 고리 물체 집기: 키 전용 인식 → 고리 곡선 인식")
    legend(ax, loc="lower right")
    save(fig, "fig_general_pick.png")


def fig_grasp_scorer():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    rows = ["정해진 순서", "키로만 학습한 scorer v2", "여러 물체로 학습한 scorer", "가능한 최대 (후보 중 하나라도)"]
    vals = [86, 98, 103, 118]
    y = np.arange(4)[::-1]
    a1.barh(y, vals, 0.6, color=[S1, S1, S1, "#efeee9"], edgecolor=[S1, S1, S1, NEUTRAL], zorder=2)
    for yi, v in zip(y, vals):
        a1.text(v + 2, yi, f"{v}  ({v / 281:.0%})", va="center", color=INK, fontsize=11)
    a1.set_yticks(y, rows)
    a1.tick_params(axis="y", length=0)
    a1.set_xlim(0, 160)
    a1.grid(axis="x", color=GRID, zorder=0)
    a1.set_xlabel("첫 집기 성공 (281장면, 물체를 통째로 빼고 검증)")
    a1.set_title("후보 고르기: 상한이 낮음")
    bins = ["30~40°", "40~50°", "50~60°"]
    pct = [23, 8, 2.5]
    a2.bar(bins, pct, 0.55, color=S2, zorder=2)
    for i, v in enumerate(pct):
        a2.text(i, v + 0.8, f"{v:g}%", ha="center", color=INK, fontsize=11)
    a2.set_ylim(0, 30)
    a2.grid(axis="y", color=GRID, zorder=0)
    a2.set_xlabel("고리가 수평에서 기운 각")
    a2.set_ylabel("후보 집기 성공률")
    a2.set_title("기울어진 고리일수록 실패")
    save(fig, "fig_grasp_scorer.png")


def fig_hang_AC():
    picked = [13, 10, 11, 11, 9, 11, 8, 5, 1, 9, 8, 1]
    A = [9, 1, 2, 3, 1, 7, 5, 0, 0, 4, 1, 0]
    C = [4, 0, 0, 1, 0, 4, 5, 0, 0, 1, 1, 0]
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    hbars(ax, OBJ, [A, C], ref=picked, ref_name="집은 장면", names=["A 손 안 고리를 다시 잼 (33/97)", "C 집을 때 곡선 그대로 (16/97)"])
    ax.axhline(4.5, color=NEUTRAL, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xlabel("걸린 장면 (물체마다 30장면, 정답 없이 집은 뒤)")
    ax.set_title("모양과 무관한 걸기 (4.27): 키 말고는 잘 안 걸림")
    legend(ax, loc="lower right")
    save(fig, "fig_hang_AC.png")


def fig_insert():
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    rows = ["기본 삽입 (키 스킬 값)", "고정 순서 (기본, 안 되면 다음)", "무작위 하나 (기댓값)", "학습한 scorer", "가능한 최대"]
    vals = [64, 73, 79, 107, 140]
    y = np.arange(5)[::-1]
    ax.barh(y, vals, 0.6, color=[S1, S1, S1, S2, "#efeee9"], edgecolor=[S1, S1, S1, S2, NEUTRAL], zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + 2, yi, f"{v}  ({v / 210:.0%})", va="center", color=INK, fontsize=11)
    ax.set_yticks(y, rows)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 210)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_xlabel("걸린 상태 (집은 210개 상태, 물체를 통째로 빼고 검증)")
    ax.set_title("삽입 고르기, 오프라인 (4.28)")
    save(fig, "fig_insert_offline.png")
    obj = OBJ[:7] + OBJ[7:]
    picked = [13, 8, 8, 10, 10, 12, 7, 5, 2, 8, 7, 1]
    A = [9, 2, 1, 1, 0, 9, 5, 0, 1, 2, 0, 0]
    F = [9, 2, 1, 4, 0, 9, 6, 0, 1, 3, 1, 0]
    L = [7, 3, 6, 7, 0, 11, 5, 0, 1, 4, 1, 0]
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    hbars(ax, obj, [A, F, L], ref=picked, ref_name="집은 장면",
          names=["A 기본 삽입 (학습 27/68, 평가 3/23)", "F 고정 순서 (31/68, 5/23)", "L 학습한 삽입 (39/68, 6/23)"])
    ax.axhline(4.5, color=NEUTRAL, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(13.8, 4.62, "위: 학습 물체 / 아래: 평가만 하는 물체", ha="right", va="bottom", color=INK2, fontsize=10)
    ax.set_xlim(0, 14)
    ax.set_xlabel("걸린 장면 (물체마다 30장면, 정답 없이 집은 뒤)")
    ax.set_title("삽입 고르기, 실제 실행 (4.28)")
    legend(ax, loc="lower right")
    save(fig, "fig_insert_online.png")


def fig_inhand():
    """One held key_oval_ring loop in the TCP frame: face-on (the loop's plane) and edge-on (the normal)."""
    s = next(s for s in json.load(open(ROOT / "data/loops/insert_key_big_ring.json")) if s.get("tries"))
    P = np.array(s["loop_hand_mm"])
    b = np.array(s["body_hand_mm"])
    Q = np.r_[P, P[:1]]
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    t = (0.5 * (Q[1:] + Q[:-1]) * seg[:, None]).sum(0) / seg.sum()
    k = np.linalg.svd(P - t)[2][2]
    if (b - t) @ k > 0:
        k = -k                                                    # drawn with the body on the -k side (below)
    u = t - (t @ k) * k
    u /= np.linalg.norm(u)
    v = np.cross(k, u)
    F = np.c_[u, v, k]                                            # loop frame: u (pinch→target), v, k (normal)
    p2, t2, b2 = P @ F, t @ F, b @ F
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.6))
    curve = np.r_[p2, p2[:1]]
    a1.plot(curve[:, 0], curve[:, 1], color=INK2, linewidth=2.5)
    a1.plot(0, 0, "o", ms=11, color=S2, zorder=4)
    a1.text(1.2, 1.6, "집은 점 (TCP)", color=S2, fontsize=12, ha="left")
    a1.plot(t2[0], t2[1], "o", ms=11, color=S1, zorder=4)
    a1.text(t2[0] + 1, t2[1] + 1.6, "목표점\n(곡선의 무게중심)", color=S1, fontsize=12, ha="left")
    a1.add_patch(FancyArrowPatch((0, 0), (t2[0], t2[1]), arrowstyle="-|>", mutation_scale=18, color=S1, linewidth=2))
    a1.text(t2[0] * 0.5, -2.8, "u: 들어가는 방향", color=S1, fontsize=12, ha="center")
    a1.set_aspect("equal")
    a1.set_title("고리 평면에서 본 손 안 고리")
    a1.set_xlabel("u (mm)")
    a1.set_ylabel("v (mm)")
    a1.grid(color=GRID)
    a2.plot(curve[:, 0], curve[:, 2], color=INK2, linewidth=2.5)
    a2.axhline(0, color=NEUTRAL, linestyle=(0, (4, 3)))
    a2.plot(0, 0, "o", ms=11, color=S2, zorder=4)
    a2.plot(t2[0], 0, "o", ms=11, color=S1, zorder=4)
    a2.add_patch(FancyArrowPatch((t2[0], 0), (t2[0], 12), arrowstyle="-|>", mutation_scale=18, color=S3, linewidth=2))
    a2.text(t2[0] + 1.5, 10, "k: 고리 법선\n→ 고리걸이에서는 수직에서 β 기운 축", color=S3, fontsize=12)
    a2.plot(b2[0], b2[2], "s", ms=13, color=INK, zorder=4)
    a2.text(b2[0] - 2.5, b2[2], "몸체 무게중심: 고리 평면 아래로\n오게 법선 부호를 고름", color=INK, fontsize=12, ha="right", va="center")
    a2.set_aspect("equal")
    a2.set_ylim(min(b2[2], -5) - 14, 20)
    a2.set_title("옆에서 본 모습 (고리 평면이 가로선)")
    a2.set_xlabel("u (mm)")
    a2.set_ylabel("k (mm)")
    a2.grid(color=GRID)
    fig.suptitle(f"모양과 무관한 걸기: 손 안 고리 곡선만으로 목표점과 손 자세를 계산 (key_big_ring, 장면 {s['seed']})",
                 x=0.01, y=1.04, ha="left", fontsize=14, color=INK)
    save(fig, "fig_inhand.png")


def fig_insert_params():
    """The hook's profile (x-z, mm from the bend) and the loop's way in with hang_key's numbers."""
    beta, gamma, delta = np.radians(30), np.radians(30), 5.0
    Bw, Ew = np.array([644.0, 338.9]), np.array([633.6, 352.0])  # bend, tip end (x, z, mm)
    o = Bw
    B, E = Bw - o, Ew - o
    A = np.array([np.cos(beta), np.sin(beta)])                    # the loop's plane trace, pinch to target
    W = np.array([np.cos(gamma), -np.sin(gamma)])                 # the way in
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.add_patch(Rectangle((633 - o[0], 362 - o[1]), 32, 33, color="#d9d8d2", zorder=1))
    ax.text(649 - o[0], 378.5 - o[1], "선반 트레이", ha="center", va="center", color=INK2, fontsize=12)
    ax.add_patch(Rectangle((665 - o[0], 330 - o[1]), 3, 35, color="#d9d8d2", zorder=1))
    ax.plot([B[0], 665 - o[0]], [0, 0], color="#7d7c77", linewidth=9, solid_capstyle="butt", zorder=2)
    ax.plot([E[0], B[0]], [E[1], B[1]], color="#7d7c77", linewidth=9, solid_capstyle="round", zorder=2)
    way = [E - delta * A - 30 * W - 40 * A, E - delta * A - 30 * W, E - delta * A, B - delta * A + [2, 0]]
    r = 11.5
    shades = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]
    for n, (p, c) in enumerate(zip(way, shades), 1):
        a, b = p - r * A, p + r * A
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, linewidth=4, solid_capstyle="round", zorder=3)
        ax.plot(*p, "o", color=c, ms=7, zorder=4)
        ax.plot(*a, "s", color=S2, ms=8, zorder=4)
        ax.text(p[0] - 1.5, p[1] + 2.5, str(n), color=c, fontsize=14, fontweight="bold", ha="right", va="bottom", zorder=5)
    for p0, p1 in zip(way, way[1:]):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, color=NEUTRAL, linewidth=1.4,
                                     shrinkA=6, shrinkB=6, zorder=2))
    ax.text(10, -5.5, "고리걸이 받침 (21 mm)", ha="center", va="top", color=INK2, fontsize=11)
    ax.text(4, 10, "꺾인 끝 (50°)", ha="left", va="center", color=INK2, fontsize=11)
    p = way[0]
    ax.plot([p[0], p[0] + 24], [p[1], p[1]], color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.add_patch(Arc(p, 34, 34, theta1=0, theta2=np.degrees(beta), color=S1, linewidth=1.6))
    ax.text(p[0] + 19, p[1] + 0.8, "β 고리 평면 기울기 30°", color=S1, fontsize=12, va="bottom")
    p = way[1]
    ax.plot([p[0], p[0] + 24], [p[1], p[1]], color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.add_patch(Arc(p, 40, 40, theta1=-np.degrees(gamma), theta2=0, color=S3, linewidth=1.6))
    ax.add_patch(FancyArrowPatch(p, p + 22 * W, arrowstyle="-|>", mutation_scale=16, color=S3, linewidth=2, zorder=5))
    ax.text(-47, 15, "γ 들어가는 각 30°", color=S3, fontsize=12, va="center")
    q = way[2]
    ax.add_patch(FancyArrowPatch(q, q + delta * A, arrowstyle="|-|", mutation_scale=5, color=INK, linewidth=1.4, zorder=6))
    ax.annotate("δ 깊이 5 mm: 끝이 목표점보다 더 들어감", q + 0.5 * delta * A, (-8, -22), color=INK, fontsize=11, ha="left",
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8, shrinkB=2))
    ax.text(-93, -14, "1  아래 뒤에서 시작 (2보다 4 cm 뒤)\n2  고리걸이 끝에서 들어가는 방향으로 3 cm 밖\n"
                      "3  고리걸이 끝이 고리 안, 먼 철사 가까이\n4  꺾인 곳을 지나 받침 위 → 놓고 3.5 cm 빼기",
            va="top", fontsize=11.5, color=INK, linespacing=1.6)
    ax.plot([], [], "s", color=S2, ms=8, label="집은 점 (손가락)")
    ax.plot([], [], "o", color=S1, ms=7, label="목표점 (고리 무게중심)")
    ax.legend(frameon=False, loc="lower right", fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlim(-95, 35)
    ax.set_ylim(-45, 60)
    ax.set_xlabel("x (mm, 로봇 → 벽)")
    ax.set_ylabel("z (mm)")
    ax.grid(color=GRID)
    ax.set_title("키 스킬의 삽입 경로 (옆에서 본 고리걸이, 고리는 가장자리로 보임)")
    ax.text(-93, 57, "학습하는 6개 변수: β (10~50°), γ (10~45°), δ (0~10 mm),\n"
                     "roll (들어가는 방향 둘레로 고리 회전, ±30°), shift (목표점 이동, -4~6 mm),\n"
                     "ψ (고리 축 둘레로 손을 돌림, ±90°: 고리걸이 뒤가 아니라 옆에서 들어감)",
            va="top", fontsize=11, color=INK2, bbox=dict(boxstyle="round,pad=0.5", fc="#f3f2ee", ec=GRID))
    save(fig, "fig_insert_params.png")


STAGES = [
    ("0  장면 만들기", "12-17~18", "실제 책상 → iPhone 촬영, COLMAP, dense → MuJoCo 장면 (물체 42개)",
     "시뮬레이터에 책상과 고리 선반이 생김"),
    ("1  스크립트 걸기", "4.19~4.20", "링 자세를 시뮬레이터에서 읽고 손으로 짠 경로로 PiPER가 집어 걺",
     "고리 5개 모두 걸림. 하지만 로봇은 링 자세를 모름"),
    ("2  링 인식으로 집기", "4.21~4.23", "손목 카메라 2시점 + 링 랜드마크 신경망 → 링 원 맞춤",
     "집기 92/98 = 정답 자세 전문가. 하지만 키 위치, 충돌, 카메라는 정답"),
    ("3  실제 로봇 조건", "4.24", "SAM3, 깊이 지도, hand-eye 오차, 키 무게, 떨어뜨린 키, 실패 감시",
     "기울어진 링을 거의 못 집음 (75 중 10) → 돌린 접근, 감시 → 146 중 68"),
    ("4  집기를 학습", "4.25", "후보마다 실제로 집어 보고 성공 확률을 학습 (grasp scorer), 13 cm 들기",
     "집기 72 (감시 포함 84)/146, 걸기 43/50"),
    ("5  다른 고리 물체", "4.26", "12개 물체에 키 스킬 그대로 → 59/480. 링 반지름, 물체 이름 가정이 원인",
     "SAM3 \"loop\" + 곡선 맞춤 → 105/480"),
    ("6  모양과 무관한 걸기", "4.27", "손 안 고리 곡선에서 목표점, 손 자세 계산. 여러 물체 grasp scorer",
     "걸기 33/97. 키에 맞춘 삽입 경로라 다른 고리는 실패"),
    ("7  삽입을 학습", "4.28", "삽입 6개 변수를 손 안 고리에 맞게 고르는 scorer",
     "학습 물체 40 → 57%, 처음 보는 물체는 그대로 (26~30%)"),
    ("8  지금 막힌 곳", "", "운반 중 손 안 고리 회전, 한 가지 삽입 경로로 안 되는 모양, 집는 자세",
     "다음 방향은 사용자 결정"),
]


def fig_flow():
    fig = plt.figure(figsize=(12, 14.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 14.5)
    ax.axis("off")
    ax.text(0.4, 14.05, "Real2Sim 키 걸기: 접근 방식이 바뀐 과정", fontsize=20, fontweight="bold", color=INK)
    ax.text(0.4, 13.6, "각 단계에서 드러난 문제가 다음 단계의 출발점", fontsize=13, color=INK2)
    h, gap, top = 1.18, 0.30, 13.15
    for i, (name, date, did, res) in enumerate(STAGES):
        y = top - i * (h + gap) - h
        last = i == len(STAGES) - 1
        ax.add_patch(FancyBboxPatch((0.4, y), 11.2, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="#fdf1ec" if last else "#f3f2ee", ec=S2 if last else GRID, lw=1.4))
        ax.add_patch(Rectangle((0.4, y), 0.09, h, color=S2 if last else S1))
        ax.text(0.75, y + h - 0.33, name, fontsize=14.5, fontweight="bold", color=INK, va="center")
        ax.text(11.4, y + h - 0.33, date, fontsize=11.5, color=INK2, va="center", ha="right")
        ax.text(0.75, y + h - 0.72, "한 것   " + did, fontsize=11.5, color=INK, va="center")
        ax.text(0.75, y + h - 1.0, "결과   " + res, fontsize=11.5, color=S1 if not last else S2, va="center")
        if not last:
            ax.add_patch(FancyArrowPatch((6, y), (6, y - gap), arrowstyle="-|>", mutation_scale=14, color=NEUTRAL, lw=1.5))
    save(fig, "fig_flow.png")


def thumb(path, box=None, size=None):
    """An image (optionally cropped to box = (x0, y0, x1, y1) in pixels, then resized) as an RGB array."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if box:
        im = im.crop(box)
    if size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im)


def fig_charuco():
    """One frame's ChArUco corners (the detections used for the scale) on the photo, cropped to the board."""
    det = json.load(open(ROOT / "capture/charuco_detections.json"))["detections"]["A/00647.jpg"]
    xy = np.array(det["xy"])
    lo, hi = xy.min(0) - 260, xy.max(0) + 260
    im = thumb(ROOT / "capture/frames/A/00647.jpg", (*lo.astype(int), *hi.astype(int)))
    fig, ax = plt.subplots(figsize=(8, 8 * im.shape[0] / im.shape[1]))
    ax.imshow(im)
    ax.scatter(*(xy - lo).T, s=60, facecolor="none", edgecolor=S2, linewidth=2)
    ax.axis("off")
    ax.set_title("A/00647: ChArUco 코너 24개 검출 (주황 원)", fontsize=14)
    save(fig, "fig_charuco.png")


SCENE_STEPS = [
    ("1  촬영", "iPhone 15 Pro 4K 영상 2개\nA 전체 108초, B 근접 148초", ("capture/frames/A/02160.jpg", None)),
    ("2  카메라 자세 (SfM)", "COLMAP: 650장 자세 + 점 22.7만 개\n재투영 오차 1.1 px",
     ("sim/render_v1/notion/story/scene_paths.png", (180, 120, 1480, 900))),
    ("3  실제 크기", "ChArUco 칸 35 mm로 축척\n1단위 = 0.1594 m, 잔차 0.45 mm", ("sim/render_v1/notion/fig_charuco.png", None)),
    ("4  Dense 점군", "airslab GPU로 MVS\n점 268만 개", ("sim/render_v1/notion/story/dense_front.png", None)),
    ("5  위에서 잰 치수", "높이 지도에서 물체별 영역\n중심, 크기, 방향, 높이", ("recon/topdown/dense_height.png", (130, 40, 900, 560))),
    ("6  MuJoCo 장면", "도형 조합 MJCF, 물체 42개\n+ 가상 PiPER", ("sim/render_v1/A_00001.jpg", (1280, 0, 2560, 720))),
    ("7  사진과 겹쳐 보기", "COLMAP 자세 그대로 렌더해\n사진 윤곽과 비교", ("sim/render_v1/overview.jpg", (0, 0, 640, 360))),
]


def fig_scene_pipeline():
    fig = plt.figure(figsize=(14, 8.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    ax.text(0.3, 8.0, "RGB 영상만으로 시뮬레이션 장면까지 (12-17~18)", fontsize=19, fontweight="bold", color=INK, va="center")
    ax.text(0.3, 7.55, "깊이 센서 없이 휴대폰 영상만 사용. 크기는 인쇄한 ChArUco 판 하나로 맞춤", fontsize=12.5, color=INK2, va="center")
    w, h, gx = 3.2, 1.8, 0.27
    cells = [(0.3 + i * (w + gx), 4.0) for i in range(4)] + [(0.3 + i * (w + gx), 0.35) for i in range(4)]
    for k, ((title, note, (path, box)), (x, y)) in enumerate(zip(SCENE_STEPS, cells)):
        ax.add_patch(FancyBboxPatch((x, y), w, 3.2, boxstyle="round,pad=0,rounding_size=0.1", fc="#f3f2ee", ec=GRID, lw=1.2))
        ax.text(x + 0.15, y + 2.95, title, fontsize=13.5, fontweight="bold", color=INK, va="center")
        im = thumb(ROOT / path, box)
        r = im.shape[1] / im.shape[0]
        iw = min(w - 0.3, h * r)
        ih = iw / r
        ax.imshow(im, extent=(x + (w - iw) / 2, x + (w + iw) / 2, y + 0.78, y + 0.78 + ih), zorder=2)
        ax.text(x + 0.15, y + 0.42, note, fontsize=10.5, color=INK2, va="center", linespacing=1.4)
        if k in (0, 1, 2, 4, 5):
            ax.add_patch(FancyArrowPatch((x + w + 0.02, y + 1.7), (x + w + gx - 0.02, y + 1.7), arrowstyle="-|>",
                                         mutation_scale=13, color=NEUTRAL, lw=1.5))
    xa, xb, ym = cells[3][0] + w / 2, cells[4][0] + w / 2, 3.775          # row change runs through the gap between rows
    ax.plot([xa, xa, xb], [4.0, ym, ym], color=NEUTRAL, lw=1.5, solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch((xb, ym), (xb, 3.55), arrowstyle="-|>", mutation_scale=13, color=NEUTRAL, lw=1.5))
    x, y = cells[7]
    ax.add_patch(FancyBboxPatch((x, y), w, 3.2, boxstyle="round,pad=0,rounding_size=0.1", fc="#fdf1ec", ec=S2, lw=1.4))
    ax.text(x + 0.15, y + 2.95, "8  디테일 반복", fontsize=13.5, fontweight="bold", color=INK, va="center")
    ax.text(x + 0.15, y + 1.55, "어긋난 곳 찾기\n→ 측정으로 확인\n→ 고치기\n→ 물리 검사\n→ 다시 겹쳐 보기", fontsize=11.5,
            color=INK, va="center", linespacing=1.55)
    ax.text(x + 0.15, y + 0.3, "12-17~18 동안 7번", fontsize=10.5, color=S2, va="center")
    ax.add_patch(FancyArrowPatch((cells[6][0] + w + 0.02, y + 1.7), (x - 0.02, y + 1.7), arrowstyle="<|-|>",
                                 mutation_scale=13, color=S2, lw=1.5))
    save(fig, "fig_scene_pipeline.png")


LOOP = [
    ("① 사진 시점으로 렌더해 겹쳐 보기", "render_compare, photo_check\nCOLMAP 카메라 자세 그대로"),
    ("② 어긋난 곳 찾기", "나, Astra 리뷰 (영역 5개 × 사진 2장),\n사용자 (뷰어에서 직접 만져 봄)"),
    ("③ 측정으로 확인", "dense 높이, 근접 dense, 사진 삼각측량,\ndense 색. 맞는 지적만 고침"),
    ("④ 고치기", "치수, 도형 조합, depth 메쉬, Astra 모양\n(위치는 측정값으로 고정)"),
    ("⑤ 물리 검사", "settle, push, drop, 걸기 시험\n안 되면 접촉 설정까지 고침"),
]


def fig_detail_loop():
    fig = plt.figure(figsize=(11, 8.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-5.6, 5.6)
    ax.set_ylim(-4.15, 4.6)
    ax.axis("off")
    ax.text(-5.4, 4.3, "디테일을 잡아가는 반복", fontsize=19, fontweight="bold", color=INK, va="center")
    R, bw, bh = 3.4, 3.2, 1.25
    pos = [(R * math.sin(2 * math.pi * k / 5), R * math.cos(2 * math.pi * k / 5) - 0.35) for k in range(5)]
    for (title, note), (x, y) in zip(LOOP, pos):
        ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="#f3f2ee", ec=GRID, lw=1.3, zorder=2))
        ax.text(x - bw / 2 + 0.15, y + 0.3, title, fontsize=13, fontweight="bold", color=INK, va="center", zorder=3)
        ax.text(x - bw / 2 + 0.15, y - 0.22, note, fontsize=10, color=INK2, va="center", linespacing=1.4, zorder=3)
    for k in range(5):
        (x0, y0), (x1, y1) = pos[k], pos[(k + 1) % 5]
        v = np.array([x1 - x0, y1 - y0])
        s = min(bw / 2 / abs(v[0]) if abs(v[0]) > 1e-6 else 9, bh / 2 / abs(v[1]) if abs(v[1]) > 1e-6 else 9)
        a, b = np.array([x0, y0]) + v * (s + 0.06), np.array([x1, y1]) - v * (s + 0.06)   # box edge to box edge
        ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), connectionstyle="arc3,rad=-0.2", arrowstyle="-|>",
                                     mutation_scale=16, color=S1, lw=2, zorder=1))
    ax.text(0, -0.25, "보이는 것은 사진으로 찾고\n판단은 측정으로", fontsize=13.5, color=INK, ha="center", va="center",
            linespacing=1.5, fontweight="bold")
    save(fig, "fig_detail_loop.png")


PHASES = [("hung", "걸림", S1), ("carry", "들기, 운반 중 빠짐", S2), ("thread", "끼우다 빠짐", S3),
          ("miss", "고리걸이가 비켜감", "#eda100"), ("release", "놓을 때, 놓은 뒤 떨어짐", "#e87ba4"),
          ("noplan", "손이 안 닿음 (계획 없음)", NEUTRAL)]        # slots 1-5 validated (light), labels in the bars


def phase(r):
    """Where one run_hang episode ended (loop_video.outcome's categories; lifting folded into the carry)."""
    lost = r.get("lost") or ""
    if "plan_failed" in r:
        return "noplan"
    if r.get("after"):
        return "hung"
    if lost in ("rise", "aside", "carry"):
        return "carry"
    if lost.startswith("way"):
        return "thread"
    return "release" if r.get("carried") or r.get("placed") else "miss"


def branch_L():
    """Branch L per object: training objects from chain15 (truth-free pick, hangI_*), held-out objects from the
    privileged-pick rerun (hangP3_*), which picked more of them."""
    files = [f"hangI_{o}.json" for o in OBJ[:7]] + [f"hangP3_{o}.json" for o in OBJ[7:]]
    return [[e["L"] for e in json.load(open(ROOT / "data/loops" / f)) if e.get("picked")] for f in files]


def split_rows(ax, x):
    ax.axhline(4.5, color=NEUTRAL, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(x, 4.62, "학습 물체 (정답 없이 집음)", ha="right", va="bottom", color=INK2, fontsize=10)
    ax.text(x, 4.38, "평가만 하는 물체 (정답 곡선으로 집음)", ha="right", va="top", color=INK2, fontsize=10)


def fig_fail_phase():
    counts = np.array([[sum(phase(r) == k for r in eps) for k, _, _ in PHASES] for eps in branch_L()])
    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    y = np.arange(len(OBJ))[::-1]
    left = np.zeros(len(OBJ))
    for j, (_, name, c) in enumerate(PHASES):
        v = counts[:, j]
        ax.barh(y, v, 0.66, left=left, color=c, edgecolor=SURF, linewidth=2, label=name, zorder=2)
        for yi, l, vi in zip(y, left, v):
            if vi:
                ax.text(l + vi / 2, yi, str(vi), ha="center", va="center", fontsize=10, color="white" if c == S1 else INK)
        left += v
    for yi, n in zip(y, left):
        ax.text(n + 0.15, yi, f"{int(n)}", va="center", color=INK2, fontsize=10)
    ax.set_yticks(y, OBJ)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 14)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    split_rows(ax, 13.8)
    ax.set_xlabel("집은 장면 (학습한 삽입 L)")
    ax.set_title("걸기는 어디서 실패하나 (4.28 결과를 단계별로)", pad=64)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=10.5)
    save(fig, "fig_fail_phase.png")


def swarm(xs, dx=1.2, dy=0.1):
    """Vertical offsets so that dots closer than dx in x do not cover each other (centred, alternating)."""
    placed, out = [], []
    for x in xs:
        for k in range(40):
            off = (k + 1) // 2 * dy * (1 if k % 2 else -1)
            if all(abs(x - px) >= dx or abs(off - po) >= dy * 0.95 for px, po in placed):
                break
        placed.append((x, off))
        out.append(off)
    return out


def fig_drift():
    """How far the held loop turned in the hand during the carry (run_hang's drift: the loop normal at the hook vs at
    planning), branch L. Episodes without a plan or that lost the loop before the hook are left out."""
    fig, ax = plt.subplots(figsize=(9.5, 11))
    for i, eps in enumerate(branch_L()):
        yi = len(OBJ) - 1 - i
        d = sorted((r["drift_mm_deg"][1], not r["after"]) for r in eps if "drift_mm_deg" in r
                   and (r.get("lost") or "") not in ("rise", "aside", "carry"))
        if not d:
            ax.text(0, yi, "  6번 모두 고리걸이 전에 손에서 빠짐", va="center", color=INK2, fontsize=10)
            continue
        x = np.array([v for v, _ in d])
        y = yi + np.array(swarm(x))
        for bad, c, name in ((False, S1, "걸림"), (True, S2, "안 걸림")):
            sel = np.array([b == bad for _, b in d])
            ax.scatter(x[sel], y[sel], s=30, color=c, edgecolor=SURF, linewidth=1.2, zorder=3,
                       label=name if i == 0 else None)
    ax.set_yticks(np.arange(len(OBJ))[::-1], OBJ)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-2, 90)
    ax.set_ylim(-0.6, len(OBJ) - 0.4)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    split_rows(ax, 88)
    ax.set_xlabel("고리걸이 앞에서 손 안 고리 법선이 계획 때와 다른 각도 (°)")
    ax.set_title("운반 중 손 안 고리 회전: 상자와 고정 고리 원통이 크게 돈다")
    legend(ax, loc="lower right")
    save(fig, "fig_drift.png")


MON = [("찾기", "위 카메라 SAM3\n\"key fob\" + 깊이"), ("보기", "손목 카메라 2시점\n링 랜드마크 → 링 원"),
       ("집기", "링 철사를 집고\n6 cm 들기"), ("운반", "고리 번호는\n집기 전에 고정"), ("걸기", "고리 끝에 끼우고\n놓기"),
       ("확인", "걸려 있나")]


def fig_monitor():
    """key_monitor.py: the pick-and-hang stages and the numeric checks that send the robot back (4.24)."""
    fig = plt.figure(figsize=(14, 7.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.text(0.3, 7.25, "실패 감시: 단계마다 숫자 조건으로 판단하고 되돌아감", fontsize=19, fontweight="bold", color=INK, va="center")
    ax.text(0.3, 6.8, "ReKep 방식 (단계 끝 조건 + 단계 내내 지킬 조건), 20 Hz. 에이전트 판단 없음. 로봇은 집게 간격과 카메라만 봄",
            fontsize=12, color=INK2, va="center")
    w, h, gx, y = 1.95, 1.35, 0.35, 3.75
    xs = [0.3 + i * (w + gx) for i in range(len(MON))]
    cx = [x + w / 2 for x in xs]
    for (name, note), x in zip(MON, xs):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc="#f3f2ee", ec=GRID, lw=1.3))
        ax.text(x + w / 2, y + h - 0.33, name, fontsize=14, fontweight="bold", color=INK, ha="center", va="center")
        ax.text(x + w / 2, y + 0.45, note, fontsize=10, color=INK2, ha="center", va="center", linespacing=1.35)
    for x0, x1 in zip(xs, xs[1:]):
        ax.add_patch(FancyArrowPatch((x0 + w + 0.03, y + h / 2), (x1 - 0.03, y + h / 2), arrowstyle="-|>",
                                     mutation_scale=13, color=NEUTRAL, lw=1.5))

    def back(i, j, yb, col):                                       # down from box i, along yb, up into box j
        ax.plot([cx[i], cx[i], cx[j]], [y - 0.02, yb, yb], color=col, lw=1.8, solid_joinstyle="round")
        ax.add_patch(FancyArrowPatch((cx[j], yb), (cx[j], y - 0.03), arrowstyle="-|>", mutation_scale=14, color=col, lw=1.8))

    back(2, 1, 3.15, S2)
    ax.text(cx[1] + 0.2, 3.0, "잡았나 (집기 끝)", fontsize=11.5, color=S2, fontweight="bold", va="top")
    ax.text(cx[1] + 0.2, 2.65, "6 cm 든 뒤 간격 1.2~2.6 mm (철사 굵기)\n본체가 보이면 TCP 상승의 12 % 이상\n"
            "아니면 grasp_missed → 다시 보고 다시 집기", fontsize=10.5, color=INK, va="top", linespacing=1.45)
    back(3, 0, 1.45, S1)
    ax.text(cx[0] + 0.2, 1.3, "쥐고 있나 (운반 내내)", fontsize=11.5, color=S1, fontweight="bold", va="top")
    ax.text(cx[0] + 0.2, 0.95, "간격 0.6 mm 미만 → dropped → 처음부터\n고리 번호가 바뀌면 wrong_hook, 3번 실패하면 중단",
            fontsize=10.5, color=INK, va="top", linespacing=1.45)
    ax.add_patch(FancyArrowPatch((xs[1] + w * 0.8, y + h + 0.03), (xs[1] + w * 0.2, y + h + 0.03),
                                 connectionstyle="arc3,rad=0.75", arrowstyle="-|>", mutation_scale=14, color=S3, lw=1.8))
    ax.text(xs[1] + w + 0.15, y + h + 0.75, "re-stage", fontsize=11.5, color=S3, fontweight="bold", va="center")
    ax.text(xs[1] + w + 0.15, y + h + 0.33, "링이 60° 넘게 눕거나 랜드마크가 거의 안 보이면 본체를 위에서 집어\n"
            "0.31 m 자리에 3 cm 높이에서 떨어뜨리고 다시 봄 (최대 2번)", fontsize=10.5, color=INK, va="center",
            linespacing=1.45)
    save(fig, "fig_monitor.png")


def fig_candidates():
    """key_pick_eval.candidates (4.25): where on the ring and from which direction the fingers come in."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    R = 11.5
    t = np.linspace(0, 2 * np.pi, 200)
    a1.plot(R * np.cos(t), R * np.sin(t), color="#7d7c77", lw=4)
    a1.add_patch(Rectangle((-7, -R - 26), 14, 28, color="#3a3a38", zorder=1))
    a1.text(0, -R - 13, "본체\n45 g", color="white", ha="center", va="center", fontsize=10.5)
    for k, d in enumerate([0, 15, -15, 30, -30]):
        p = R * np.array([np.sin(np.radians(d)), np.cos(np.radians(d))])
        a1.plot(*p, "o", color=S2 if d == 0 else S1, ms=10, zorder=5)
        a1.add_patch(FancyArrowPatch(p * 2.0, p * 1.12, arrowstyle="-|>", mutation_scale=13, color=S2 if d == 0 else S1,
                                     lw=1.6, zorder=4))
        a1.text(*(p * 2.25), f"{d:+d}°" if d else "위 0°", ha="center", va="center", fontsize=11, color=INK)
    a1.add_patch(Arc((0, 0), 2 * R * 1.55, 2 * R * 1.55, theta1=60, theta2=120, color=INK2, lw=1, ls=(0, (3, 3))))
    a1.set_title("1  링 위 어디를 집나 (링을 정면에서)")
    a1.text(-34, -60, "위 점에서 림을 따라 0, ±15, ±30°\n±60, ±90°도 넣었지만 163번 실행 중 성공 0 → 뺌", fontsize=11,
            color=INK2, va="bottom")
    a1.set_aspect("equal")
    a1.set_xlim(-36, 36)
    a1.set_ylim(-62, 32)
    a1.axis("off")

    th = np.radians(55)                                            # tilt of the ring plane from vertical
    plane = np.array([np.sin(th), np.cos(th)])
    a2.plot([-plane[0] * 30, plane[0] * 22], [-plane[1] * 30, plane[1] * 22], color="#7d7c77", lw=3)
    a2.text(*(-plane * 30 + [1.5, -0.5]), "링 평면 (55° 기운 링)", color=INK2, fontsize=11, ha="left", va="top")
    a2.plot([-30, 30], [-30 * 0 - 14, -14], color=NEUTRAL, lw=1)
    a2.text(29, -15.5, "책상", color=INK2, fontsize=10, ha="right", va="top")
    a2.plot(0, 0, "o", color="#7d7c77", ms=13, zorder=5)
    a2.text(1.8, -2.2, "윗 철사\n(단면)", fontsize=10, color=INK2, va="top")
    vert = np.array([0.0, 1.0])
    cols = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]
    for f, c in zip([0, 1 / 3, 2 / 3, 1], cols):
        ang = th * (1 - f)
        d = np.array([np.sin(ang), np.cos(ang)])
        a2.add_patch(FancyArrowPatch(d * 26, d * 3.2, arrowstyle="-|>", mutation_scale=16, color=c, lw=2.2, zorder=4))
        lab = {0: "0: 링 평면 안 (4.24 전)", 1 / 3: "1/3", 2 / 3: "2/3", 1: "1: 수직으로"}[f]
        a2.text(*(d * 27.5), lab, fontsize=11, color=c, ha="right" if f == 1 else "left", va="bottom")
    for sgn in (1, -1):                                            # finger pads for the vertical approach
        a2.plot([sgn * 3.6, sgn * 3.6], [-1.5, 6], color=INK2, lw=4, alpha=0.45, solid_capstyle="butt")
    a2.add_patch(FancyArrowPatch((-9, 2.2), (-4.4, 2.2), arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.2))
    a2.add_patch(FancyArrowPatch((9, 2.2), (4.4, 2.2), arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.2))
    a2.text(-9.5, 2.2, "손가락이\n닫는 방향", fontsize=10, color=INK2, ha="right", va="center")
    a2.set_title("2  어느 방향에서 내려오나 (윗 철사를 축으로 본 단면)")
    a2.text(-31, -27, "접근을 링 평면에서 수직 쪽으로 0, 1/3, 2/3, 1 돌림. 닫는 방향도 같이 돌아 계속 철사를 가로지름\n"
            "위 점만 링 평면 안에서 ±15, ±30° 더 기울임 (선 링용), 닫는 방향 2개",
            fontsize=10.5, color=INK2, va="bottom", linespacing=1.5)
    a2.set_aspect("equal")
    a2.set_xlim(-32, 36)
    a2.set_ylim(-28, 34)
    a2.axis("off")
    fig.suptitle("집기 후보: 위치 5 × 접근 4 × 닫는 방향 2 (+ 선 링용 기울임), 링 철사, IK, 책상 높이로만 거름",
                 x=0.02, ha="left", fontsize=13, color=INK, y=1.0)
    save(fig, "fig_candidates.png")


def fig_sam_words():
    """sam_loop_test.py (4.26): which word makes SAM3 find the loop wire, no training."""
    words = ["loop", "wire loop", "metal ring", "key ring", "ring", "split ring", "hole"]
    vals = [0.83, 0.82, 0.81, 0.78, 0.63, 0.29, 0.0]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(words))[::-1]
    ax.barh(y, vals, 0.62, color=[S1] + [NEUTRAL] * (len(words) - 1), zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", ha="left", fontsize=11, color=INK)
    ax.set_yticks(y, [f"\"{w}\"" for w in words])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_xlabel("철사 절반 이상을 덮은 마스크가 나온 사진 비율")
    ax.set_title("SAM3에 고리를 어떤 단어로 물을까 (9개 물체 손목 사진 94장, 학습 없음)")
    ax.text(0.99, 0.02, "\"loop\"를 씀. D자 링이 가장 나쁨 (0.28)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=11, color=INK2)
    save(fig, "fig_sam_words.png")


if __name__ == "__main__":
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            globals()[name]()
        raise SystemExit
    fig_pick_key()
    fig_hang_key()
    fig_general_pick()
    fig_grasp_scorer()
    fig_hang_AC()
    fig_insert()
    fig_inhand()
    fig_insert_params()
    fig_flow()
