"""The sim's truth-free car-key pick (key_pick_eval.py --loop: SAM3 masks, the wrist looks, the loop fit, the grasp
scorer) on the real PiPER. Wrist D455 turned 180 with the hand-eye of handeye_all_fitJ.json (model q = encoder q +
its joint offsets); the base placed in the desk frame by scene_register.py (base_in_desk.json), so the planner's
world is the real desk frame (desk top z = 0). The sim's top camera is replaced by one wrist overview image: SAM3
"key fob" there, its pixels cut with the desk plane, gives the coarse key c0 and the key's points (fob features).
There is no depth, so no obstacle map: the desk around the key must be clear. The hang is loop_hang_eval's branch K
(the fitted loop carried in the hand, the insertion scorer's order) onto the measured hook tips (hook_locate.py),
with the sim's shelf and partition moved there as the only obstacles; before threading, two wrist views with the
hand turned as it threads, the tip clicked in each, move the threading onto the measured tip (the map from other arm
poses was ~1 cm off there). Every stage that moves the arm waits for y + Enter; Ctrl+C stops sending commands (the
arm holds its last target).

    ssh -N -L 47123:127.0.0.1:47123 airslab &                   # SAM3 (sam3_server.py running there)
    python real_pick.py --out ../real/pick/1221                   # real2sim venv
    python real_pick.py --dry                                     # plan check only: no arm, camera or SAM3
    python real_pick.py --air-test                                # first: the streamed 6 cm line in the air
    python real_pick.py --tip 3                                   # pinch 3 mm nearer the fingertips (fingers stay higher)
    python real_pick.py --hook 3,4 --dry-hang ../real/pick/1221_1514   # hang plans for a recorded pick, no arm
    python real_pick.py --hook-check 4,5,6                        # empty hand: the hook tips measured close up (clicks)
    python real_pick.py --obj keychain                            # another key: SAM3 "keychain" in the overview
    python real_pick.py --flat-floor 3                            # a ring within 30 deg of flat: the corner-first pinch

A ring lying within 30 deg of flat (axis more than FLAT_ELEV up) gets key_pinch_bench.py's corner-first pinch instead
(2026-12-22): the hand turned about its closing axis so one finger corner goes inside the ring, a light 5 N squeeze,
lifted straight up so the ring turns about the wire and stands between the pads; the bench's scorer for ball-joint
keys orders the candidates. The standing-ring pinch is the fallback when none of them passes.

A ring face less than CENTRE_UP (60 deg) up gets centre_grasp_bench.py's centre grasp first (2026-12-22, the user's
idea after the tip pinch closed on nothing on the real arm): the ring's top between the pads' middles, the finger
ends' edges along the wire (the user again after 1222_2011), and the closing fingers stand the ring up; the hang then
takes the ring as standing between the pads (stood), not where it was fitted. Rings standing higher take the across
pinch first, the centre grasp after it.

    python real_pick.py --obj keychain --tip 3 --grasp centre     # the centre grasp only (first real test: lift, no hook)
    python real_pick.py --obj keychain --tip 3 --grasp centre --hook 5,4 --no-prethread   # pick and hang onto the map;
                                                                  # each hang try in hangtry_NN.json (updates)
    python real_pick.py --obj keychain --tip 3 --hook 5,4 --no-prethread --finish-hang ../real/pick/1222_2209:15
                                                                  # a hang stopped after the threading, arm still there:
                                                                  # release, hung photo, answer into hangtry_15.json
Every hang measures the hook rack's shift from the insertion-start photo (auto_hook: tip caps snapped, no clicks),
threads onto it and writes it back to hook_tips_auto.json; --no-autohook for the map alone.
"""
import argparse
import collections
import json
import os
import pickle
import select
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

import key_pick_eval as kpe
import key_pinch_bench as kpb
import key_skill as ks
import loop_fit as lf
import loop_hang as lh
import perception as pc
import piper_hang_demo as hang
import centre_grasp_bench as cgb
import tip_pinch_bench as tpb

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "real/handeye/1221/handeye_all_fitJ.json"
REG = ROOT / "real/scene/1221b/base_in_desk.json"
SCORER = ROOT / "data/loops/grasp_scorer_loop.pkl"
INSERT_SCORER = ROOT / "data/loops/insert_scorer.pkl"   # loop_hang_eval branch K's (chain17: 33 of 89 picked hung)
HOOK_TIPS = ROOT / "real/scene/1221b/hook_tips.json"   # hook_locate.py: the six tip ends in base_link
HOOK_CLOSE = ROOT / "real/scene/1221b/hook_tips_close.json"   # --hook-check's close-up tips, used instead where present
HOOK_PHOTO = ROOT / "real/scene/1221b/hook_tips_photo.json"   # hook_photo_update.py's from the hang photos, over both
HOOK_AUTO = ROOT / "real/scene/1221b/hook_tips_auto.json"     # the last auto_hook shift written back, over all three
DESK_TOUCH = ROOT / "real/scene/1221b/desk_touch.json"   # --touch's result: the arm goes dz_m lower than the model at
                                                 # grasp poses, so every grasp is commanded dz_m higher (--dz overrides)
SAM = (("127.0.0.1", 47123), os.environ.get("REAL2SIM_SAM_KEY", "").encode())
SPEED, SLOW = 15, 8                              # MOVE J speed (%): free moves, settling after a stream
DESCEND_S, LIFT_S = 5.0, 4.0                     # the 6 cm descent and lift, each streamed as one motion (s)
STREAM_HZ, STREAM_SPEED = 100, 30                # targets per second while streaming, and MOVE J's speed cap then (%)
LAG_DEG, LAG_S = 3.0, 0.3                        # a streamed joint this far behind its target stops the stream, plus
                                                 # LAG_S times the target's speed (1221_1746: 3 deg at ~15 deg/s)
ZONE = (0.37, 20.0)                              # overview aim: this far from the base (m), this far right of its x (deg)
OVERVIEWS = ((0.30, 70), (0.25, 60), (0.20, 50), (0.20, 40))   # overview TCP pose: distance (m), deg down (look_poses),
                                                 # the first in reach (2026-12-21: only (0.20, 50), camera 27 cm up)
KEY_H, FOB_TOP = 0.006, 0.010                    # heights (m) the overview's key pixels are put at: c0, the key points
WIRE_SKIP = (0.004, 0.008)                       # off_ring: a key point whose overview ray meets the fitted ring's plane inside
                                                 # the ring or this far past its wire (the second away from the key's side)
                                                 # is the ring's own pixel, not an obstacle (1222_1940: pixels spread +-8 mm)
REGION = (0.20, 0.45)                            # c0 must lie this far from the base (key_pick_eval: 0.2-0.45)
REACH = (0.34, 0.45)                             # c0 the looks reach from the overview, m from the base (2026-12-21
                                                 # grid: kpe.LOOKS from 0.34 m out at -10..70 deg; 0.45 is REGION's)
FLOOR = 0.004                                    # fingers above the desk at the pinch (sim 0.002; +2 mm for desk error)
LINK_CLEAR = 0.010                               # links and the D455 above the desk on free moves (m)
NEAR_BASE = 0.07                                 # links within this of the base axis are not over the desk
OPEN_UM, EFFORT = 2 * round(hang.OPEN * 1e6), 1500   # gripper width when open (0.001 mm), squeeze (0.001 N m)
RELOOK_PX = 0.0                                  # always two more views from higher up (sim: RMS > 3 px): at 45 deg
                                                 # down a flat ring and one standing to face the camera look alike
                                                 # (real/pick/1221_1514 fit_04: a flat ring fitted standing, 18 mm up)
EMPTY_UM = 600                                   # a closed jaw narrower than this holds nothing (sim: 0.6 mm)
D455_BOX = ((-0.075, 0.075), (-0.016, 0.016), (-0.028, 0.002))   # the housing in the colour camera's frame (m)
OBST_CLEAR = 0.010                               # links and the D455 to the shelf, hooks and partition: free moves, carry
THREAD_CLEAR = 0.004                             # the same while threading and backing out (the fingers may meet the
                                                 # target hook, which goes through the loop they hold)
HANG_DEG_S, THREAD_S = 8.0, 3.0                  # carry: mean speed of the fastest joint (deg/s); each threading leg (s)
HANG_TRIES = 50                                  # insertions planned in the scorer's order (all 2 + 48 candidates)
CLOSED = 0.00075                                 # finger travel each side holding the key ring (jaw 1.4-1.5 mm)
RETREAT = 0.06                                   # after backing out of the loop: this far straight back toward the robot
FLAT_ELEV = 60.0                                 # deg: a ring axis this far up (the ring within 30 deg of flat) gets the
                                                 # corner-first pinch (key_pinch_bench: 0.61 of flat rings hang, 0 with
                                                 # the standing-ring pinch, which finds no candidate on most of them)
FLAT_SCORER = ROOT / "data/flat_pinch/key_scorer.pkl"   # the bench's ball-key scorer (FEATURES_V1)
FLAT_F, FLAT_EFFORT = 5.0, 500                   # N per finger it was planned for; gripper effort (0.5 N m ~ 5 N, the
                                                 # official piper_ros node's least; 40 N rated at 4 N m)
FLAT_FLOOR = 0.003                               # the finger ends (REAL_TIP) at least this far above the
                                                 # desk (bench, 47 flat rings R <= 11.5 mm: 0.3-1 mm 0.57, 2-3 mm 0.43-0.47,
                                                 # 4 mm 0.34 hang); --flat-floor
FLAT_WIRE, FLAT_COILS, FLAT_BODY_HZ = 0.0006, 2, 0.004   # the key ring as the scorer sees it (not measured: the user
                                                 # ruled out fitting the key's own numbers)
FLAT_TRIES = 300                                 # candidates tried in the scorer's order
FLAT_LIFT = 0.06                                 # straight up after the squeeze (m)
TIP_SCORER = tpb.SCORER                          # no standing-ring plan: tip_pinch_bench's pinch across the ring's faces
                                                 # at any rim point, the hand tilted up to 50 deg (sim held-out: first
                                                 # pick held 0.90; as this fallback, plans 0.77 -> 0.96 and the perp key
                                                 # held 0.55 -> 0.92; real fits 20 -> 25 of 26 planned, 2026-12-22)
TIP_EFFORT = 500                                 # its squeeze: 5 N, as the bench ran it
TIP_LIFT = 0.06                                  # straight up after the squeeze (m; the bench lifts straight up)
CENTRE_UP = 60.0                                 # deg: a ring face less than this far up from the desk gets the centre grasp
                                                 # first, the across pinch after it; more: across first (centre_grasp_bench
                                                 # eval.json, 12-22: across leaves a 2 mm bigger hook hole on standing rings)
CENTRE_EFFORT = 1000                             # the centre grasp's squeeze: 10 N, as plan_centre ran it
CENTRE_LIFT = 0.06                               # straight up after the squeeze (m; the bench lifts straight up)
REAL_TIP = 0.135                                 # link6 z of the real finger ends: the model's finger boxes end there
                                                 # and project onto the real tips in the wrist photos (1222_1357
                                                 # 01_look, v 483 vs 482 px); the bench's 140 mm was the mesh's
TOUCH_TOP, TOUCH_MAX, TOUCH_STEP = 0.015, 0.014, 0.001   # --touch: from this far above a plan's bottom to this far
                                                 # below it, straight down in steps (m)
TOUCH_NM, TOUCH_DEG = 0.4, 0.25                  # contact: J2 or J3 torque this far (N m) toward 0 from the median
                                                 # of the last free steps (the desk takes load off; 1222_1416: free
                                                 # steps scatter +-0.15 and J3 jumped 0.35-0.44 AWAY from 0 in the
                                                 # air, stiction), or a joint's settled error changed by this (deg)
HOOK_LOOKS = ((0.08, 0), (0.08, -15), (0.08, 15), (0.11, 0))   # hook check: TCP this far from the tip (m), gripper axis
                                                 # deg down at it (look_poses; the camera sits ~9.5 cm behind the TCP)
HOOK_BASELINE = 0.06                             # the two views' TCPs apart across the line of sight (m)
GAP_MAX = 0.003                                  # the two clicked rays must pass this close to each other (m)
PRE_X = (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06)   # pre-thread check: view TCPs from the insertion start, the hand
PRE_Y = (0.0, 0.02, 0.03, 0.04, 0.05, 0.06)            # turned as it threads: along the image's x, its y (down: the tip rises in the
PRE_BACK = (0.0, 0.03)                           # image, off the fingers; 1221_1855 try 1: hidden there) and toward the
                                                 # robot (m); near the threading's joints (J5 is within 10 deg of -70)
PRE_BASELINE = 0.04                              # the two views at least this far apart (m)
FINGER_TOP = 480                                 # wrist images: the closed fingers' tips reach up to this row (px; the
                                                 # sim's finger boxes project much smaller than the stock fingers)
PRE_MARGIN = 60                                  # the mapped tip this far (px) above FINGER_TOP and from the ring and
                                                 # the hanging body (the map was ~35 px off at 18 cm), 60 px inside
                                                 # the image, in both views
PRE_SHIFT_MAX = 0.025                            # a measured tip farther than this from the map is taken as a bad click
AUTO_R = 70                                      # px: auto_hook snaps a tip within this of the map's (hooks 140 px apart)
AUTO_AGREE = 10                                  # px: the snapped tips must fit one rack shift this well (worst dropped)
AUTO_DARK = 60                                   # px darker than this are the black fingers; seeds and tips within
AUTO_DARK_PAD = 15                               # this many px of them are taken as hidden (1222_2209/26_hook: a highlight
                                                 # on the finger edge snapped as hook 5)
AUTO_ONE_MAX = 0.008                             # one tip alone moves the rack at most this far (a wrong blob is farther)
AUTO_KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
LIMITS = np.array([(-150, 150), (0, 180), (-170, 0), (-100, 100), (-70, 70), (-120, 120)], float)   # encoder, deg


class Obstacles:
    """Arm.occ without depth: the hook shelf (moved to the measured hook tips) and the right partition's face, as
    points (label: the hook's number for its own geoms, else 0); the desk is checked apart."""

    def __init__(self, m, d, step=0.004):
        P, L = [], []
        box, cyl = int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        for g in range(m.ngeom):
            root = m.body(m.body_rootid[m.geom_bodyid[g]]).name
            if root not in ("hook_shelf", "right_partition") or m.geom_type[g] not in (box, cyl):
                continue
            h = m.geom_size[g] if m.geom_type[g] == box else m.geom_size[g][[0, 0, 1]]   # the tip ends: cylinders
            ax = [np.arange(-a, a + 1e-9, min(step, a)) if a > 1e-4 else np.zeros(1) for a in h]
            if root == "right_partition":                       # its face toward the robot, near the shelf
                ax[0] = np.array([-h[0]])
            G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            if root == "right_partition":
                G = G[(G[:, 1] > -0.40) & (G[:, 1] < 0.15) & (G[:, 2] > 0.10) & (G[:, 2] < 0.60)]
            name = m.geom(g).name
            k = int(name.split("/hook")[1][0]) if "/hook" in name else 0
            P.append(G)
            L.append(np.full(len(G), k))
        self.P, self.label = np.vstack(P), np.concatenate(L)
        self.lo, self.hi = self.P.min(0), self.P.max(0)

    def near(self, boxes, clear, keep=None):
        """Indices of the points (those in the mask keep, if given) within clear of any of boxes."""
        boxes = [b for b in boxes if np.linalg.norm(np.maximum(np.maximum(self.lo - b[0], b[0] - self.hi), 0))
                 < np.linalg.norm(b[2]) + clear]                 # the arm is mostly far from the shelf: skip the points
        if not boxes:
            return np.zeros(0, int)
        idx = np.arange(len(self.P)) if keep is None else np.nonzero(keep)[0]
        return idx[pc.points_near(self.P[idx], boxes, clear)]

    def shift(self, v):
        self.P, self.lo, self.hi = self.P + v, self.lo + v, self.hi + v


def leg_secs(name, path):
    """How long a hang leg is streamed for: the threading, backing out and retreat at THREAD_S each, the rest at
    HANG_DEG_S for the joint that moves most (at least 2 s)."""
    if name.startswith(("thread", "back", "retreat")):
        return THREAD_S
    return max(2.0, np.degrees(np.abs(np.diff(path, axis=0)).sum(0)).max() / HANG_DEG_S)


def lerp(q0, q1, n=21):
    return np.array([(1 - s) * q0 + s * q1 for s in np.linspace(0, 1, n)])


def off_ring(key, F, eye, c0):
    """The overview's key points less the ring's own pixels: the "keychain" mask holds the ring too, and its pixels put
    at FOB_TOP and stood down to 3 mm fill a tilted ring's footprint with columns the fingers land in (1222_1940: every
    centre candidate on 38-39 deg rings). A column is the ring's when the overview ray through its top meets the ring's
    plane inside the ring or within WIRE_SKIP[0] past its wire, or WIRE_SKIP[1] past it more than 45 deg round from the
    key (c0): the fob's end at the ring stays."""
    if key is None or eye is None:
        return key
    c, n = np.asarray(F["c"]), np.asarray(F["n"])
    R = np.median(np.linalg.norm(np.asarray(F["P"]) - c, axis=1))
    h = np.asarray(c0, float) - c
    h -= (h @ n) * n
    h /= max(np.linalg.norm(h), 1e-9)
    top = np.c_[key[:, :2], np.full(len(key), FOB_TOP)]
    d = top - eye
    den = d @ n
    ok = np.abs(den) > 1e-6
    X = eye + (((c - eye) @ n) / np.where(ok, den, 1.0))[:, None] * d
    r = np.linalg.norm(X - c, axis=1)
    away = (X - c) @ h < np.cos(np.radians(45)) * r
    ring = ok & ((r < R + WIRE_SKIP[0]) | (away & (r < R + WIRE_SKIP[1])))
    return key[~ring]


def load_pick(run_dir):
    """A recorded pick's last fit and plan (fit_NN.json, plan_NN.json; "folder:NN" for that one): (F, g, NN). g keeps
    the plan's scalars (centre, aligned, depth, ring_r, c0) for held_ring."""
    run_dir, _, nn = str(run_dir).partition(":")
    run_dir = Path(run_dir)
    n = int(nn) if nn else max(int(f.stem[5:]) for f in run_dir.glob("plan_*.json"))
    F = {k: np.array(v) for k, v in json.load(open(run_dir / f"fit_{n:02d}.json")).items() if v is not None}
    g = {k: (np.array(v) if k in ("q_up", "down", "c0") else v) for k, v in json.load(open(run_dir / f"plan_{n:02d}.json")).items()
         if k in ("q_up", "down", "c0", "centre", "aligned", "depth", "ring_r", "rim_turn")}
    if g.get("centre") and "c0" not in g:
        g["c0"] = F["c0"]
    return F, g, n


def T(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


class Planner:
    """The sim's PiPER (piper_hang_demo spec) with its mount moved so base_link sits where the real base is."""

    def __init__(self):
        self.cal = json.load(open(CAL))
        self.Km, self.dist = np.array(self.cal["K"]), np.array(self.cal["dist"])
        self.K4 = np.array([self.Km[0, 0], self.Km[1, 1], self.Km[0, 2], self.Km[1, 2]])
        self.dq = np.array(self.cal["joint_offsets_deg"])
        self.l6_cam = np.array(self.cal["l6_cam"])
        reg = json.load(open(REG))
        m = hang.make_spec(ROOT / "sim/desk_v1.xml").compile()
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        mt, bb = m.body("piper_mount").id, m.body("piper/base_link").id
        T_wm = T(d.xmat[mt].reshape(3, 3), d.xpos[mt])
        T_wb = T(d.xmat[bb].reshape(3, 3), d.xpos[bb])
        T_new = T(np.array(reg["R_desk_base"]), reg["base_in_desk_m"]) @ np.linalg.inv(T_wb) @ T_wm
        m.body_pos[mt] = T_new[:3, 3]
        m.body_quat[mt] = Rot.from_matrix(T_new[:3, :3]).as_quat()[[3, 0, 1, 2]]
        d.qpos[:6] = 0
        d.qpos[6], d.qpos[7] = hang.OPEN, -hang.OPEN
        mujoco.mj_forward(m, d)
        self.base = d.xpos[bb].copy()
        self.Rb = d.xmat[bb].reshape(3, 3).copy()
        # the hooks: the measured tip ends, each with the sim's tip-to-bend vector; the shelf body (obstacles) moved by
        # the tips' mean offset from the sim's (2026-12-21: 14 mm up, the desk plane was extrapolated 0.7 m there)
        tips = np.array(json.load(open(HOOK_TIPS))["tips_base_m"])
        self.close = json.load(open(HOOK_CLOSE))["tips_base_m"] if HOOK_CLOSE.exists() else {}
        self.photo = json.load(open(HOOK_PHOTO))["tips_base_m"] if HOOK_PHOTO.exists() else {}
        self.auto = json.load(open(HOOK_AUTO))["tips_base_m"] if HOOK_AUTO.exists() else {}
        for meas in (self.close, self.photo, self.auto):         # --hook-check's measurements replace the far ones, the
            if not meas:                                         # hang photos' those, auto_hook's all; the rest move by their mean change
                continue                                         # (2026-12-21: hooks 3-6 all 12-18 mm nearer the robot,
            idx = [int(k) - 1 for k in meas]                     # 13-18 mm -y; 12-22 photos: 2-6 another 10-15 mm -y)
            moved = np.array([meas[str(i + 1)] for i in idx])
            tips[[i for i in range(6) if i not in idx]] += (moved - tips[idx]).mean(0)
            tips[idx] = moved
        E_real = tips @ self.Rb.T + self.base
        E_sim = np.array([d.geom_xpos[m.geom(f"hook_shelf/hook{k}_end").id] for k in range(1, 7)])
        self.hook_shift = (E_real - E_sim).mean(0)
        m.body_pos[m.body("hook_shelf").id] += self.hook_shift
        mujoco.mj_forward(m, d)
        self.hooks = {k: (E_real[k - 1], E_real[k - 1] + lh.hook_ends(m, d, k)[1] - lh.hook_ends(m, d, k)[0]) for k in range(1, 7)}
        self.m, self.d = m, d
        self.arm = kpe.Arm(m, d)
        # IK within the real encoder limits: the sim's joint 6 turns +-180 deg, the real one +-120 (2026-12-21: three
        # of five grasps were planned past it and refused)
        self.arm.lo = np.maximum(self.arm.lo, self.model_q(LIMITS[:, 0]))
        self.arm.hi = np.minimum(self.arm.hi, self.model_q(LIMITS[:, 1]))
        self.obst = Obstacles(m, d)
        for k in range(1, 7):                                    # each hook's own points onto its measured tip
            self.obst.P[self.obst.label == k] += E_real[k - 1] - E_sim[k - 1] - self.hook_shift
        self.arm.occ = self.obst
        boxes0 = self.arm.boxes
        self.arm.boxes = lambda q=None, geoms=None: boxes0(q, geoms) + ([self.d455_box(self.d.qpos[:6] if q is None else q)]
                                                                      if geoms is None else [])
        self.ins_scorer = pickle.load(open(INSERT_SCORER, "rb"))
        self.l6 = m.body("piper/link6").id
        self.fing = set(self.arm.finger_geoms)
        kpe.W = dict(aperture=hang.OPEN, scorer=pickle.load(open(SCORER, "rb")), key_pts=None, loop=True)
        kpe.FLOOR = FLOOR

    def model_q(self, enc_deg):
        return np.radians(np.asarray(enc_deg) + self.dq)

    def enc_deg(self, q):
        return np.degrees(q) - self.dq

    def set_q(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_forward(self.m, self.d)

    def fingers(self, travel):
        """Finger travel each side (m) for the boxes the checks use: hang.OPEN, or CLOSED on the key ring."""
        self.d.qpos[6], self.d.qpos[7] = travel, -travel
        mujoco.mj_forward(self.m, self.d)

    def camera(self, q):
        """key_skill.camera's (K, R, centre) of the real D455 at model joints q."""
        k = self.arm.k
        k.qpos[:6] = q
        mujoco.mj_kinematics(self.m, k)
        C = T(k.xmat[self.l6].reshape(3, 3), k.xpos[self.l6]) @ self.l6_cam
        return self.K4, C[:3, :3].copy(), C[:3, 3].copy()

    def undistort(self, uv):
        return cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), self.Km, self.dist, P=self.Km).reshape(-1, 2)

    def project(self, cam, P):
        """Distorted pixels of world points P (for overlays)."""
        _, R, t = cam
        return cv2.projectPoints(np.atleast_2d(P).astype(float), cv2.Rodrigues(R.T)[0], -R.T @ t, self.Km, self.dist)[0].reshape(-1, 2)

    def on_plane(self, cam, uv, z):
        """World points where the rays of distorted pixels uv meet the horizontal plane at height z."""
        _, R, t = cam
        n = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), self.Km, self.dist).reshape(-1, 2)
        v = np.c_[n, np.ones(len(n))] @ R.T
        return t + v * ((z - t[2]) / v[:, 2])[:, None]

    def zone(self):
        fwd = self.Rb[:, 0] * [1, 1, 0]
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, ks.Z)
        a = np.radians(ZONE[1])
        return np.r_[(self.base + ZONE[0] * (np.cos(a) * fwd + np.sin(a) * right))[:2], 0.0]

    def clearance(self, q, fingers=True):
        """Lowest point over the desk at model joints q (m): the moving links' boxes farther than NEAR_BASE from the base
        axis (fingers too unless fingers=False) and the D455 housing; and which."""
        low, what = np.inf, ""
        for g, (c, R, h) in zip(self.arm.links, self.arm.boxes(q)):
            if not fingers and g in self.fing:
                continue
            corners = c + (np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * h) @ R.T
            corners = corners[np.linalg.norm((corners - self.base)[:, :2], axis=1) > NEAR_BASE]
            if len(corners) and corners[:, 2].min() < low:
                low, what = corners[:, 2].min(), self.m.body(self.m.geom_bodyid[g]).name
        _, R, t = self.camera(q)
        box = np.array(np.meshgrid(*D455_BOX)).reshape(3, -1).T @ R.T + t
        if box[:, 2].min() < low:
            low, what = box[:, 2].min(), "D455"
        return low, what

    def d455_box(self, q):
        """The D455 housing as perception.geom_boxes' (centre, R, half sizes) at model joints q."""
        _, R, t = self.camera(q)
        lo, hi = np.array(D455_BOX).T
        return t + R @ ((lo + hi) / 2), R, (hi - lo) / 2

    def hits(self, path, clear, hook=None):
        """Obstacle points within clear of the robot (links, fingers, D455) along a joint path, as (count, nearest
        body); with hook=k the fingers may meet hook k's own points."""
        n, what = 0, ""
        for q in path:
            for g, b in zip(self.arm.links + [None], self.arm.boxes(q)):
                k = len(self.obst.near([b], clear, None if hook is None or g not in self.fing else self.obst.label != hook))
                if k:
                    n += k
                    what = what or ("D455" if g is None else self.m.body(self.m.geom_bodyid[g]).name)
        return n, what

    def triangulate(self, obs):
        """The point nearest the rays of the distorted pixels in obs [(camera, uv)], and each ray's distance from it."""
        A, b, rays = np.zeros((3, 3)), np.zeros(3), []
        for (_, R, t), uv in obs:
            n = cv2.undistortPoints(np.asarray(uv, float).reshape(1, 1, 2), self.Km, self.dist).ravel()
            v = R @ np.r_[n, 1.0]
            v /= np.linalg.norm(v)
            M = np.eye(3) - np.outer(v, v)
            A, b = A + M, b + M @ t
            rays.append((t, M))
        X = np.linalg.solve(A, b)
        return X, [float(np.linalg.norm(M @ (X - t))) for t, M in rays]

    def path_ok(self, path, need=LINK_CLEAR, fingers=True):
        worst = min((self.clearance(q, fingers) for q in path), key=lambda x: x[0])
        return worst[0] >= need, worst

    def joint_path(self, q0, q1, n=25):
        return [q0 + s * (q1 - q0) for s in np.linspace(0, 1, n)]

    def check_enc(self, q):
        e = self.enc_deg(q)
        bad = [i + 1 for i in range(6) if not LIMITS[i, 0] - 0.5 <= e[i] <= LIMITS[i, 1] + 0.5]
        return np.clip(e, LIMITS[:, 0], LIMITS[:, 1]), bad


class Robot:
    """piper_sdk V3 over CAN: joint moves (MOVE J, position-speed mode) and the gripper's width."""

    def __init__(self, can="can0"):
        sys.path.append(os.path.expanduser("~/.local/lib/python3.10/site-packages"))   # piper_sdk, python-can
        from piper_sdk import C_PiperInterface_V3
        self.p = C_PiperInterface_V3(can_name=can)
        self.p.ConnectPort()
        time.sleep(1.0)
        if self.p.GetCanFps() < 1:
            raise SystemExit("CAN 피드백이 없습니다: can0 이 켜져 있고 팔 전원이 들어와 있는지 확인하세요.")

    def q(self):
        j = self.p.GetArmJointMsgs().joint_state
        return np.array([getattr(j, f"joint_{i}") for i in range(1, 7)]) / 1000

    def status(self):
        return self.p.GetArmStatus().arm_status

    def width_um(self):
        return self.p.GetArmGripperMsgs().gripper_state.grippers_angle

    def enable(self):
        t0 = time.time()
        while not self.p.EnablePiper():
            if time.time() - t0 > 5:
                raise SystemExit("5초 안에 enable 되지 않았습니다 (티칭 모드, 비상정지, 오류 상태 확인).")
            time.sleep(0.01)
        self.p.GripperCtrl(0, 1000, 0x02, 0)
        self.p.GripperCtrl(0, 1000, 0x01, 0)

    def effort(self, secs=0.2):
        """Joint torques (N m) from the high-speed feedback (motor current times the SDK's fixed coefficient): mean
        and spread over secs, and that feedback's rate (Hz)."""
        t_end, s = time.time() + secs, []
        while time.time() < t_end:
            h = self.p.GetArmHighSpdInfoMsgs()
            s.append([getattr(h, f"motor_{i}").effort for i in range(1, 7)])
            time.sleep(0.005)
        s = np.array(s, float) / 1000
        return s.mean(0), s.std(0), h.Hz

    def grip(self, width_um, effort=EFFORT, secs=1.2):
        t_end = time.time() + secs
        while time.time() < t_end:
            self.p.GripperCtrl(int(width_um), int(effort), 0x01, 0)
            time.sleep(0.01)
        return self.width_um()

    def stream(self, path_deg, secs, rate=STREAM_HZ):
        """Follow the encoder joint path path_deg (N x 6, deg) in secs as one motion: the target slides along it on a
        min-jerk time profile and is sent at rate Hz, so the arm tracks a moving target (go() per waypoint stopped and
        restarted every 6 mm, 2026-12-21: jerky). Holds where it is if a joint falls LAG_DEG behind."""
        path = np.asarray(path_deg, float)
        n = max(2, int(secs * rate))
        t0, prev = time.time(), path[0]
        for i in range(1, n + 1):
            s = i / n
            s = s ** 3 * (10 - 15 * s + 6 * s * s)
            x = s * (len(path) - 1)
            j = min(int(x), len(path) - 2)
            tgt = path[j] + (x - j) * (path[j + 1] - path[j])
            self.p.MotionCtrl_2(0x01, 0x01, STREAM_SPEED, 0x00)
            self.p.JointCtrl(*[round(v * 1000) for v in tgt])
            q = self.q()
            lag = np.abs(q - tgt) - LAG_S * np.abs(tgt - prev) * rate
            prev = tgt
            if lag.max() > LAG_DEG:
                self.go(q, SLOW, tol=1.0)
                raise RuntimeError(f"스트림 중단: 관절이 목표보다 {np.abs(q - tgt).max():.1f}° 뒤처짐 (현재 {np.round(q, 2)})")
            time.sleep(max(0.0, t0 + i / rate - time.time()))
        return self.go(path[-1], SLOW, tol=0.3)

    def go(self, enc_deg, speed, tol=0.4, timeout=25.0):
        """Command encoder joints (deg) until all are within tol and still for 0.3 s; the reached joints."""
        tgt = [round(v * 1000) for v in enc_deg]
        t0, hist = time.time(), deque()
        while True:
            self.p.MotionCtrl_2(0x01, 0x01, int(speed), 0x00)
            self.p.JointCtrl(*tgt)
            time.sleep(0.01)
            q, now = self.q(), time.time()
            hist.append((now, q))
            while now - hist[0][0] > 0.3:
                hist.popleft()
            if (np.abs(q - enc_deg).max() < tol and now - hist[0][0] > 0.25
                    and np.ptp(np.array([h[1] for h in hist]), axis=0).max() < 0.05):
                return q
            if now - t0 > timeout:
                raise RuntimeError(f"{timeout:.0f}초 안에 도달하지 못했습니다: 목표 {np.round(enc_deg, 2)}, 현재 {np.round(q, 2)}, "
                                   f"상태 {self.status()}")


class Camera:
    def __init__(self):
        from wrist_preview import colour_device
        self.cap = colour_device()
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(10):
            self.cap.read()

    def grab(self, flush=6):
        for _ in range(flush):
            self.cap.grab()
        ok, im = self.cap.retrieve()
        assert ok, "no colour frame"
        return cv2.rotate(im, cv2.ROTATE_180)


def tint(img, mask, col):
    out = img.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array(col)).astype(np.uint8)
    return out


def show(img, title="real pick"):
    cv2.imshow(title, cv2.resize(img, (960, 540)))
    cv2.waitKey(1)


def ask(prompt):
    """y + Enter in the terminal (ㅛ, the same key with the Korean layout on, counts as y); the image window stays
    live meanwhile."""
    print(f"\n>>> {prompt} [y/N] ", end="", flush=True)
    while True:
        cv2.waitKey(50)
        if select.select([sys.stdin], [], [], 0)[0]:
            a = sys.stdin.readline().strip().lower()
            return "y" if a == "ㅛ" else a


def snap_tip(gray, uv, r):
    """A hook's rounded tip cap near uv: the brightest small blob (white top-hat, as hook_locate.snap) within r px,
    its centroid; None when nothing stands out."""
    h, w = gray.shape
    x, y = int(round(uv[0])), int(round(uv[1]))
    x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(w, x + r), min(h, y + r)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    th = cv2.morphologyEx(gray[y0:y1, x0:x1], cv2.MORPH_TOPHAT, AUTO_KER).astype(float)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    th[(xx - uv[0]) ** 2 + (yy - uv[1]) ** 2 > r ** 2] = 0
    if th.max() < 15:
        return None
    _, lab, _, cen = cv2.connectedComponentsWithStats((th > 0.6 * th.max()).astype(np.uint8))
    return cen[lab[np.unravel_index(np.argmax(th), th.shape)]] + [x0, y0]


def click(img, guess, prompt, title="real pick"):
    """A point clicked in the image window: a 960 x 540 window of img at full scale around guess (red cross), a left
    click marks the point (green), Enter in the terminal returns it in image pixels; n + Enter returns None."""
    h, w = img.shape[:2]
    g = np.asarray(guess, float) if np.all(np.isfinite(guess)) else np.array([w / 2, h / 2])
    x0, y0 = int(np.clip(g[0] - 480, 0, w - 960)), int(np.clip(g[1] - 270, 0, h - 540))
    pt = []

    def draw():
        v = img[y0:y0 + 540, x0:x0 + 960].copy()
        cv2.drawMarker(v, tuple(np.round(g - [x0, y0]).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 30, 1)
        if pt:
            cv2.drawMarker(v, pt[0], (0, 255, 0), cv2.MARKER_TILTED_CROSS, 22, 2)
        cv2.imshow(title, v)

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pt[:] = [(x, y)]
            draw()
    draw()
    cv2.setMouseCallback(title, on_mouse)
    print(f"\n>>> {prompt} (창에서 클릭한 뒤 Enter, 건너뛰려면 n) ", end="", flush=True)
    while True:
        cv2.waitKey(30)
        if select.select([sys.stdin], [], [], 0)[0]:
            if sys.stdin.readline().strip().lower() == "n":
                return None
            if pt:
                return np.array(pt[0], float) + [x0, y0]
            print("창에서 먼저 클릭하세요. ", end="", flush=True)


class Pick:
    def __init__(self, a):
        self.P, self.out = Planner(), Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.dry, self.air = a.dry or bool(a.dry_hang), a.air_test
        self.hooks = [int(k) for k in a.hook.split(",")] if a.hook else []
        self.dry_dir = a.dry_hang
        self.prethread_on = not getattr(a, "no_prethread", False)
        self.autohook = not getattr(a, "no_autohook", False)
        self.rack_shift = np.zeros(3)                            # auto_hook's last, the next seeds start there
        self.finish_of = getattr(a, "finish_hang", "")
        self.check = [int(k) for k in a.hook_check.split(",")] if a.hook_check else []
        self.obj = a.obj
        self.flat_clf = pickle.load(open(FLAT_SCORER, "rb"))
        self.tip_clf = pickle.load(open(TIP_SCORER, "rb"))
        self.grasp_mode = a.grasp
        self.key_eye = None
        self.touch_dir = a.touch
        self.dz = (a.dz / 1000 if a.dz is not None
                   else json.load(open(DESK_TOUCH))["dz_m"] if DESK_TOUCH.exists() and not a.touch else 0.0)
        if not self.dry:                                         # --dry-hang too: no arm, camera or SAM3
            self.sam = pc.Sam3Client(*SAM)
            self.robot, self.cam = Robot(a.can), Camera()
        self.n = 0

    # --- arm moves (model joints), each path checked against the desk first --------------------------------------
    def now(self):
        return self.P.model_q(self.robot.q()) if not self.dry else self.q_dry

    def move(self, q, speed=SPEED, tol=0.4, need=LINK_CLEAR, fingers=True):
        q0 = self.now()
        path = self.P.joint_path(q0, q)
        ok, (low, what) = self.P.path_ok(path, need, fingers)
        enc, bad = self.P.check_enc(q)
        if not ok or bad:
            raise RuntimeError(f"이동 거부: 책상 위 최저점 {low * 1e3:.0f} mm ({what}), 한계 밖 관절 {bad}")
        n, near = self.P.hits(path, OBST_CLEAR)
        if n:                                                     # near the shelf (a stopped hang or hook check)
            path = self.route(q0, q)
            if path is None:
                raise RuntimeError(f"이동 거부: {near} 가 선반/훅/벽 {OBST_CLEAR * 1e3:.0f} mm 안을 지나고 돌아가는 길도 없습니다")
            print(f"  {near} 가 선반 근처를 지나서 검사된 경로로 갑니다")
            return self.follow(path, leg_secs("move", path))
        if self.dry:
            self.q_dry = q
            return q
        return self.P.model_q(self.robot.go(enc, speed, tol))

    def follow(self, path, secs):
        """Stream a model joint path (the descent or the lift) after checking every point: links and the D455 above the
        desk (fingers apart), encoder limits, and that the arm is at its start."""
        path = [np.asarray(q) for q in path]
        ok, (low, what) = self.P.path_ok(path, need=0.004, fingers=False)
        encs = [self.P.check_enc(q) for q in path]
        bad = sorted({j for _, b in encs for j in b})
        off = np.degrees(np.abs(self.now() - path[0]).max())
        if not ok or bad or off > 1.0:
            raise RuntimeError(f"이동 거부: 책상 위 최저점 {low * 1e3:.0f} mm ({what}), 한계 밖 관절 {bad}, 시작점과 {off:.1f}° 차이")
        if self.dry:
            self.q_dry = path[-1]
            return path[-1]
        return self.P.model_q(self.robot.stream([e for e, _ in encs], secs))

    def air_test(self, q_ov):
        """The streamed descent and lift on a straight 6 cm vertical line in the air at the overview pose."""
        if ask(f"공중 테스트: overview 자세에서 6 cm 를 {DESCEND_S:.0f}초에 내려갔다가 {LIFT_S:.0f}초에 올라옵니다.") != "y":
            return
        self.move(q_ov)
        p, R = self.P.arm.pose(q_ov)
        line = self.P.arm.line(p, R, p - [0, 0, 0.06], R, q_ov)
        t = time.time()
        self.follow(line, DESCEND_S)
        print(f"  내려감 {time.time() - t:.1f} s")
        time.sleep(1.0)
        t = time.time()
        self.follow(line[::-1], LIFT_S)
        print(f"  올라옴 {time.time() - t:.1f} s")

    def capture(self, tag):
        for attempt in range(5):                                  # 1221_1514: a frame right after go() saw the arm settle
            hist, t0 = deque(), time.time()
            while time.time() - t0 < 3.0:                         # still for 0.5 s (joints within 0.03 deg)
                hist.append((time.time(), self.robot.q()))
                while hist[-1][0] - hist[0][0] > 0.5:
                    hist.popleft()
                if hist[-1][0] - hist[0][0] > 0.45 and np.ptp(np.array([h[1] for h in hist]), axis=0).max() < 0.03:
                    break
                time.sleep(0.02)
            q_enc = self.robot.q()
            img = self.cam.grab()
            q2 = self.robot.q()
            if np.abs(q2 - q_enc).max() < 0.1:
                break
            print(f"  사진 중 팔이 {np.abs(q2 - q_enc).max():.2f}° 움직여서 다시 찍습니다", flush=True)
        else:
            raise RuntimeError("팔이 멈추지 않아 사진을 못 찍었습니다")
        name = f"{self.n:02d}_{tag}"
        self.n += 1
        cv2.imwrite(str(self.out / f"{name}.png"), img)
        json.dump({"q_deg": q2.round(3).tolist(), "time": time.time()}, open(self.out / f"{name}.json", "w"))
        return img, self.P.model_q(q2), name

    # --- step 1: overview -> coarse key, key points ---------------------------------------------------------------
    def overview_q(self):
        Z0 = self.P.zone()
        for dist, elev in OVERVIEWS:
            pose = ks.look_poses(Z0, self.P.base, 0.0, dist=dist, elev=np.radians(elev))[0]
            sol = ks.solve_look(self.P.arm, [pose], [np.zeros(6), self.P.arm.home], restarts=16)
            if sol is not None and not self.P.check_enc(sol[0])[1] and self.P.path_ok(self.P.joint_path(np.zeros(6), sol[0]))[0]:
                return sol[0], Z0
        raise SystemExit("overview pose out of reach")

    def reach_view(self, img, cam):
        """img with the desk band the looks reach (REACH from the base) drawn as two green arcs."""
        view = img.copy()
        fwd = self.P.Rb[:, 0] * [1, 1, 0]
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, ks.Z)
        a = np.radians(np.arange(-90, 91, 2))[:, None]
        _, R, t = cam
        for r in REACH:
            pts = np.c_[(self.P.base[:2] + r * (np.cos(a) * fwd[:2] + np.sin(a) * right[:2])), np.full(len(a), KEY_H)]
            v = (pts - t) @ R                                    # camera frame: only what lies in view (no wrap-around)
            u = v[:, :2] / v[:, 2:] @ np.diag(self.P.Km[[0, 1], [0, 1]]) + self.P.Km[:2, 2]
            ok = (v[:, 2] > 0) & (u[:, 0] > -100) & (u[:, 0] < img.shape[1] + 100) & (u[:, 1] > -100) & (u[:, 1] < img.shape[0] + 100)
            if ok.sum() > 1:
                cv2.polylines(view, [np.round(self.P.project(cam, pts[ok])).astype(np.int32)], False, (0, 200, 0), 3)
        return view

    def coarse(self, img, q, name):
        cam = self.P.camera(q)
        res = [r for r in self.sam(img[:, :, ::-1].copy(), self.obj, kpe.KEY_TH)
               if REGION[0] < np.linalg.norm(self.P.on_plane(cam, [[(r[2][0] + r[2][2]) / 2, (r[2][1] + r[2][3]) / 2]], KEY_H)[0, :2]
                                             - self.P.base[:2]) < REGION[1]]
        if not res:
            show(self.reach_view(img, cam))
            return None
        mask, score, _ = res[0]
        self.key_eye = np.asarray(cam[2], float)                 # off_ring: the key points' rays start here
        v, u = np.nonzero(mask)
        c0 = self.P.on_plane(cam, np.c_[u, v], KEY_H).mean(0)
        sub = np.c_[u, v][::3]
        top = self.P.on_plane(cam, sub, FOB_TOP)
        pts = np.vstack([top] + [np.c_[top[:, :2], np.full(len(top), z)] for z in np.arange(0.003, FOB_TOP, 0.003)])
        pts = (np.unique(np.floor(pts / 0.002).astype(np.int64), axis=0) + 0.5) * 0.002
        view = tint(self.reach_view(img, cam), mask, (60, 200, 255))
        uv = self.P.project(cam, c0)[0]
        cv2.drawMarker(view, tuple(np.round(uv).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
        cv2.putText(view, f'"{self.obj}" {score:.2f}  c0 {np.round(c0 * 1e3).astype(int)} mm', (20, 40), 0, 1.0, (255, 255, 255), 2)
        cv2.imwrite(str(self.out / f"{name}_key.jpg"), view)
        show(view)
        return c0, pts, float(score)

    # --- step 2: wrist looks -> loop curve --------------------------------------------------------------------------
    def plan_looks(self, c0, options, q):
        for dist, elev in options:
            poses = ks.look_poses(c0, self.P.base, kpe.BASELINE, dist=dist, elev=np.radians(elev))
            looks = ks.solve_look(self.P.arm, poses, [q, self.P.arm.home])
            if looks is None:
                continue
            path = sum([self.P.joint_path(a, b) for a, b in zip([q] + looks[:-1], looks)], [])
            if self.P.path_ok(path)[0] and not self.P.check_enc(looks[0])[1] and not self.P.check_enc(looks[1])[1]:
                return (dist, elev), looks
        return None, None

    def look(self, looks, c0, obs, views):
        for q_look in looks:
            self.move(q_look)
            if self.dry:
                continue
            img, q, name = self.capture("look")
            cam = self.P.camera(q)
            inst = self.sam(img[:, :, ::-1].copy(), kpe.LOOP_TEXT, kpe.LOOP_TH)
            uv = np.zeros((0, 2))
            if inst:
                v, u = np.nonzero(inst[0][0])
                uv = np.c_[u, v][np.random.default_rng(0).permutation(len(u))[:400]].astype(float)
            obs.append((cam, self.P.undistort(uv) if len(uv) else uv))
            views.append((img, cam, inst[0][0] if inst else None, name, inst[0][1] if inst else 0.0))
            print(f"  {name}: SAM3 \"loop\" {len(inst)}개, 최고 {views[-1][4]:.2f}, 픽셀 {len(uv)}", flush=True)

    def fit(self, obs, c0):
        seen = [o for o in obs if len(o[1]) >= 5]
        if len(seen) < 2:
            return None
        return lf.fit_loop(seen, c0)

    def draw_fit(self, views, F, c0):
        tiles = []
        for img, cam, mask, name, score in views:
            view = tint(img, mask, (255, 80, 80)) if mask is not None else img.copy()
            if F is not None:
                uv = self.P.project(cam, F["P"]).round().astype(np.int32)
                cv2.polylines(view, [uv.reshape(-1, 1, 2)], True, (80, 255, 80), 2)
            cv2.drawMarker(view, tuple(np.round(self.P.project(cam, c0)[0]).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
            cv2.putText(view, f"{name}  SAM {score:.2f}", (20, 40), 0, 1.0, (255, 255, 255), 2)
            tiles.append(cv2.resize(view, (640, 360)))
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(str(self.out / f"fit_{self.n:02d}.jpg"), grid)
        show(grid)

    # --- step 3: grasp ------------------------------------------------------------------------------------------------
    def grasp(self, F, desk_z=0.0):
        """kpe.choose with the ring, the key's points and the desk self.dz higher (desk_touch.json: at grasp poses the
        real arm goes that much lower than the model), so IK, the floor and the scorer all see the raised hand;
        floor: the fingers' lowest point above the real desk."""
        q = self.now()
        self.P.set_q(q)
        up, key = self.dz * ks.Z, kpe.W["key_pts"]
        kpe.W["key_pts"] = None if key is None else key + up
        try:
            plan = kpe.choose(self.P.arm, F["c"] + up, F["n"], q, desk_z + self.dz, fob="seen", curve=np.asarray(F["P"]) + up)
        finally:
            kpe.W["key_pts"] = key
        if plan is None:
            return None
        q_up, down = plan
        ok, (low, what) = self.P.path_ok(down, need=0.004, fingers=False)
        return dict(q_up=q_up, down=down, score=self.P.arm.score, rim_turn=self.P.arm.rim_turn, cand=self.P.arm.candidate,
                    ok=ok, low=low, what=what, floor=self.P.arm.finger_floor(down[-1]) - self.dz, dz=self.dz)

    def flat_grasp(self, F, c0):
        """A ring within 30 deg of flat: key_pinch_bench's corner-first pinch at FLAT_F, its candidates in the bench
        scorer's order, the first that IK reaches 6 cm back along its approach and straight down, whose true finger
        ends (REAL_TIP, put where the bench's 140 mm ends were) stay FLAT_FLOOR above the desk, whose open finger boxes miss the key's points
        off the ring, and whose straight lift is reachable; None otherwise (why: self.flat_why)."""
        P, arm = self.P, self.P.arm
        c, n = np.asarray(F["c"], float), np.asarray(F["n"], float)
        n = n if n[2] >= 0 else -n
        dv = np.asarray(F["P"]) - c
        dv -= np.outer(dv @ n, n)
        R = float(np.median(np.linalg.norm(dv, axis=1)))
        h = np.asarray(c0, float) - c
        h -= (h @ n) * n
        att = c + R * h / max(np.linalg.norm(h), 1e-9)          # the wire's point toward the key's body
        ring = (c, n, R, FLAT_WIRE, FLAT_COILS, att)
        kpb.FLOOR_Z, kpb.fp.TIP = FLAT_FLOOR, REAL_TIP
        cands = [(g, p) for g in kpb.grid(FLAT_F, ("level", "ring")) for p in [kpb.pose(ring, g)] if p is not None]
        self.flat_why = collections.Counter(planned=len(cands))
        if not cands:
            return None
        sc = self.flat_clf.predict_proba(kpb.X([dict(p[4], body_hz=FLAT_BODY_HZ) for _, p in cands], kpb.FEATURES_V1))[:, 1]
        key = kpe.W.get("key_pts")
        if key is not None and len(key):                         # the body's points, not the ring's own pixels
            kv = key - c
            off = np.linalg.norm(kv - np.outer(kv @ n, n), axis=1)
            key = key[off > R + 0.004]
        q = self.now()
        P.set_q(q)
        seeds = [q, arm.home]
        for k in np.argsort(-sc)[:FLAT_TRIES]:
            g, (org, Rh, _, o, f) = cands[k]
            tcp = org + Rh @ [0, 0, hang.TCP] + self.dz * ks.Z     # commanded dz higher (desk_touch.json)
            above = tcp - 0.06 * Rh[:, 2]
            for s_ in seeds:
                q_up, ok = arm.ik(above, Rh, s_, 1000, check=False)
                if ok:
                    break
            else:
                self.flat_why["ik"] += 1
                continue
            try:
                down = arm.line(above, Rh, tcp, Rh, q_up)
                lift = arm.line(tcp, Rh, tcp + [0, 0, FLAT_LIFT], Rh, down[-1])
            except AssertionError:
                self.flat_why["line"] += 1
                continue
            P.fingers(o)
            boxes = arm.boxes(down[-1], arm.finger_geoms)
            P.fingers(hang.OPEN)
            if key is not None and len(key) and any(np.all(np.abs((key + self.dz * ks.Z - bc) @ Rb) < hb + 0.001, axis=1).any()
                                                    for bc, Rb, hb in boxes):
                self.flat_why["key"] += 1
                continue
            if any(self.P.check_enc(x)[1] for x in (*down, *lift)):
                self.flat_why["limits"] += 1
                continue
            ok, (low, what) = P.path_ok(list(down) + list(lift), need=0.004, fingers=False)
            if not ok:
                self.flat_why["desk"] += 1
                continue
            return dict(flat=True, q_up=q_up, down=down, lift=lift, open_um=int(round(2 * o * 1e6)), score=float(sc[k]),
                        rim_turn=f"theta {g['theta']} {g['mode']} alpha {g['alpha']} s_c {g['s_c'] * 1e3:.0f} dr {g['dr'] * 1e3:.1f} "
                                 f"depth {g['depth'] * 1e3:.1f}",
                        cand=int(k), ok=ok, low=low, what=what, floor=float(f["low_z"]), ring_r=R, g=g, dz=self.dz)
        return None

    def tip_grasp(self, F, c0):
        """No standing-ring plan: tip_pinch_bench.plan_real on this planner (dz, encoder limits, the key's points),
        the scorer's order, the first the arm reaches; then TIP_LIFT straight up (else back along the approach).
        None otherwise (why: self.tip_why)."""
        q = self.now()
        tpb._W.update(pk=self, rp=sys.modules[__name__], q_ov=q)
        g = tpb.plan_real(F, c0, kpe.W.get("key_pts"), self.tip_clf)
        self.tip_why = tpb._W["why"]
        return None if g is None else self.straight_lift(g, TIP_LIFT)

    def centre_grasp(self, F, c0):
        """centre_grasp_bench.plan_real on this planner: a wire point near the ring's top (theta 0, +-20, +-40, +-60 deg)
        between the pads' middles, the finger ends' edges along the wire there (1222_2011: edges 22 deg off the wire
        put a corner on the ring first and pushed the key away), the approach the steepest down square to the wire,
        rolled 0-45 deg about it; 20 mm open, the wire 5 mm (else 3 mm) inside the finger ends; the closing fingers
        stand a tilted ring up. The key's overview points less the ring's own (off_ring) as obstacles, and the open
        fingers clear of the rest of the fitted ring. Then CENTRE_LIFT straight up (else back along the approach). None
        otherwise (why: self.centre_why)."""
        q = self.now()
        tpb._W.update(pk=self, rp=sys.modules[__name__], q_ov=q)
        key = kpe.W.get("key_pts")
        free = off_ring(key, F, self.key_eye, c0)                    # the ring's own pixels are no obstacle here
        g = cgb.plan_real(F, c0, free)
        self.centre_why = tpb._W["why"]
        if key is not None and self.key_eye is not None:
            self.centre_why["ring px off"] = len(key) - len(free)
        return None if g is None else self.straight_lift(dict(g, c0=np.asarray(c0)), CENTRE_LIFT)

    def straight_lift(self, g, h):
        """g's lift: h straight up from where it closes (else back along its descent), and its descent's checks."""
        P, arm = self.P, self.P.arm
        p, R = arm.pose(g["down"][-1])
        try:
            lift = arm.line(p, R, p + [0, 0, h], R, g["down"][-1])
            if any(P.check_enc(x)[1] for x in lift) or not P.path_ok(list(lift), need=0.004, fingers=False)[0]:
                raise AssertionError("lift")
        except AssertionError:
            lift = g["down"][::-1]
        ok, (low, what) = P.path_ok(list(g["down"]), need=0.004, fingers=False)
        g.update(lift=lift, ok=ok, low=low, what=what)
        return g

    def held_ring(self, g, F, c0, centre):
        """hang's (F, g, c0) for the held key: a centre grasp's ring stood up between the pads (stood), else the ring
        where the raised hand took it (the fit shifted by dz)."""
        if centre:
            Fh, body = self.stood(g, F)
            return Fh, g, body
        return dict(F, c=F["c"] + self.dz * ks.Z, P=np.asarray(F["P"]) + self.dz * ks.Z), g, c0

    def stood(self, g, F):
        """A centre grasp's ring after the lift for the hang (centre_grasp_bench.stood_ring at the grasp pose as
        commanded, where hang_plan takes the hand): standing between the pads, not where it was fitted on the desk; the
        key's body below it, as far from the ring's centre as the fit had it."""
        p, Rt = self.P.arm.pose(g["down"][-1])
        tip = REAL_TIP - hang.TCP
        grav, stood_in = (cgb.GRAV_A, cgb.STOOD_IN_A) if g.get("aligned") else (cgb.GRAV, cgb.STOOD_IN)
        curve, c, nrm = cgb.stood_ring(p, Rt, g["depth"], g["ring_r"], tip, grav=grav, stood_in=stood_in)
        u = (c - (p + (tip - g["depth"] - stood_in) * Rt[:, 2])) / g["ring_r"]
        return dict(F, c=c, n=nrm, P=curve), c + max(g["ring_r"] + 0.01, np.linalg.norm(g["c0"] - F["c"])) * u

    def draw_plan(self, views, g):
        img, cam = views[-1][0].copy(), views[-1][1]
        tcp = np.array([self.P.arm.pose(q)[0] for q in g["down"]])
        uv = self.P.project(cam, tcp).round().astype(np.int32)
        cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, (0, 255, 255), 2)
        self.P.fingers(g.get("open_um", OPEN_UM) / 2e6)          # the fingers as open as they will come down
        for c, R, h in self.P.arm.boxes(g["down"][-1], self.P.arm.finger_geoms):
            corners = c + (np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * h) @ R.T
            hull = cv2.convexHull(self.P.project(cam, corners).astype(np.float32)).round().astype(np.int32)
            cv2.polylines(img, [hull], True, (255, 0, 255), 2)
        self.P.fingers(hang.OPEN)
        cv2.putText(img, f"score {g['score']:.2f}  rim/turn/tilt {g['rim_turn']}", (20, 40), 0, 1.0, (255, 255, 255), 2)
        cv2.imwrite(str(self.out / f"plan_{self.n:02d}.jpg"), img)
        show(img)

    # --- step 4: hang (loop_hang_eval branch K) -------------------------------------------------------------------
    def hang_plan(self, hook, F, g, body_w, q, q_ov):
        """Branch K's insertion onto hook from model joints q (the pick lifted back to q_up): the fitted curve and the
        body in the TCP frame where the fingers closed (as commanded), the scorer's candidates in its order until one
        passes check_hang. Returns (plan with its legs, choice info, why each earlier candidate failed)."""
        P = self.P
        p_c, R_c = P.arm.pose(g["down"][-1])
        P_hand, body_hand = lh.loop_in_hand(F["P"], p_c, R_c), R_c.T @ (body_w - p_c)
        P.fingers(CLOSED)
        P.set_q(q)
        lifts = lh.lift_paths(P.arm, q, 0.0)
        tried, plan_hang = [], lh.plan_hang

        def checked(*args, **kw):                                 # choose_insertion's planner, the hard checks after it
            try:
                plan = plan_hang(*args, **kw)
            except AssertionError:
                tried.append("IK")
                raise
            why = self.check_hang(plan, hook, q_ov)
            tried.append(why or "ok")
            assert not why, why
            return plan
        lh.plan_hang = checked                                    # choose_insertion looks plan_hang up in its module
        try:
            plan, info = lh.choose_insertion(P.m, P.d, P.arm, hook, P_hand, body_hand, lifts, P.ins_scorer,
                                             max_plans=HANG_TRIES, hooks=P.hooks[hook])
        finally:
            lh.plan_hang = plan_hang
            P.fingers(hang.OPEN)
        return plan, info, tried

    def check_hang(self, plan, hook, q_ov):
        """The hard checks on one plan_hang plan; its streamed legs into plan["legs"] (model joint paths): rise, slide
        aside, carry (to the midpoint, on to the insertion's start), the three threading lines, the way back out of the
        loop, straight back toward the robot, to the overview. "" if all pass, else why not."""
        Rh, o = plan["Rh"], plan["o"]
        legs = [("rise", plan["rise"]), ("aside", plan["slide"]), ("to mid", lerp(plan["slide"][-1], plan["q_m"])),
                ("to hook", lerp(plan["q_m"], plan["q_h"]))]
        try:
            legs += self.thread_legs([w - Rh @ o for w in plan["way"]], Rh, plan["back"], plan["q_h"])
        except AssertionError:
            return "threading or retreat: IK"
        legs.append(("to overview", lerp(legs[-1][1][-1], q_ov)))
        plan["legs"] = legs = [(name, path) for name, path in legs if len(path) > 1]
        return self.check_legs(legs, hook)

    def thread_legs(self, tcp, Rh, back, q):
        """From model joints q at tcp[0]: the threading lines through the TCP way points, straight back out of the loop
        (lh.BACK along back) and straight back toward the robot (RETREAT). An IK failure raises AssertionError."""
        arm, legs = self.P.arm, []
        for i, (a, b) in enumerate(zip(tcp, tcp[1:])):
            legs.append((f"thread {i + 1}", arm.line(a, Rh, b, Rh, q)))
            q = legs[-1][1][-1]
        out = tcp[-1] - lh.BACK * back
        legs.append(("back out", arm.line(tcp[-1], Rh, out, Rh, q)))
        legs.append(("retreat", arm.line(out, Rh, out - [RETREAT, 0, 0], Rh, legs[-1][1][-1])))
        return legs

    def check_legs(self, legs, hook):
        """The hard checks on hang legs: encoder limits; the shelf, hooks and partition (threading and backing out
        THREAD_CLEAR, the fingers free to meet hook's own points; else OBST_CLEAR); the desk. "" or why not."""
        P = self.P
        try:
            for name, path in legs:
                P.fingers(hang.OPEN if name in ("back out", "retreat", "to overview") else CLOSED)
                bad = sorted({j for q in path for j in P.check_enc(q)[1]})
                if bad:
                    return f"{name}: 한계 밖 관절 {bad}"
                near = name.startswith(("thread", "back"))
                clear = THREAD_CLEAR if near else OBST_CLEAR
                n, what = P.hits(path, clear, hook if near else None)
                if n:
                    return f"{name}: {what} 가 선반/훅/벽 {clear * 1e3:.0f} mm 안"
                ok, (low, what) = P.path_ok(path, need=0.004, fingers=False)
                if not ok:
                    return f"{name}: 책상 위 최저 {low * 1e3:.0f} mm ({what})"
        finally:
            P.fingers(CLOSED)
        return ""

    def draw_hang(self, img, cam, plan, F, g, hook, title, shift=np.zeros(3)):
        """The measured hook tips (the target's tip-bend line in yellow), the planned way points and the loop as fitted,
        carried rigidly in the hand to where the arm is now (green): the hook should go through it. shift: the
        pre-thread check's, onto the hooks and the way points."""
        P = self.P
        img = img.copy()
        try:
            p_c, R_c = P.arm.pose(g["down"][-1])
            p, R = P.arm.pose(self.now())
            loop = p + (F["P"] - p_c) @ R_c @ R.T
            px = lambda X: self.pixels(cam, X)
            uv = px(loop)
            if uv is not None:
                cv2.polylines(img, [uv.reshape(-1, 1, 2)], True, (80, 255, 80), 2)
            for k, (E, B) in P.hooks.items():
                uv = px(np.array([E, B]) + shift)
                if uv is not None:
                    cv2.line(img, uv[0].tolist(), uv[1].tolist(), (0, 255, 255) if k == hook else (160, 160, 160), 3 if k == hook else 1)
            for w in np.array(plan["way"]) + shift:
                uv = px(w)
                if uv is not None:
                    cv2.drawMarker(img, uv[0].tolist(), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        except Exception as e:                                  # an overlay must never stop the arm sequence
            print(f"  (그림 겹치기 실패, 사진은 그대로 저장: {e})")
        cv2.putText(img, title, (20, 40), 0, 1.0, (255, 255, 255), 2)
        return img

    def pixels(self, cam, X, near=0.02, lim=20000):
        """int32 pixels of world points X for cv2 drawing, or None when any is under near in front of the camera (at
        the threaded pose hook 1 is behind the wrist camera: 1222_2209) or far off the image."""
        _, R, t = cam
        X = np.atleast_2d(X)
        if ((X - t) @ R[:, 2]).min() < near:
            return None
        uv = self.P.project(cam, X)
        if not np.isfinite(uv).all() or np.abs(uv).max() > lim:
            return None
        return uv.round().astype(np.int32)

    def prethread_views(self, plan, hook, F, g, body_w):
        """Two views of hook's mapped tip with the hand turned as it threads (plan's Rh), near the insertion start (the
        arm's model errors there are the threading's, unlike the front views of --hook-check: 1221_1855 hang photos
        saw hooks 3-5 7-10 mm off that map). TCPs on the PRE_X x PRE_Y x PRE_BACK grid with IK and the tip in view
        (tip_clear); of the pairs at least PRE_BASELINE apart, the least travel whose lines there pass the free-move
        checks. [(q_view, path), (q_view, path)] or None."""
        P, arm = self.P, self.P.arm
        Rh, q_h = plan["Rh"], plan["q_h"]
        start = arm.pose(q_h)[0]
        Rc = P.camera(q_h)[1]                                    # stays: the camera turns with the hand, Rh is kept
        E = P.hooks[hook][0]
        p_c, R_c = arm.pose(g["down"][-1])
        held = (lh.loop_in_hand(F["P"], p_c, R_c), np.clip(2 * np.linalg.norm(body_w - F["c"]), 0.03, 0.08))
        P.fingers(CLOSED)
        pts = []
        for x in PRE_X:
            for y in PRE_Y:
                for back in PRE_BACK:
                    o = x * Rc[:, 0] + y * Rc[:, 1] - [back, 0, 0]
                    q, ok = arm.ik(start + o, Rh, q_h, check=False)
                    if ok and not P.check_enc(q)[1] and self.tip_clear(q, E, held):
                        pts.append(o)
        pairs = sorted(((np.linalg.norm(a) + np.linalg.norm(b - a), i, j) for i, a in enumerate(pts) for j, b in enumerate(pts)
                        if np.linalg.norm(b - a) >= PRE_BASELINE), key=lambda t: t[0])
        for _, i, j in pairs[:12]:
            try:
                a = arm.line(start, Rh, start + pts[i], Rh, q_h)
                b = arm.line(start + pts[i], Rh, start + pts[j], Rh, a[-1])
            except AssertionError:
                continue
            if self.tip_clear(a[-1], E, held) and self.tip_clear(b[-1], E, held) and \
                    not self.check_legs([("view 1", a), ("view 2", b)], hook):
                return [(a[-1], a), (b[-1], b)]
        return None

    def tip_clear(self, q, E, held):
        """At model joints q: point E in front of the camera, 60 px inside the image, PRE_MARGIN px above FINGER_TOP and
        clear of what the hand holds: held = (the loop in the TCP frame, the body's length hanging below its lowest
        point, as a 12 mm thick line)."""
        P = self.P
        cam = P.camera(q)
        if (E - cam[2]) @ cam[1][:, 2] < 0.05:
            return False
        u, v = P.project(cam, E)[0]
        w, h = P.cal["image"]
        if not (60 < u < w - 60 and 60 < v < FINGER_TOP - PRE_MARGIN):
            return False
        p, R = P.arm.pose(q)
        loop = p + held[0] @ R.T
        hull = cv2.convexHull(P.project(cam, loop).astype(np.float32))
        if cv2.pointPolygonTest(hull, (float(u), float(v)), True) > -PRE_MARGIN:
            return False
        body = loop[np.argmin(loop[:, 2])] - np.outer(np.linspace(0, held[1], 9), [0, 0, 1])
        depth = (body - cam[2]) @ cam[1][:, 2]
        r = P.Km[0, 0] * 0.012 / np.maximum(depth, 0.02)
        return bool(np.all(np.linalg.norm(P.project(cam, body) - [u, v], axis=1) > r + PRE_MARGIN))

    def auto_hook(self, img, cam, name):
        """The hook rack's shift from the map in one photo (the insertion start), no clicks (2026-12-22: the whole rack
        10-15 mm -y of the 12-21 map; the hooks may move a little every time). Each tip the map (plus the last shift)
        puts in front of the camera, in the image and not on the black fingers is snapped to the brightest small blob
        (the rounded cap, white top-hat) within AUTO_R px; one shift of the whole rack along the wall (desk y, z; x, the
        hook axis, which one view cannot see well, stays the map's) is fitted to them, the worst dropped while one
        misses by more than AUTO_AGREE px. 1222_2209 offline: snapped tips 2 px (median) from eye reads; one tip alone
        gives y, z within 6 mm, several within 3. (shift or None, record); the overlay in NAME_auto.jpg."""
        P = self.P
        _, R, t = cam
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        k2 = 2 * AUTO_DARK_PAD + 1
        hidden = cv2.dilate((gray < AUTO_DARK).astype(np.uint8), np.ones((k2, k2), np.uint8)) > 0
        seeds, tips = {}, {}
        for k, (E, _) in P.hooks.items():
            X = E + self.rack_shift
            if (X - t) @ R[:, 2] < 0.05:
                continue
            uv = P.project(cam, X)[0]
            x, y = int(uv[0]), int(uv[1])
            if not (AUTO_R // 2 < x < w - AUTO_R // 2 and AUTO_R // 2 < y < h - AUTO_R // 2):
                continue
            seeds[k] = uv
            if hidden[y, x]:
                continue
            tip = snap_tip(gray, uv, AUTO_R)
            if tip is not None and not hidden[int(tip[1]), int(tip[0])]:
                tips[k] = tip
        ks, shift, rr = sorted(tips), None, []
        while ks:
            def res(d):
                return np.concatenate([P.project(cam, P.hooks[k][0] + [self.rack_shift[0], d[0], d[1]])[0] - tips[k] for k in ks])
            f = least_squares(res, self.rack_shift[1:], loss="soft_l1", f_scale=8)
            rr = np.sqrt((f.fun ** 2).reshape(-1, 2).sum(1))
            if rr.max() <= AUTO_AGREE:
                shift = np.r_[self.rack_shift[0], f.x]
                break
            ks.pop(int(np.argmax(rr)))
        lim = AUTO_ONE_MAX if len(ks) == 1 else PRE_SHIFT_MAX
        why = ("훅 끝을 못 찾음" if not tips else "찾은 훅 끝이 서로 맞지 않음" if shift is None else
               f"훅 {len(ks)}개로 지도와 {np.linalg.norm(shift) * 1e3:.0f} mm > {lim * 1e3:.0f} mm"
               if np.linalg.norm(shift - self.rack_shift) > lim else "")
        rec = dict(photo=name, seeds={k: v.round(1).tolist() for k, v in seeds.items()},
                   tips={k: v.round(1).tolist() for k, v in tips.items()}, used=ks,
                   resid_px=np.round(rr, 1).tolist() if shift is not None else None,
                   shift_mm=None if shift is None else (shift * 1e3).round(1).tolist(), why=why)
        view = img.copy()
        for k, uv in seeds.items():
            cv2.circle(view, tuple(int(v) for v in uv), AUTO_R, (0, 0, 255), 1)
            cv2.putText(view, str(k), (int(uv[0]) + 6, int(uv[1]) - 6), 0, 0.8, (0, 0, 255), 2)
        for k, uv in tips.items():
            cv2.circle(view, tuple(int(v) for v in uv), 6, (0, 255, 0) if k in ks else (0, 140, 255), 2)
        if shift is not None:
            for k in ks:
                uv = self.pixels(cam, P.hooks[k][0] + shift)
                if uv is not None:
                    cv2.drawMarker(view, uv[0].tolist(), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(view, f"auto hook: {why or 'shift %s mm' % rec['shift_mm']}", (20, 40), 0, 0.9, (255, 255, 255), 2)
        cv2.imwrite(str(self.out / f"{name}_auto.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return (None if why else shift), rec

    def save_auto_map(self, shift, src):
        """auto_hook's shift written back: the whole map moved by it (HOOK_AUTO, read over the others at the next
        start) and the next seeds started there."""
        P = self.P
        tips = {str(k): ((E + shift - P.base) @ P.Rb).round(5).tolist() for k, (E, _) in P.hooks.items()}
        json.dump(dict(tips_base_m=tips, shift_desk_mm=(shift * 1e3).round(1).tolist(), source=src,
                       time=time.strftime("%Y-%m-%d %H:%M:%S")), open(HOOK_AUTO, "w"), indent=1)
        self.rack_shift = shift

    def shifted_legs(self, plan, hook, shift, q, q_ov):
        """The threading moved by shift, from model joints q: straight to the moved insertion start, the threading
        lines, back out, retreat, to the overview; checked with the shelf's points moved alike. (legs, "") or
        (None, why)."""
        P, arm = self.P, self.P.arm
        Rh, o = plan["Rh"], plan["o"]
        tcp = [w - Rh @ o + shift for w in plan["way"]]
        P.obst.shift(shift)
        try:
            legs = [("to start", arm.line(arm.pose(q)[0], Rh, tcp[0], Rh, q))]
            legs += self.thread_legs(tcp, Rh, plan["back"], legs[-1][1][-1])
            legs.append(("to overview", lerp(legs[-1][1][-1], q_ov)))
            why = self.check_legs(legs, hook)
        except AssertionError:
            why = "IK"
        finally:
            P.obst.shift(-shift)
        return (None, why) if why else (legs, "")

    def prethread(self, plan, hook, views, F, g, q_ov):
        """The pre-thread check on the arm: to the two views, the tip clicked in each, the rays crossed. A good
        measurement (both clicked, rays within GAP_MAX, under PRE_SHIFT_MAX from the map) with checked shifted_legs from
        the second view: (shift, legs), the arm at the second view. Else (None, None), the arm back at the insertion
        start."""
        P = self.P
        E = P.hooks[hook][0]
        obs = []
        for i, (q_view, path) in enumerate(views):
            self.follow(path, leg_secs("view", path))
            img, q, name = self.capture(f"prethread{i + 1}")
            cam = P.camera(q)
            view = self.draw_hang(img, cam, plan, F, g, hook, f"hook {hook}: pre-thread view {i + 1}/2")
            cv2.imwrite(str(self.out / f"{name}_hang.jpg"), view)
            uv = click(img, P.project(cam, E)[0], f"훅 {hook} 끼우기 전 {i + 1}/2: 빨간 + 는 지도의 훅 끝입니다. "
                                                  "실제 훅 끝(위로 꺾인 끝의 둥근 캡 중심)을 클릭")
            if uv is not None:
                obs.append((cam, uv, name))
        why = "두 사진 모두 클릭해야 잴 수 있습니다"
        if len(obs) == 2:
            X, gaps = P.triangulate([(c, uv) for c, uv, _ in obs])
            shift = X - E
            print(f"훅 {hook}: 끼우기 전 측정 끝 desk {np.round(X * 1e3).astype(int)} mm, 지도 대비 x {shift[0] * 1e3:+.1f} (벽 쪽), "
                  f"y {shift[1] * 1e3:+.1f}, z {shift[2] * 1e3:+.1f} mm; 광선 간격 {max(gaps) * 1e3:.1f} mm")
            json.dump(dict(hook=hook, tip_desk_m=X.round(5).tolist(), map_desk_m=E.round(5).tolist(),
                           shift_mm=(shift * 1e3).round(1).tolist(), gap_mm=round(max(gaps) * 1e3, 2),
                           clicks={n: uv.round(1).tolist() for _, uv, n in obs}),
                      open(self.out / f"prethread_{self.n:02d}.json", "w"), indent=1)
            if max(gaps) > GAP_MAX:
                why = f"광선 간격 {max(gaps) * 1e3:.1f} mm > {GAP_MAX * 1e3:.0f} mm (클릭 확인)"
            elif np.linalg.norm(shift) > PRE_SHIFT_MAX:
                why = f"지도와 {np.linalg.norm(shift) * 1e3:.0f} mm 차이 > {PRE_SHIFT_MAX * 1e3:.0f} mm (클릭 확인)"
            else:
                legs, why = self.shifted_legs(plan, hook, shift, views[-1][0], q_ov)
                if legs is not None:
                    return shift, legs
                why = f"옮긴 끼우기 경로가 검사를 통과하지 못했습니다 ({why})"
        print(f"끼우기 전 측정을 쓰지 않습니다: {why}. 끼우기 시작점으로 돌아갑니다.")
        for q_view, path in reversed(views):
            self.follow(path[::-1], leg_secs("view", path))
        return None, None

    def hang(self, F, g, c0, q_ov):
        """Hang the held key on the first of --hook with a plan: carry, thread, let go, back out, overview. False when it
        did not let go at a hook (the arm back where the carry started, the key still held). Each try is logged in
        hangtry_NN.json (the held ring as the hang took it, the hand at the grasp and after the lift, the plan, the
        photos, how far it got and whether it hung), so failed hangs can update the in-hand model later."""
        q = self.now()
        rec = dict(n=self.n, grasp=g.get("rim_turn"), centre=bool(g.get("centre")), aligned=bool(g.get("aligned")),
                   depth=g.get("depth"), ring_r=g.get("ring_r"), dz=self.dz, tcp=hang.TCP, prethread=self.prethread_on,
                   held=dict(c=np.asarray(F["c"]).tolist(), n=np.asarray(F["n"]).tolist(), P=np.asarray(F["P"]).tolist()),
                   body=np.asarray(c0).tolist(), q_grasp=np.asarray(g["down"][-1]).tolist(), q_lift=np.asarray(q).tolist(),
                   jaw_um=int(self.robot.width_um()), hook=None, info=None, stage="", photos=[], hung=None, shift_mm=None)
        log = self.out / f"hangtry_{self.n:02d}.json"

        def save(stage):
            rec["stage"] = stage
            json.dump(rec, open(log, "w"), indent=1, default=float)

        for hook in self.hooks:
            t = time.time()
            try:
                plan, info, tried = self.hang_plan(hook, F, g, c0, q, q_ov)
            except AssertionError as e:
                print(f"훅 {hook}: 계획 없음 ({e}, {time.time() - t:.0f} s)")
                continue
            break
        else:
            save("no hang plan")
            return False
        rec.update(hook=hook, info=info)
        legs = plan["legs"]
        secs = {name: leg_secs(name, path) for name, path in legs}
        print(f"훅 {hook}: scorer P(hang) {info['p']:.2f} ({info['rank'] + 1}번째 후보, 최고 {info['p_top']:.2f}), "
              f"{'옆으로 비킨 뒤 ' if plan['aside'] else ''}구간 " + ", ".join(f"{n} {secs[n]:.1f}s" for n, _ in legs)
              + f" ({time.time() - t:.0f} s 계획)")
        json.dump({"hook": hook, "info": info, "tried": tried, "legs": {n: np.asarray(p).tolist() for n, p in legs}},
                  open(self.out / f"hang_{self.n:02d}.json", "w"))
        save("planned")
        views = self.prethread_views(plan, hook, F, g, c0) if self.prethread_on else None
        print("끼우기 전 확인: " + (f"건너뜀 (--no-prethread{', 끼우기 시작점 사진으로 훅 위치 자동 측정' if self.autohook else ', 지도 그대로 끼웁니다'})"
                                 if not self.prethread_on else
                                 f"{'있음' if views else '없음 (지도 그대로 끼웁니다)'}"))
        carry = [(n, p) for n, p in legs if n in ("rise", "aside", "to mid", "to hook")]
        thread = [(n, p) for n, p in legs if n.startswith("thread")]
        done = []

        def undo():
            print("되돌아갑니다 (같은 길을 거꾸로).")
            for name, path in reversed(done):
                self.follow(path[::-1], secs[name])

        def run(part):
            for name, path in part:
                self.follow(path, secs[name])
                done.append((name, path))

        if ask(f"훅 {hook}: 키를 {lh.KEY_CLEAR * 100:.0f} cm 까지 들어 훅 앞 (끝에서 3 cm 바깥, 4 cm 아래) 으로 옮깁니다 "
               f"(약 {sum(secs[n] for n, _ in carry):.0f}초).") != "y":
            save("declined carry")
            return False
        run(carry)
        img, _, name = self.capture("hook")
        rec["photos"].append(name)
        cam = self.P.camera(self.now())
        view = self.draw_hang(img, cam, plan, F, g, hook, f"hook {hook}: insertion start")
        cv2.imwrite(str(self.out / f"{name}_hang.jpg"), view)
        show(view)
        save("carried")
        tail = [(n, p) for n, p in legs if n in ("back out", "retreat", "to overview")]
        shift = np.zeros(3)
        if self.autohook:
            s, rec["auto"] = self.auto_hook(img, cam, name)
            if s is None:
                print(f"자동 훅 측정: 쓰지 않음 ({rec['auto']['why']}), 지도 그대로")
            else:
                print(f"자동 훅 측정: 훅 {rec['auto']['used']} 끝으로 랙 y {s[1] * 1e3:+.1f}, z {s[2] * 1e3:+.1f} mm "
                      f"(x 는 지도 {s[0] * 1e3:+.1f}), 잔차 {max(rec['auto']['resid_px']):.0f} px")
                self.save_auto_map(s, f"{self.out.name}/{name}")
                moved, why = self.shifted_legs(plan, hook, s, self.now(), q_ov)
                if moved is None:
                    print(f"  옮긴 끼우기 경로가 검사를 통과하지 못해 지도 그대로 끼웁니다 ({why})")
                else:
                    shift = s
                    thread = [(n, p) for n, p in moved if n == "to start" or n.startswith("thread")]
                    tail = [(n, p) for n, p in moved if n in ("back out", "retreat", "to overview")]
        if shift.any() or not self.prethread_on:
            pass
        elif views is None:
            print(f"끼우기 전 확인: 훅 끝이 손가락에 가리지 않는 자세가 없습니다 (IK, 선반/벽 {OBST_CLEAR * 1e3:.0f} mm, 관절 한계). "
                  "지도 그대로 끼웁니다.")
        elif ask(f"끼우기 전 확인: 끼울 때와 같은 손 방향으로 {PRE_BASELINE * 100:.0f} cm 떨어진 두 곳에서 훅 {hook} 끝을 찍습니다 "
                 "(사진마다 창에서 훅 끝 클릭).") == "y":
            s, moved = self.prethread(plan, hook, views, F, g, q_ov)
            if moved is not None:
                shift = s
                done.extend((f"view {i + 1}", p) for i, (_, p) in enumerate(views))
                thread = [(n, p) for n, p in moved if n == "to start" or n.startswith("thread")]
                tail = [(n, p) for n, p in moved if n in ("back out", "retreat", "to overview")]
        rec["shift_mm"] = (shift * 1e3).round(1).tolist()
        secs.update({n: leg_secs(n, p) for n, p in thread + tail + [(f"view {i + 1}", p) for i, (_, p) in enumerate(views or [])]})
        moved_by = (f" {'자동으로 ' if rec.get('auto', {}).get('shift_mm') else ''}측정한 훅 끝으로 "
                    f"{np.linalg.norm(shift) * 1e3:.0f} mm 옮긴 경로." if shift.any() else "")
        if ask(f"훅을 링에 끼웁니다 ({len(thread)}구간, 각 {THREAD_S:.0f}초).{moved_by} 초록 링 안으로 노란 훅이 지나가야 "
               "합니다.") != "y":
            save("declined thread")
            undo()
            return False
        run(thread)
        img, _, name = self.capture("threaded")
        rec["photos"].append(name)
        view = self.draw_hang(img, self.P.camera(self.now()), plan, F, g, hook, f"hook {hook}: threaded", shift)
        cv2.imwrite(str(self.out / f"{name}_hang.jpg"), view)
        show(view)
        save("threaded")
        if ask(f"그리퍼를 열고 {lh.BACK * 100:.1f} cm 빼낸 뒤 {RETREAT * 100:.0f} cm 물러나 overview 로 갑니다.") != "y":
            save("declined release")
            undo()
            return False
        self.robot.grip(OPEN_UM)
        shot = None
        for name, path in tail:
            self.follow(path, secs[name])
            if name == "retreat":
                img, _, shot = self.capture("hung")
                rec["photos"].append(shot)
                show(img)
        hung = ask("키가 훅에 걸려 있습니까? (기록만 합니다)") == "y"
        rec["hung"] = hung
        save("released")
        json.dump({"hook": hook, "hung": hung, "info": info, "shift_mm": (shift * 1e3).round(1).tolist()},
                  open(self.out / f"{shot or f'{self.n:02d}'}_result.json", "w"))
        return True

    def finish_hang(self, spec):
        """A hang stopped after the threading with the arm still there (1222_2209: the threaded overlay crashed): its
        hang_NN.json's back out, retreat (hung photo) and to overview, the answer into hangtry_NN.json. True at the
        overview."""
        _, _, nn = spec.partition(":")
        n = int(nn) if nn else max(int(f.stem[5:]) for f in self.out.glob("hang_*.json"))
        legs = {k: [np.asarray(q) for q in v] for k, v in json.load(open(self.out / f"hang_{n:02d}.json"))["legs"].items()}
        log = self.out / f"hangtry_{n:02d}.json"
        rec = json.load(open(log))
        tail = [(k, legs[k]) for k in ("back out", "retreat", "to overview") if k in legs]
        off = np.degrees(np.abs(self.now() - tail[0][1][0]).max())
        print(f"{self.out.name} 훅 {rec['hook']} (hangtry_{n:02d}, 단계 {rec['stage']}): 끼운 자세와 {off:.2f}° 차이, "
              f"그리퍼 폭 {self.robot.width_um() / 1000:.2f} mm")
        if off > 1.0:
            raise RuntimeError(f"팔이 끼운 자세에서 {off:.1f}° 떨어져 있어 빼내기 경로를 쓸 수 없습니다 (1° 이내)")
        rec["photos"] += [p.stem for p in sorted(self.out.glob("*_threaded.png")) if p.stem not in rec["photos"]]
        if not rec["prethread"] and rec["shift_mm"] is None:
            rec["shift_mm"] = [0.0, 0.0, 0.0]
        self.n = max(int(p.name[:2]) for p in self.out.glob("[0-9][0-9]_*.png")) + 1
        if ask(f"그리퍼를 열고 {lh.BACK * 100:.1f} cm 빼낸 뒤 {RETREAT * 100:.0f} cm 물러나 overview 로 갑니다.") != "y":
            return False
        self.robot.grip(OPEN_UM)
        shot = None
        for name, path in tail:
            self.follow(path, leg_secs(name, path))
            if name == "retreat":
                img, _, shot = self.capture("hung")
                rec["photos"].append(shot)
                show(img)
        rec.update(hung=ask("키가 훅에 걸려 있습니까? (기록만 합니다)") == "y", stage="released", finished_by="--finish-hang")
        json.dump(rec, open(log, "w"), indent=1, default=float)
        json.dump({"hook": rec["hook"], "hung": rec["hung"], "info": rec["info"], "shift_mm": rec["shift_mm"]},
                  open(self.out / f"{shot}_result.json", "w"))
        return True

    def dry_hang(self, run_dir, q_ov):
        """The hang plans for a recorded pick (its last fit_NN.json and plan_NN.json, or folder:NN), from its q_up, for
        each --hook; a centre grasp's ring as held_ring stands it up."""
        F, g, n = load_pick(run_dir)
        print(f"{Path(str(run_dir).partition(':')[0]).name}: fit/plan {n:02d} ({g.get('rim_turn')}), 링 중심 "
              f"{np.round(F['c'] * 1e3).astype(int)} mm, 키 c0 {np.round(F['c0'] * 1e3).astype(int)} mm")
        F, g, c0 = self.held_ring(g, F, F["c0"], bool(g.get("centre")))
        if g.get("centre"):
            print(f"   centre: 선 링 모델 중심 {np.round(F['c'] * 1e3).astype(int)} mm, 몸통 {np.round(c0 * 1e3).astype(int)} mm")
        for hook in self.hooks:
            t = time.time()
            try:
                plan, info, tried = self.hang_plan(hook, F, g, c0, g["q_up"], q_ov)
            except AssertionError as e:
                print(f"훅 {hook}: 계획 없음 ({time.time() - t:.0f} s): {e}")
                continue
            secs = {name: leg_secs(name, path) for name, path in plan["legs"]}
            fails = {w: tried.count(w) for w in dict.fromkeys(tried) if w != "ok"}
            print(f"훅 {hook}: P(hang) {info['p']:.2f} ({info['rank'] + 1}번째 후보, 최고 {info['p_top']:.2f}), sign "
                  f"{plan['sign']:+d}, aside {plan['aside']}, 몸통이 집은 곳 아래 {-plan['body_z'] * 1e3:.0f} mm, "
                  f"계획 {time.time() - t:.0f} s; 탈락 {fails}")
            print("   구간: " + ", ".join(f"{n} {s:.1f}s" for n, s in secs.items()))
            views = self.prethread_views(plan, hook, F, g, c0) if self.prethread_on else None
            if not self.prethread_on:
                pass
            elif views is None:
                print("   끼우기 전 확인: 훅 끝이 손가락에 가리지 않는 자세 없음")
            else:
                E = self.P.hooks[hook][0]
                print("   끼우기 전 확인: " + " | ".join(
                    f"카메라-훅 끝 {np.linalg.norm(self.P.camera(q)[2] - E) * 100:.0f} cm, 픽셀 "
                    f"{self.P.project(self.P.camera(q), E)[0].round().astype(int)}, J {np.round(self.P.enc_deg(q)).astype(int)}, "
                    f"이동 {leg_secs('view', path):.1f}s" for q, path in views))
                for sh in ((3, -9, -1), (0, 10, 0), (0, -15, 5)):   # 1221_1855's hang photos, and either side
                    legs, why = self.shifted_legs(plan, hook, np.array(sh) / 1000, views[-1][0], q_ov)
                    print(f"   {sh} mm 옮긴 끼우기: {'통과' if legs is not None else why}")
            json.dump({"hook": hook, "info": info, "tried": tried, "legs": {n: np.asarray(p).tolist() for n, p in plan["legs"]}},
                      open(self.out / f"dryhang_{hook}.json", "w"))

    # --- hook check: the hook tips measured close up, near the arm poses that hang --------------------------------
    def route(self, q0, q1):
        """A checked joint path from q0 to q1: straight, else over the midpoint lifted hang.LIFT; None if neither keeps
        the desk, the shelf and partition (OBST_CLEAR) clear and the encoder limits."""
        P = self.P
        lerp = lambda a, b: [a + s * (b - a) for s in np.linspace(0, 1, 21)]
        tries = [lerp(q0, q1)]
        pm, Rm = P.arm.pose(0.5 * (q0 + q1))
        q_m, ok = ks.ik(P.arm, pm + [0, 0, hang.LIFT], Rm, 0.5 * (q0 + q1))
        if ok:
            tries.append(lerp(q0, q_m)[:-1] + lerp(q_m, q1))
        for path in tries:
            if P.path_ok(path)[0] and not any(P.check_enc(q)[1] for q in path) and not P.hits(path, OBST_CLEAR)[0]:
                return path
        return None

    def hook_views(self, hook, q):
        """Two look poses at hook's mapped tip (ks.look_poses from the base's side, the first of HOOK_LOOKS with both
        in reach and routes to them from q): ((dist, elev), [(q_look, path), ...]), or (None, None)."""
        P = self.P
        E = P.hooks[hook][0]
        for dist, elev in HOOK_LOOKS:
            looks = ks.solve_look(P.arm, ks.look_poses(E, P.base, HOOK_BASELINE, dist=dist, elev=np.radians(elev)),
                                  [q, P.arm.home])
            if looks is None:
                continue
            a = self.route(q, looks[0])
            b = a and self.route(looks[0], looks[1])
            if a and b:
                return (dist, elev), [(looks[0], a), (looks[1], b)]
        return None, None

    def dry_hook_check(self, q_ov):
        P = self.P
        P.fingers(CLOSED)
        q = q_ov
        for hook in self.check:
            look, views = self.hook_views(hook, q)
            if views is None:
                print(f"훅 {hook}: 닿는 확인 자세 없음")
                continue
            E = P.hooks[hook][0]
            info = []
            for q_look, path in views:
                cam = P.camera(q_look)
                info.append(f"카메라-훅 끝 {np.linalg.norm(cam[2] - E) * 100:.0f} cm, 픽셀 {P.project(cam, E)[0].round().astype(int)}, "
                            f"J {np.round(P.enc_deg(q_look)).astype(int)}, 이동 {leg_secs('look', path):.1f}s")
            print(f"훅 {hook}: TCP {look[0] * 100:.0f} cm, {look[1]}°: " + " | ".join(info))
            q = views[-1][0]
        print("overview 로 돌아가는 길", "있음" if self.route(q, q_ov) else "없음")

    def hook_check(self, q_ov):
        """Empty hand, fingers closed: for each --hook-check hook, two views of its tip from HOOK_BASELINE apart, the tip
        clicked in each, the rays crossed; the measured tips against the map, saved to HOOK_CLOSE on a y."""
        P = self.P
        if ask(f"훅 확인 (빈 손): 그리퍼를 닫고 overview 로 간 뒤 훅 {self.check} 의 끝을 각각 두 곳에서 찍습니다. "
               "사진마다 창에서 훅 끝(위로 꺾인 끝의 둥근 캡 중심)을 클릭합니다.") != "y":
            return
        self.robot.grip(0, secs=1.0)
        P.fingers(CLOSED)
        self.move(q_ov)
        meas = {}
        for hook in self.check:
            look, views = self.hook_views(hook, self.now())
            if views is None:
                print(f"훅 {hook}: 닿는 확인 자세가 없습니다 (IK, 선반/벽 {OBST_CLEAR * 1e3:.0f} mm, 책상, 관절 한계).")
                continue
            if ask(f"훅 {hook}: 훅 끝에서 TCP {look[0] * 100:.0f} cm ({look[1]}° 아래로 봄) 인 두 자세로 갑니다 "
                   f"(약 {sum(leg_secs('look', p) for _, p in views):.0f}초).") != "y":
                continue
            E = P.hooks[hook][0]
            obs = []
            for i, (q_look, path) in enumerate(views):
                self.follow(path, leg_secs("look", path))
                img, q, name = self.capture(f"hook{hook}_{i + 1}")
                cam = P.camera(q)
                uv = click(img, P.project(cam, E)[0], f"훅 {hook} 사진 {i + 1}/2: 빨간 + 는 지도의 훅 끝입니다. 실제 훅 끝을 클릭")
                if uv is not None:
                    obs.append((cam, uv, name, P.project(cam, E)[0]))
            if len(obs) < 2:
                print(f"훅 {hook}: 두 사진 모두 클릭해야 잴 수 있습니다.")
                continue
            X, gaps = P.triangulate([(c, uv) for c, uv, _, _ in obs])
            d = X - E
            px = [float(np.linalg.norm(uv - g)) for _, uv, _, g in obs]
            print(f"훅 {hook}: 측정 끝 desk {np.round(X * 1e3).astype(int)} mm, 지도 대비 x {d[0] * 1e3:+.1f} (벽 쪽), "
                  f"y {d[1] * 1e3:+.1f}, z {d[2] * 1e3:+.1f} mm; 광선 간격 {max(gaps) * 1e3:.1f} mm; 사진의 차이 "
                  + "/".join(f"{x:.0f}" for x in px) + " px")
            meas[hook] = dict(tip_desk_m=X.round(5).tolist(), tip_base_m=(P.Rb.T @ (X - P.base)).round(5).tolist(),
                              map_desk_m=E.round(5).tolist(), gap_mm=round(max(gaps) * 1e3, 2),
                              clicks={n: uv.round(1).tolist() for _, uv, n, _ in obs})
        json.dump(meas, open(self.out / "hook_check.json", "w"), indent=1)
        path = self.route(self.now(), q_ov)
        if path is None:
            print("overview 로 돌아가는 길이 검사를 통과하지 못했습니다. 팔은 이 자세에 있습니다.")
        elif ask("overview 로 돌아갑니다.") == "y":
            self.follow(path, leg_secs("back", path))
        good = {k: v for k, v in meas.items() if v["gap_mm"] <= GAP_MAX * 1e3}
        for k in set(meas) - set(good):
            print(f"훅 {k}: 광선 간격 {meas[k]['gap_mm']} mm > {GAP_MAX * 1e3:.0f} mm 라 저장하지 않습니다 (클릭을 다시 확인).")
        if good and ask(f"훅 {sorted(good)} 의 측정값을 앞으로 hang 계획에 씁니다 ({HOOK_CLOSE.name}).") == "y":
            close = json.load(open(HOOK_CLOSE)) if HOOK_CLOSE.exists() else {"tips_base_m": {}, "runs": {}}
            for k, v in good.items():
                close["tips_base_m"][str(k)] = v["tip_base_m"]
                close["runs"][str(k)] = str(self.out)
            json.dump(close, open(HOOK_CLOSE, "w"), indent=1)
            print("저장:", HOOK_CLOSE)
        P.fingers(hang.OPEN)

    # --- the run ------------------------------------------------------------------------------------------------------
    # --- desk touch: where the fingers really meet the desk at a run's grasp poses ----------------------------------
    def touch(self, run_dir, q_ov):
        """At each plan_*.json grasp of a pick run (the key moved away): the fingers, open as in the grasp, from
        TOUCH_TOP above the plan's bottom straight down to TOUCH_MAX below it in TOUCH_STEP steps, each settled; contact
        = J2 or J3 torque moved toward 0 (load off) from the median of the last 5 free steps by max(TOUCH_NM, 3 x their
        spread), or a joint's settled error changed by TOUCH_DEG (blocked). Then back to the top and the plan's q_up. Writes touch.json: the model's
        lowest finger point (desk frame) at contact, against plan["floor"], where the plan put it."""
        P, rows = self.P, []
        for f in sorted(Path(run_dir).glob("plan_*.json")):
            pl = json.load(open(f))
            down = np.array(pl["down"], float)
            q_bot, q_up = down[-1], np.array(pl["q_up"], float)
            P.fingers(hang.OPEN)
            p, R = P.arm.pose(q_bot)
            q_top, _ = P.arm.ik(p + TOUCH_TOP * ks.Z, R, q_bot, 1000, check=False)
            try:
                path = P.arm.line(p + TOUCH_TOP * ks.Z, R, p - TOUCH_MAX * ks.Z, R, q_top, step=TOUCH_STEP)
            except AssertionError:
                print(f"{f.stem}: 수직선 IK 실패, 건너뜁니다")
                continue
            h = np.array([P.arm.finger_floor(q) for q in path])
            ok, (low, what) = P.path_ok(list(path), need=0.004, fingers=False)
            bad = sorted({j for q in path for j in P.check_enc(q)[1]})
            print(f"{f.stem}: 계획의 손가락 최저 {float(pl['floor']) * 1e3:.1f} mm (지금 모델 {h[0] * 1e3 - TOUCH_TOP * 1e3:.1f}); "
                  f"{h[0] * 1e3:.0f} -> {h[-1] * 1e3:.0f} mm 를 {len(path) - 1} 걸음, 링크 최저 {low * 1e3:.0f} mm ({what}), 한계 밖 {bad}")
            if not ok or bad or self.dry:
                continue
            if ask(f"{f.stem} 자세에서 책상을 더듬습니다 (키는 치워 두세요): 열린 손가락을 모델 높이 {h[0] * 1e3:.0f} mm 에서 "
                   f"1 mm 씩 최대 {h[-1] * 1e3:.0f} mm 까지 내리고, J2/J3 토크가 튀거나 관절이 막히면 멈춥니다. "
                   "누르는 게 보이면 Ctrl-C.") != "y":
                continue
            self.move(q_up)
            self.move(path[0], speed=SLOW)
            time.sleep(0.5)
            e0, sd0, hz = self.robot.effort(1.0)
            print(f"  출발 {h[0] * 1e3:.1f} mm: 토크 {np.round(e0, 2)} N·m (흔들림 {np.round(sd0, 3)}), 피드백 {hz:.0f} Hz")
            if hz < 10:
                print("  토크 피드백이 없습니다: 관절이 막히는 것만 봅니다.")
            free, errs, trace, hit = [(0, e0)], [], [], None
            for i in range(1, len(path)):
                tgt = P.enc_deg(path[i])
                blocked = False
                try:
                    qr = self.robot.go(tgt, SLOW, tol=1.0, timeout=3.0)
                except RuntimeError:
                    qr, blocked = self.robot.q(), True
                time.sleep(0.2)
                e = self.robot.effort(0.2)[0]
                err = qr - tgt
                derr = float(np.abs(err - (np.median(errs[:3], 0) if errs else err))[[1, 2, 4]].max())
                E = np.array([v[1:3] for _, v in free])[-5:]
                pred = np.median(E, 0)
                dev = -np.sign(e0[1:3]) * (e[1:3] - pred)          # > 0: load taken off (toward 0 torque)
                th = np.maximum(TOUCH_NM, 3 * np.abs(E - pred).max(0)) if len(E) >= 4 else np.full(2, TOUCH_NM)
                contact = blocked or derr > TOUCH_DEG or (hz >= 10 and bool((dev > th).any()))
                trace.append(dict(h_mm=float(h[i] * 1e3), torque=e.round(3).tolist(), dev=dev.round(3).tolist(),
                                  th=th.round(3).tolist(), derr_deg=round(derr, 3), blocked=blocked))
                print(f"  {h[i] * 1e3:5.1f} mm: J2 {e[1]:+.2f} ({dev[0]:+.2f}/{th[0]:.2f}) J3 {e[2]:+.2f} ({dev[1]:+.2f}/{th[1]:.2f}) "
                      f"N·m, 관절 오차 변화 {derr:.2f}°" + (" 막힘" if blocked else "") + ("  <- 닿음" if contact else ""), flush=True)
                if contact:
                    hit = i
                    break
                free.append((i, e))
                errs.append(err)
            self.robot.go(P.enc_deg(path[0]), SLOW, tol=0.5)
            self.move(q_up)
            rows.append(dict(plan=f.stem, floor_plan_mm=float(pl["floor"]) * 1e3, contact_mm=float(h[hit] * 1e3) if hit else None,
                             last_free_mm=float(h[hit - 1] * 1e3) if hit else None, start_torque=e0.round(3).tolist(),
                             torque_sd=sd0.round(4).tolist(), hz=float(hz), q_bot_enc=P.enc_deg(q_bot).round(3).tolist(),
                             trace=trace))
            print(f"  -> " + (f"닿음: 모델 높이 {h[hit] * 1e3:.1f} mm (바로 위 {h[hit - 1] * 1e3:.1f} mm 는 비어 있음). 계획은 "
                              f"{float(pl['floor']) * 1e3:.1f} mm 였으니 실제 손가락은 모델보다 약 {h[hit] * 1e3:.0f} mm 낮게 갑니다."
                              if hit else "끝까지 닿지 않았습니다."))
            json.dump(rows, open(self.out / "touch.json", "w"), indent=1)

    def run(self):
        P = self.P
        q_ov, Z0 = self.overview_q()
        cam = P.camera(q_ov)
        print(f"overview: 목표 {np.round(Z0 * 1e3).astype(int)} mm (desk), 카메라 높이 {cam[2][2] * 1e3:.0f} mm, "
              f"관절(encoder) {np.round(P.enc_deg(q_ov), 1)}")
        if self.dry:
            self.q_dry = np.zeros(6)
            if self.check:
                return self.dry_hook_check(q_ov)
            if self.touch_dir:
                return self.touch(self.touch_dir, q_ov)
            return self.dry_hang(self.dry_dir, q_ov) if self.dry_dir else self.dry_run(q_ov, Z0)
        q_enc = self.robot.q()
        st = self.robot.status()
        print(f"현재 관절 {np.round(q_enc, 1)}, 상태 {st}")
        enabled = st.ctrl_mode == 0x01 and all(self.robot.p.GetArmEnableStatus())
        if self.finish_of and not enabled:
            raise SystemExit("--finish-hang: 팔이 enable 되어 있지 않습니다 (끼운 자세에 멈춘 팔에서만 씁니다).")
        if enabled:                                               # left enabled by an earlier run
            if ask("팔이 이미 enable 되어 있습니다 (CAN 제어). 이 자세에서 이어서 합니다.") != "y":
                return
            if self.finish_of and not self.finish_hang(self.finish_of):
                return
            q = self.now()
            low = P.arm.finger_floor(q)
            if low < LINK_CLEAR + 0.01:                           # e.g. a --touch stopped with Ctrl-C at the desk
                p, R = P.arm.pose(q)
                if ask(f"손가락이 책상 가까이 (모델 {low * 1e3:.0f} mm) 있습니다: 먼저 4 cm 곧게 올립니다.") != "y":
                    return
                self.follow(P.arm.line(p, R, p + [0, 0, 0.04], R, q), LIFT_S)
            self.robot.grip(OPEN_UM)
            self.empty_um = 0
            return self.after_enable(q_ov)
        # as 05_go_zero_hold.py: leave teach mode only at the zero pose (J2, J3 +-5, J5 where it sags, others +-10)
        # J1 carries no gravity load: 2026-12-21 a run left it at -12.7 after the disable
        if (np.abs(q_enc[[1, 2]]).max() > 5 or abs(q_enc[0]) > 20 or np.abs(q_enc[[3, 5]]).max() > 10
                or not -5 < q_enc[4] < 35):
            raise SystemExit("영점 자세가 아닙니다 (J2·J3 ±5°, J1 ±20°, J4·J6 ±10°, J5 -5~35°). 손으로 영점에 옮긴 뒤 다시 실행하세요.")
        from_teach = st.ctrl_mode == 0x02
        if from_teach and st.teach_status not in (0x00, 0x02):
            raise SystemExit("티칭 모드입니다: 영점 자세에서 티칭 버튼을 짧게 눌러 끈 뒤(LED off) 다시 실행하세요.")
        if ask(f"{'티칭 모드를 해제하고 ' if from_teach else ''}팔을 enable 합니다 (그리퍼를 한 번 닫았다가 20 mm 로 엶). "
               "팔 주변이 비어 있고 전원을 바로 뽑을 수 있습니까?") != "y":
            return
        if from_teach:
            while self.robot.p.DisablePiper():
                time.sleep(0.01)
            time.sleep(0.5)
        self.robot.enable()
        self.empty_um = self.robot.grip(0, secs=1.5)
        print(f"빈 그리퍼를 닫은 폭 {self.empty_um / 1000:.2f} mm, 연 폭 {self.robot.grip(OPEN_UM) / 1000:.1f} mm")
        self.after_enable(q_ov)

    def after_enable(self, q_ov):
        if self.air:
            self.air_test(q_ov)
        if self.check:
            self.hook_check(q_ov)
            return self.finish()
        if self.touch_dir:
            self.touch(self.touch_dir, q_ov)
            return self.finish()
        self.attempts(q_ov)

    def attempts(self, q_ov):
        """Overview -> looks -> fit -> grasp, again until the overview gate is declined; then home and disable. Any
        other declined gate goes back to the overview gate."""
        P = self.P
        while True:
            if ask(f"overview 자세로 갑니다 ({SPEED}%).") != "y":
                break
            self.move(q_ov)
            img, q, name = self.capture("overview")
            k = self.coarse(img, q, name)
            if k is None:
                print(f"물체를 못 찾았습니다 (SAM3 \"{self.obj}\", 베이스에서 {REGION[0] * 100:.0f}-{REGION[1] * 100:.0f} cm). "
                      f"창의 두 초록 호 사이 (베이스에서 {REACH[0] * 100:.0f}-{REACH[1] * 100:.0f} cm) 에 손가락에 가리지 않게 놓으세요.")
                continue
            c0, kpe.W["key_pts"], score = k
            print(f"키 c0 {np.round(c0 * 1e3).astype(int)} mm, 베이스에서 {np.linalg.norm(c0[:2] - P.base[:2]) * 1e3:.0f} mm, SAM {score:.2f}")
            elev, looks = self.plan_looks(c0, kpe.LOOKS, q)
            if looks is None:
                dist = np.linalg.norm(c0[:2] - P.base[:2])
                where = ("너무 가깝습니다: 바깥쪽으로" if dist < REACH[0] else "너무 멉니다: 베이스 쪽으로" if dist > REACH[1]
                         else "조금")
                print(f"look 자세가 닿지 않습니다. 베이스에서 {dist * 100:.0f} cm 로 {where} 옮겨 창의 두 초록 호 사이 "
                      f"({REACH[0] * 100:.0f}-{REACH[1] * 100:.0f} cm) 에 놓으세요.")
                continue
            dcam = [np.linalg.norm(P.camera(x)[2] - c0) for x in looks]
            if ask(f"look 2곳으로 갑니다 (TCP 가 키에서 {elev[0] * 100:.0f} cm, {elev[1]}° 아래; 카메라-키 "
                   f"{dcam[0] * 100:.0f}/{dcam[1] * 100:.0f} cm).") != "y":
                continue
            obs, views = [], []
            self.look(looks, c0, obs, views)
            F = self.fit(obs, c0)
            if F is not None and F["rms_px"] > RELOOK_PX:
                elev2, more = self.plan_looks(c0, [o for o in kpe.LOOKS if o[0] <= elev[0] and o[1] > elev[1]], self.now())
                if more is not None and ask(f"fit RMS {F['rms_px']:.1f} px: 위에서 2장 더 봅니다 {elev2}.") == "y":
                    self.look(more, c0, obs, views)
                    F = self.fit(obs, c0)
            self.draw_fit(views, F, c0)
            if F is None or F["rms_px"] > kpe.LOOP_ABSTAIN_PX:
                print(f"링 fit 실패 (RMS {None if F is None else round(F['rms_px'], 1)} px): 포기합니다.")
                continue
            elev_deg = np.degrees(np.arcsin(min(1.0, abs(F["n"][2]))))
            print(f"링 fit: 중심 {np.round(F['c'] * 1e3).astype(int)} mm, 축 기울기 {elev_deg:.0f}°, RMS {F['rms_px']:.2f} px")
            json.dump({"c0": c0.tolist(), "c": F["c"].tolist(), "n": F["n"].tolist(), "P": F["P"].tolist(), "rms_px": F["rms_px"],
                       "eye": None if self.key_eye is None else self.key_eye.tolist()},
                      open(self.out / f"fit_{self.n:02d}.json", "w"))
            g = None
            up_deg = 90 - elev_deg                                # the ring's face above the desk
            names = dict(flat="모서리 먼저 집기", across="양면 집기 (across)", centre="패드 가운데로 세워 집기 (centre)", tip="tip pinch")
            order = ([self.grasp_mode] if self.grasp_mode != "auto" else ["flat", "across", "centre"] if elev_deg >= FLAT_ELEV
                     else ["centre", "across"] if up_deg < CENTRE_UP else ["across", "centre"])
            print(f"링 모양: 링 면이 책상에서 {up_deg:.0f}° 서 있음 -> "
                  + (f"--grasp {self.grasp_mode}: " if self.grasp_mode != "auto" else
                     f"누운 링 (≤ {90 - FLAT_ELEV:.0f}°): " if elev_deg >= FLAT_ELEV else
                     f"기운 링 (< {CENTRE_UP:.0f}°): " if up_deg < CENTRE_UP else f"선 링 (≥ {CENTRE_UP:.0f}°): ")
                  + " -> ".join(names[k] for k in order))
            for kind in order:
                g = dict(flat=lambda: self.flat_grasp(F, c0), across=lambda: self.grasp(F), centre=lambda: self.centre_grasp(F, c0),
                         tip=lambda: self.tip_grasp(F, c0))[kind]()
                if g is not None:
                    print(f"  {names[kind]}: {g['rim_turn']}")
                    break
                why = dict(flat=getattr(self, "flat_why", None), centre=getattr(self, "centre_why", None), tip=getattr(self, "tip_why", None))
                print(f"  {names[kind]} 후보 없음 {dict(why[kind]) if why.get(kind) is not None else ''}")
            if g is not None and self.dz:
                print(f"  팔이 모델보다 {self.dz * 1e3:.1f} mm 낮게 가므로 (desk touch) 그만큼 올린 손으로 찾은 계획입니다.")
            if g is None:
                out = (F["c"] - P.base)[:2] / np.linalg.norm((F["c"] - P.base)[:2])
                facing = abs(F["n"][:2] @ out) / max(np.linalg.norm(F["n"][:2]), 1e-9) > 0.7
                print("집을 후보가 없습니다 (IK, 손가락-링 간섭, 책상 높이)." + (
                    " 링 면이 로봇을 정면으로 봅니다 (축이 베이스 쪽): 위에서 내려가는 자세가 닿지 않으니 키를 90° 돌려 "
                    "링 면이 베이스 방향과 나란하게 놓아 주세요." if facing else ""))
                continue
            self.draw_plan(views, g)
            json.dump({k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in g.items()},
                      open(self.out / f"plan_{self.n:02d}.json", "w"), default=str)
            print(f"grasp{' (누운 링, 모서리 먼저)' if g.get('flat') else ' (tip pinch)' if g.get('tip') else ' (centre)' if g.get('centre') else ''}: "
                  f"scorer {g['score']:.2f}, {g['rim_turn']}, "
                  f"손가락 최저 {g['floor'] * 1e3:.1f} mm, 내려가는 길 최저 {g['low'] * 1e3:.0f} mm ({g['what']})")
            if not g["ok"]:
                print("내려가는 길에서 팔이나 카메라가 책상에 너무 가깝습니다: 포기합니다.")
                continue
            if ask("집기 위 6 cm 지점으로 갑니다.") != "y":
                continue
            self.move(g["q_up"])
            flat, tip, centre = bool(g.get("flat")), bool(g.get("tip")), bool(g.get("centre"))
            if flat or tip or centre:
                print(f"그리퍼를 {g['open_um'] / 1000:.0f} mm 로 맞춥니다 (bench 의 손가락 간격).")
                self.robot.grip(g["open_um"])
            if ask(f"6 cm 를 {DESCEND_S:.0f}초에 이어서 내려가 그리퍼를 닫고"
                   + (f" (effort {FLAT_EFFORT / 1000:.1f} N·m, 약 {FLAT_F:.0f} N) {FLAT_LIFT * 100:.0f} cm 곧게" if flat else
                      f" (effort {TIP_EFFORT / 1000:.1f} N·m, 약 5 N) {TIP_LIFT * 100:.0f} cm 곧게" if tip else
                      f" (effort {CENTRE_EFFORT / 1000:.1f} N·m, 약 10 N) {CENTRE_LIFT * 100:.0f} cm 곧게" if centre else "")
                   + f" {LIFT_S:.0f}초에 올라옵니다.") != "y":
                if flat or tip or centre:
                    self.robot.grip(OPEN_UM)
                continue
            self.follow(g["down"], DESCEND_S)
            shot = self.capture("bottom")[2]                     # 1222_2011: both centre tries closed on nothing and the
            w = self.robot.grip(0, effort=FLAT_EFFORT if flat else TIP_EFFORT if tip else CENTRE_EFFORT if centre else EFFORT, secs=1.5)
            shot += ", " + self.capture("closed")[2]             # key moved; the wrist sees the fingers and the ring here
            print(f"닫음: 그리퍼 폭 {w / 1000:.2f} mm (사진 {shot})")
            json.dump({"jaw_um": int(w)}, open(self.out / f"closed_{self.n:02d}.json", "w"))
            self.follow(g["lift"] if flat or tip or centre else g["down"][::-1], LIFT_S)
            time.sleep(1.0)
            w = self.robot.width_um()
            held = w > self.empty_um + EMPTY_UM
            print(f"들어올림: 그리퍼 폭 {w / 1000:.2f} mm -> {'잡고 있음' if held else '빈 손'}")
            img, _, name = self.capture("after")
            show(img)
            json.dump({"jaw_um": int(w), "held_by_jaw": bool(held)}, open(self.out / f"{name}_result.json", "w"))
            if flat:
                print("누운 링 집기 뒤에는 손 안 링 모양이 걸기 모델과 달라서 걸지 않습니다.")
            elif held and self.hooks and self.hang(*self.held_ring(g, F, c0, centre), q_ov):
                continue
            if ask("그리퍼를 열어 키를 내려놓습니다 (약 6 cm 높이).") == "y":
                self.robot.grip(OPEN_UM)
        self.finish()

    def finish(self):
        if ask(f"영점 자세로 돌아갑니다 ({SPEED}%).") == "y":
            self.robot.grip(0, secs=0.8)
            self.move(self.P.model_q(np.zeros(6)))
            if ask("모터를 disable 합니다 (J5 가 자중으로 처집니다).") == "y":
                while self.robot.p.DisablePiper():
                    time.sleep(0.01)
                print("disable 완료")

    def dry_run(self, q_ov, Z0):
        P = self.P
        ok, worst = P.path_ok(P.joint_path(np.zeros(6), q_ov))
        print(f"영점 -> overview: 책상 위 최저 {worst[0] * 1e3:.0f} mm ({worst[1]}), 통과 {ok}")
        cam = P.camera(q_ov)
        uv, depth = ks.project(cam, Z0)
        print(f"overview 에서 목표점 픽셀 {uv[0].round()}, 거리 {depth[0] * 100:.0f} cm")
        foot = P.on_plane(cam, [[0, 0], [1279, 0], [1279, 719], [0, 719]], 0.0)
        print("overview 시야 (책상 위, desk mm):", np.round(foot[:, :2] * 1e3).astype(int).tolist())
        self.q_dry = q_ov
        rng = np.random.default_rng(1)
        for trial in range(3):                                    # synthetic rings around the zone
            c0 = Z0 + np.r_[rng.uniform(-0.06, 0.06, 2), KEY_H]
            elev, looks = self.plan_looks(c0, kpe.LOOKS, q_ov)
            if looks is None:
                print(f"trial {trial}: c0 {np.round(c0 * 1e3).astype(int)} look 불가")
                continue
            dcam = [np.linalg.norm(P.camera(x)[2] - c0) * 100 for x in looks]
            ang = rng.uniform(0, np.pi)
            tilt = np.radians(rng.choice([20, 45, 70]))
            n = np.r_[np.cos(tilt) * np.cos(ang), np.cos(tilt) * np.sin(ang), np.sin(tilt)]
            c = c0 + np.r_[0, 0, 0.01]
            th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            b1 = np.cross(n, ks.Z if abs(n[2]) < 0.9 else [1, 0, 0])
            b1 /= np.linalg.norm(b1)
            b2 = np.cross(n, b1)
            curve = c + 0.012 * (np.outer(np.cos(th), b1) + np.outer(np.sin(th), b2))
            kpe.W["key_pts"] = c0 + rng.normal(0, 0.008, (200, 3)) * [1, 1, 0.3] - [0.02, 0, 0]
            self.q_dry = looks[-1]
            t0 = time.time()
            g = self.grasp(dict(c=c, n=n, P=curve))
            msg = "후보 없음" if g is None else (f"score {g['score']:.2f} rim/turn/tilt {g['rim_turn']} 손가락 최저 "
                                              f"{g['floor'] * 1e3:.1f} mm, 내려가는 길 최저 {g['low'] * 1e3:.0f} mm ({g['what']}) ok {g['ok']}")
            print(f"trial {trial}: c0 {np.round(c0 * 1e3).astype(int)}, look {elev}, 카메라-키 {dcam[0]:.0f}/{dcam[1]:.0f} cm, "
                  f"링 기울기 {np.degrees(tilt):.0f}°: {msg} ({time.time() - t0:.1f} s)")
            self.q_dry = q_ov


def main():
    global FLAT_FLOOR
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "real/pick" / time.strftime("%m%d_%H%M")))
    ap.add_argument("--can", default="can0")
    ap.add_argument("--dry", action="store_true", help="plan checks only: no arm, camera or SAM3")
    ap.add_argument("--air-test", action="store_true", help="first the streamed 6 cm line in the air at the overview")
    ap.add_argument("--tip", type=float, default=0.0,
                    help="mm: plan the pinch this much nearer the fingertips (TCP is 5 mm in from the finger ends)")
    ap.add_argument("--grasp", choices=("auto", "across", "centre", "tip"), default="auto",
                    help="auto: a flat ring corner-first, then across, then centre; a ring face less than CENTRE_UP (60 deg) "
                         "up centre then across, else across then centre; across/centre/tip: only that one")
    ap.add_argument("--hook", default="", help="hang a held key on the first of these hooks with a plan (e.g. 3,4)")
    ap.add_argument("--dry-hang", default="", help="a pick run folder (or folder:NN for fit/plan NN): hang plans for its "
                    "last fit and plan, no arm")
    ap.add_argument("--no-prethread", action="store_true",
                    help="skip the pre-thread check (the hook tip clicked in two views, the threading moved onto it): "
                         "thread onto the map; every hang try is logged in hangtry_NN.json for later updates")
    ap.add_argument("--no-autohook", action="store_true",
                    help="no auto_hook: the hook rack's shift is not measured from the insertion-start photo")
    ap.add_argument("--finish-hang", default="", help="a run folder (or folder:NN) whose hang stopped after the threading, "
                    "the arm still enabled there: open, back out, retreat, the hung photo and answer into its hangtry_NN.json, "
                    "then on as usual; photos go into that folder")
    ap.add_argument("--hook-check", default="", help="empty hand: measure these hooks' tips close up (e.g. 4,5,6)")
    ap.add_argument("--flat-floor", type=float, default=FLAT_FLOOR * 1e3,
                    help="mm: a flat ring's corner-first pinch keeps the finger ends (135 mm) this far above the desk")
    ap.add_argument("--touch", default="", help="a pick run folder: feel the desk at its grasp poses (key moved away)")
    ap.add_argument("--dz", type=float, default=None,
                    help="mm: command every grasp this much higher (default: desk_touch.json's dz_m, else 0)")
    ap.add_argument("--obj", default=kpe.KEY_TEXT, help='SAM3 prompt for the object in the overview (1221_1836, a house '
                    'key: "keychain" 0.44-0.91 where "key fob" gave 0.05-0.79)')
    a = ap.parse_args()
    if a.finish_hang:
        a.out = a.finish_hang.partition(":")[0]
    hang.TCP += a.tip / 1000
    FLAT_FLOOR = a.flat_floor / 1000
    pk = Pick(a)
    try:
        pk.run()
    except KeyboardInterrupt:
        print("\n중단: 명령 전송을 멈췄습니다. 팔은 마지막 목표 자세를 유지합니다 (전원을 끄기 전에 팔을 받치세요).")
    except (RuntimeError, AssertionError) as e:
        print(f"\n멈춤: {e}\n팔은 마지막 목표 자세를 유지합니다. 다시 실행하면 이 자세에서 이어서 합니다.")
    except Exception:                                             # a code error (1222_2209: an overlay after the threading)
        import traceback
        traceback.print_exc()
        print("\n멈춤 (코드 오류): 팔은 마지막 목표 자세를 유지합니다. 훅에 끼운 뒤라면 --finish-hang 폴더:NN 으로 빼냅니다.")


if __name__ == "__main__":
    main()
