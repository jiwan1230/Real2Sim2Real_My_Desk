"""Closed-loop car-key pick, steps 1-3 of the skill pipeline: coarse key from the top camera -> two wrist looks
-> ring landmarks (network) -> ring fit -> pinch the top wire from above -> lift 60 mm and hold 2 s. Every held-out
scene is run twice from the same state after the looks: with the PRIVILEGED ring pose (the scripted expert) and
with the PERCEIVED one, so the gap is perception alone.

Desk guard (step 3, depth): the pinch point is kept FINGER_CLEAR above the desk height that the top camera's depth
gives around the key (key_skill.desk_height), whatever the ring fit says.
Success: the ring rose 40 mm or more and its top wire is still within 8 mm of the pinch point after the 2 s hold.
Also counted: finger-desk contact, the robot touching anything but the key, and what the key touched.
--calib adds a hand-eye error (1 mm, 0.3 deg, focal 0.5 %, 1 sigma, as in the geometry pilot) to what the robot
believes about the wrist camera. --log N writes the first N perceived episodes as robot training data
(episode_log.py, data/episodes/). --place wide puts the key anywhere (key_skill.random_scene) at any yaw; the
looks are from the robot's side, the first of LOOKS in reach, and a ring fit RMS over RELOOK_PX adds two views from
higher up.

    MUJOCO_GL=egl python key_pick_eval.py [--scenes 100] [--calib] [--log 20]
    MUJOCO_GL=egl python key_pick_eval.py --place wide --seed0 700000 --model data/key_kp_wide/model.pt
"""
import argparse
import json
import os
import pickle
from multiprocessing import Pool

import cv2
import mujoco
import numpy as np

import key_skill as ks
import loop_fit as lf
import loop_objects
import perception as pc
import piper_hang_demo as hang
from hang_test import RING_WIRE, loop_points, ring_frame, wire_dist

BASELINE = 0.09
SEED0 = 200_000                                # held out: train seeds 0-999, val 100000-100199
GRIP = -hang.SQUEEZE / hang.GRIP_KP
FINGER_CLEAR = 0.005 + 0.004                   # finger ends 5 mm below the TCP, plus 4 mm
ABSTAIN_PX = 6.0                               # ring fit RMS above which the skill gives up
FLOOR = 0.002                                  # lowest finger point above the desk at the pinch
FLAT_ELEV = 60.0                               # fitted ring axis this far above level: not pinchable, re-stage
KEY_TEXT, KEY_TH = "key fob", 0.2              # SAM3 prompt and threshold (perception_check: 27/27 found)
RELOOK_PX = 1.0                                # wide: above this RMS, two more views from higher up (exact-calib
                                               # RMS: median 0.22, P95 0.39 px; with the hand-eye error 0.38, 0.67)
LOOKS = ((0.15, 45), (0.15, 55), (0.12, 45), (0.12, 55), (0.12, 65))   # wide: (distance m, deg down) to try in
                                               # order; PiPER looks only from its side (key_skill.look_poses)
RIM = np.radians([0, 15, -15, 30, -30])          # pinch points around the ring, from its top (grasp_data_a: 60 deg
                                               # held clean in 0 of 163 runs, 0 and 30 deg in about half)
TURN = (0, 1 / 3, 2 / 3, 1)                    # fractions of the turn about the wire that makes the approach vertical
TILT = (15, -15, 30, -30)                      # top point only: the in-plane approach tilted about the axis (deg)
FOB_CLEAR = 0.002                              # finger plates to the key's points (top-camera depth, less the ring)
RING_SKIP = 0.004                              # key points this close to the fitted ring are the ring itself
LOOP_TEXT, LOOP_TH = "loop", 0.1               # --loop: SAM3 prompt for the wire in the wrist looks (sam_loop_test.py,
                                               # 9 loop objects: half the wire or more in 0.83 of the views)
LOOP_RELOOK_PX, LOOP_ABSTAIN_PX = 3.0, 6.0     # --loop: curve fit RMS (mask px to curve) for two more views / giving up
LOOP_RIM_DEG = float(os.environ.get("LOOP_RIM_DEG", 35.0))   # --loop: pinch points whose outward normal is this close
LOOP_RIM_STEP = 0.004                          # to the preferred side, this far apart (m), at most LOOP_RIM_N of them
LOOP_RIM_N = int(os.environ.get("LOOP_RIM_N", 7))   # (env: wider sets for tilted loops, whose top often lies over the body)
W = None


class Arm(hang.Arm):
    """The demo's arm, also recording what the robot itself touches (finger-desk contact steps apart) and calling
    an optional per-step logger."""

    def __init__(self, m, d):
        super().__init__(m, d)
        mount = m.body("piper_mount").id                         # the wrist camera housing counts as robot too
        cam = [b for b in range(m.nbody) if m.body_rootid[b] == mount and b not in self.robot and b != mount]
        self.robot |= set(cam)
        self.mc.geom_margin[[g for g in range(m.ngeom) if m.geom_bodyid[g] in cam]] = hang.CLEAR
        self.fingers = {m.body(n).id for n in ("piper/link7", "piper/link8")}
        self.desk = {b for b in range(m.nbody) if m.body(m.body_rootid[b]).name == "desk_top"}
        self.finger_desk, self.robot_hit, self.logger, self.phase = 0, set(), None, ""
        self.home = m.key("home").qpos[:6].copy()
        self.occ = None                                          # set: clearance from depth (no scene truth)
        self.links = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.robot and m.body_weldid[m.geom_bodyid[g]] != 0
                      and (m.geom_contype[g] or m.geom_conaffinity[g])]   # moving links, wrist camera included
        self.finger_geoms = [g for g in self.links if m.geom_bodyid[g] in self.fingers]

    def boxes(self, q=None, geoms=None):
        """The robot's link boxes (perception.geom_boxes) at joint angles q (default: now), from FK only."""
        k = self.kc
        k.qpos[:] = self.d.qpos
        if q is not None:
            k.qpos[:6] = q
        mujoco.mj_kinematics(self.mc, k)
        return pc.geom_boxes(self.mc, k, self.links if geoms is None else geoms)

    def near(self, path):
        """With self.occ set: the obstacle voxels the arm comes within CLEAR of along a joint path, from the
        depth map (no scene truth); otherwise the simulator's scene (hang.Arm.near, privileged)."""
        if self.occ is None:
            return super().near(path)
        out = set()
        for q in path:
            out |= set(self.occ.near(self.boxes(q), hang.CLEAR).tolist())
        return out

    def finger_floor(self, q):
        """Lowest point of the fingers at joint angles q (FK and the finger boxes)."""
        return min(c[2] - np.abs(R[2]) @ h for c, R, h in self.boxes(q, self.finger_geoms))

    def reset_counts(self):
        self.finger_desk, self.robot_hit, self.touched = 0, set(), set()

    def step(self, q_ref, grip):
        super().step(q_ref, grip)
        m, d = self.m, self.d
        desk = False
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self.robot) != (b2 in self.robot):
                other = b2 if b1 in self.robot else b1
                name = m.body(m.body_rootid[other]).name
                if name != "car_key":
                    self.robot_hit.add(name)
                desk |= bool({b1, b2} & self.fingers) and other in self.desk
        self.finger_desk += desk
        if self.logger:
            self.logger.step(self, q_ref, grip)


def init(model_path, log_dir, place, ring="stand", physics=False, sam=None, scorer=None, aperture=None, loop=False):
    global W, KEY_TEXT
    import torch
    import key_kp_net
    torch.set_num_threads(2)
    views = ks.load()
    KEY_TEXT = (loop_objects.variant()[1] or {}).get("text", KEY_TEXT)   # LOOP_VARIANT: what that object is called
    m = views.m
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    arm = Arm(m, d)
    base = d.xpos[m.body("piper/base_link").id].copy()
    c, _ = ring_frame(m, d)
    seeds = [arm.reach(p, R, d.qpos[:6].copy()) for p, R in ks.look_poses(c, base, BASELINE)]
    W = dict(views=views, m=m, d=d, arm=arm, base=base, seeds=seeds, net=key_kp_net.load(model_path), log_dir=log_dir,
             place=place, ring=ring, physics=physics, sam=pc.Sam3Client(*sam) if sam else None,
             scorer=pickle.load(open(scorer, "rb")) if scorer else None, aperture=aperture or hang.OPEN, loop=loop)


def predict(cam, rgb, c0):
    """Landmarks (full-res px) and visibility probabilities in one wrist image, the crop centred where the robot
    believes c0 projects."""
    import torch
    A = ks.crop_affine(ks.project(cam, c0)[0][0])
    x = torch.from_numpy(ks.warp(rgb, A)).permute(2, 0, 1)[None]
    with torch.no_grad():
        _, kp, vlog = W["net"](x)
    kp = kp[0].numpy()
    return (kp - A[:, 2]) / A[0, 0], torch.sigmoid(vlog[0]).numpy()


def _turn(v, k, ang):
    """v turned by ang about the unit axis k (Rodrigues)."""
    return v * np.cos(ang) + np.cross(k, v) * np.sin(ang) + k * (k @ v) * (1 - np.cos(ang))


def ring_points(c, n, k=72):
    up = ks.Z - (ks.Z @ n) * n
    up /= np.linalg.norm(up)
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)[:, None]
    return c + ks.RING_R * (np.cos(t) * up + np.sin(t) * np.cross(n, up))


def key_points(cam, depth, mask, desk_z, voxel=0.002, step=0.003):
    """The key as the top camera sees it: its mask's depth points above the desk (voxelised), each extended down
    to the desk in `step`s, since what hides under a seen surface is taken as solid."""
    P = pc.backproject(cam, depth, mask)
    P = P[P[:, 2] > desk_z + 0.002]
    if not len(P):
        return P
    P = (np.unique(np.floor(P / voxel).astype(np.int64), axis=0) + 0.5) * voxel
    cols = [np.c_[P[P[:, 2] > z][:, :2], np.full((P[:, 2] > z).sum(), z)] for z in np.arange(desk_z + step, P[:, 2].max(), step)]
    return np.vstack([P] + cols)


def fob_points(c, n, curve=None):
    """The key's points (locate(): top camera) less those within RING_SKIP of the ring (c, n), or of the loop
    curve (--loop): the fob, its tag, anything of the key the finger plates must not land on. None without the top
    camera's key (no SAM3)."""
    P = W.get("key_pts")
    if P is None:
        return None
    if curve is not None:
        return P[lf.polyline_dist(P, curve) > RING_SKIP]
    v = P - c
    h = v @ n
    return P[np.hypot(np.linalg.norm(v - np.outer(h, n), axis=1) - ks.RING_R, h) > RING_SKIP]


def rim_points(P, n, away):
    """Pinch points along a loop curve (P: closed curve samples, n: its axis): (deg, point, outward in-plane normal)
    for the samples whose outward normal is within LOOP_RIM_DEG of `away` (in the plane), LOOP_RIM_STEP apart,
    nearest first; any direction if away is None. The curve's counterpart of RIM about the ring's top."""
    c = P.mean(0)
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    R = np.cross(T, n)
    R *= np.sign(((P - c) * R).sum(1))[:, None]
    R /= np.linalg.norm(R, axis=1)[:, None]
    ang = np.degrees(np.arctan2(np.cross(away, R) @ n, R @ away)) if away is not None else np.zeros(len(P))
    picked = []
    for i in np.argsort(np.abs(ang), kind="stable"):
        if abs(ang[i]) > LOOP_RIM_DEG or len(picked) == LOOP_RIM_N:
            break
        if all(np.linalg.norm(P[i] - P[j]) >= LOOP_RIM_STEP for j in picked):
            picked.append(i)
    return [(float(ang[i]), P[i], R[i]) for i in picked]


def fob_points_true(m, d, step=0.002):
    """The simulator's key less its ring (privileged): points filling its collision geoms."""
    kb, rb = m.body("car_key").id, m.body("car_key_ring").id
    T = mujoco.mjtGeom
    out = []
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if m.body_rootid[b] != kb or b == rb or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        a, s, t = m.geom_aabb[g], m.geom_size[g], m.geom_type[g]
        ax = [np.linspace(-h, h, max(2, int(2 * h / step) + 1)) for h in a[3:]]
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) + a[:3]
        if t == T.mjGEOM_ELLIPSOID:
            G = G[((G / s) ** 2).sum(1) <= 1 + 1e-9]
        elif t == T.mjGEOM_CYLINDER:
            G = G[(np.hypot(G[:, 0], G[:, 1]) <= s[0] + 1e-9) & (np.abs(G[:, 2]) <= s[1] + 1e-9)]
        elif t == T.mjGEOM_SPHERE:
            G = G[np.linalg.norm(G, axis=1) <= s[0] + 1e-9]
        elif t == T.mjGEOM_CAPSULE:
            G = G[np.hypot(np.hypot(G[:, 0], G[:, 1]), np.maximum(np.abs(G[:, 2]) - s[1], 0)) <= s[0] + 1e-9]
        out.append(d.geom_xpos[g] + G @ d.geom_xmat[g].reshape(3, 3).T)
    return np.vstack(out)


def box_dist(P, rel, p, Rg):
    """Distance of each point P to the nearest of the boxes rel (TCP frame) with the TCP at (p, Rg); 0 inside."""
    D = np.full(len(P), np.inf)
    for c, Rb, h in rel:
        D = np.minimum(D, np.linalg.norm(np.maximum(np.abs((P - p - Rg @ c) @ (Rg @ Rb)) - h, 0), axis=1))
    return D


def fingers_clear(rel, a, Rg, P, obst):
    """The open finger plates (rel: boxes in the TCP frame) stay clear of each (points, clearance) in obst all the
    way down the last 6 cm of the approach a to the TCP pose (P, Rg)."""
    for s in np.linspace(-0.06, 0, 7):
        if any((box_dist(pts, rel, P + s * a, Rg) < clear).any() for pts, clear in obst):
            return False
    return True


FEATURES = ("rim", "turn", "tilt", "approach", "elev", "height", "fob_in", "fob_in_tip", "fob_3mm_tip", "first_hit",
            "first_hit_tip", "under_tips", "ring_clear", "fob_clear_tip")
LOOP_FEATURES = ("loop_size", "perimeter", "curv_radius", "to_attach", "lever", "body_size")


def loop_features(curve, i, fob):
    """--loop: what a pinch at curve sample i means for this object, from perception (each about 0-1): the loop's
    size (largest distance from its centroid) and perimeter, the curve's local radius of curvature there, the arc
    length from the attachment (the sample nearest the body's centroid) as a share of half the perimeter, the
    lever from the pinch to the body's centroid, and the body's extent."""
    seg = np.linalg.norm(np.diff(np.r_[curve, curve[:1]], axis=0), axis=1)
    per = seg.sum()
    a, b, c = curve[i - 1], curve[i], curve[(i + 1) % len(curve)]
    k = 2 * np.linalg.norm(np.cross(b - a, c - b)) / max(np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(c - a), 1e-12)
    F = fob if fob is not None and len(fob) else None
    if F is not None:
        j = int(np.argmin(np.linalg.norm(curve - F.mean(0), axis=1)))
        cum = np.r_[0, np.cumsum(seg)]
        arc = abs(cum[i] - cum[j])
        to_attach = min(arc, per - arc) / per
        lever = np.linalg.norm(curve[i] - F.mean(0))
        body = np.linalg.norm(F.max(0) - F.min(0))
    else:
        to_attach, lever, body = 0.5, 0.0, 0.0
    return np.array([np.linalg.norm(curve - curve.mean(0), axis=1).max() / 0.03, per / 0.15, min(1 / max(k, 1e-6), 0.03) / 0.03,
                     to_attach * 2, min(lever, 0.1) / 0.1, min(body, 0.15) / 0.15])


def grasp_features(rel, a, Rg, top, fob, ring, n, desk_z, rim, turn, tilt):
    """What a candidate looks like from perception alone (FEATURES, each scaled to about 0-1): where on the rim, how
    far turned and tilted, the approach from straight down, the ring's elevation, the pinch height over the desk, and
    how the open plates meet the key's points (fob, from the top camera): inside them at the pinch (all plates,
    the tip boxes), within 3 mm of the tips, how far before the pinch they first touch, how many points lie
    straight under the tips (within 10 mm beyond them, under the plates), the clearance to the rest of the ring
    and the fob's clearance to the tips."""
    tip = [b for b in rel if b[0][2] > -0.02]
    F = fob if fob is not None and len(fob) else np.zeros((0, 3))
    d_all, d_tip = box_dist(F, rel, top, Rg), box_dist(F, tip, top, Rg)
    first = first_tip = 0.0
    for s in np.arange(-0.06, 1e-9, 0.002):
        if not first and (box_dist(F, rel, top + s * a, Rg) <= 0).any():
            first = -s
        if not first_tip and (box_dist(F, tip, top + s * a, Rg) <= 0).any():
            first_tip = -s
    L = (F - top) @ Rg
    under = ((np.abs(L[:, 0]) < 0.012) & (np.abs(np.abs(L[:, 1]) - 0.0125) < 0.0045) & (L[:, 2] > 0.005) & (L[:, 2] < 0.015)).sum()
    lg = lambda k: np.log1p(k) / 5
    return np.array([abs(rim) / 90, turn, abs(tilt) / 90, np.degrees(np.arccos(np.clip(-a[2], -1, 1))) / 90,
                     np.degrees(np.arcsin(min(1.0, abs(n[2])))) / 90, (top[2] - desk_z) / 0.03,
                     lg((d_all <= 0).sum()), lg((d_tip <= 0).sum()), lg((d_tip <= 0.003).sum()), first / 0.06, first_tip / 0.06,
                     lg(under), min(box_dist(ring, rel, top, Rg).min(), 0.01) / 0.01,
                     min(d_tip.min() if len(F) else 0.02, 0.02) / 0.02])


def candidates(arm, c, n, q, desk_z, fob="seen", curve=None):
    """Every pinch candidate for a ring at (c, n). Rim points from the top outwards (RIM); at each, the in-plane
    approach towards the centre with the fingers closing along the axis (the plates parallel to the ring, which
    they clamp flat), then the same turned about the wire's tangent towards the vertical (TURN: the closing axis
    turns with it and stays across the wire); at the top point also the in-plane approach tilted about the axis
    (TILT: for rings whose axis puts the straight pinch at joint 6's limit, seed 200004; most standing rings in
    eval2 were picked so, and 2 of 50 in eval3_stand had no candidate without them); both closing signs (where the
    wrist camera faces). Kept if the open plates stay clear of the rest of the ring (wire radius + 0.5 mm) on the
    way down, IK reaches the pose 6 cm back along the approach and the straight line down, and the fingers end at
    least FLOOR above desk_z (the top pinch point stays FINGER_CLEAR above it). The key's other points (fob: "seen" = fob_points() from the top camera, or
    an array, e.g. fob_points_true()) are not a filter but features (grasp_features): the plates are as wide as the
    ring, a ring leaning on its fob puts the fob right under them (pinch_diag.py, 2026-12-19: 50 of 52 empty closes
    on tilted rings had a finger on the fob), yet a 45 g fob pushed aside is often harmless.
    curve (--loop): the loop's curve samples instead of the ring of radius RING_R at (c, n); the rim points are
    then rim_points() about the side away from the body (up, or for a loop within FLAT_ELEV of level, from the key's
    points to the loop's centre).
    Returns dicts: q_up, down (joint path to the pinch point), rim (deg), turn, tilt (deg), sgn, feat."""
    up = ks.Z - (ks.Z @ n) * n
    if isinstance(fob, str):
        fob = fob_points(c, n, curve)
    if curve is None:
        up /= np.linalg.norm(up)
        lat = np.cross(n, up)
        ring = ring_points(c, n)
        rims = [(round(float(np.degrees(th))), c + ks.RING_R * (np.cos(th) * up + np.sin(th) * lat), np.cos(th) * up + np.sin(th) * lat)
                for th in RIM]
    else:
        ring = curve
        away = up / np.linalg.norm(up) if np.degrees(np.arcsin(min(1.0, abs(n[2])))) < FLAT_ELEV else None
        if away is None and fob is not None and len(fob):
            away = curve.mean(0) - fob.mean(0)
            away -= (away @ n) * n
            away = away / np.linalg.norm(away) if np.linalg.norm(away) > 1e-6 else None
        rims = [(round(a), p.copy(), r) for a, p, r in rim_points(curve, n, away)]
        idx = [int(np.argmin(np.linalg.norm(curve - p, axis=1))) for _, p, _ in rims]
    p0, R0 = arm.tcp()
    rel = [(R0.T @ (bc - p0), R0.T @ Rb, h) for bc, Rb, h in arm.boxes(None, arm.finger_geoms)]
    shut = (arm.d.qpos[6] - arm.d.qpos[7]) / 2 - W["aperture"]   # the plates as they come down (W["aperture"])
    rel = [(bc - [0, np.sign(bc[1]) * shut, 0], Rb, h) for bc, Rb, h in rel]
    rng = np.random.default_rng(0)
    seeds = [q, arm.home] + [rng.uniform(arm.lo, arm.hi) for _ in range(10)]
    out = []
    for k, (rim, top, r) in enumerate(rims):
        if k == 0:
            top[2] = max(top[2], desk_z + FINGER_CLEAR)
        t = np.cross(n, r)                                       # the wire's tangent there
        a0 = -r
        a1 = -ks.Z + (ks.Z @ t) * t                              # straight down, less its part along t
        a1 /= np.linalg.norm(a1)
        beta = float(np.arctan2(np.cross(a0, a1) @ t, a0 @ a1))
        ways = [(f, 0, _turn(a0, t, f * beta), _turn(n, t, f * beta)) for f in (TURN if abs(beta) > np.radians(10) else (0,))]
        ways += [(0, tl, _turn(a0, n, np.radians(tl)), n) for tl in (TILT if k == 0 else ())]
        for f, tl, a, close in ways:
            above = top - 0.06 * a
            for sgn in (1, -1):
                Rg = hang.frame(a, sgn * close)
                if not fingers_clear(rel, a, Rg, top, [(ring, RING_WIRE + 0.0005)]):
                    continue
                for s in seeds:
                    q_up, ok = arm.ik(above, Rg, s, 1000, check=False)
                    if ok:
                        break
                else:
                    continue
                try:
                    down = arm.line(above, Rg, top, Rg, q_up)
                except AssertionError:
                    continue
                if arm.finger_floor(down[-1]) < desk_z + FLOOR:
                    continue
                out.append(dict(q_up=q_up, down=down, rim=rim, turn=round(f, 2), tilt=tl, sgn=sgn,
                                feat=grasp_features(rel, a, Rg, top, fob, ring, n, desk_z, rim, f, tl),
                                loop_feat=loop_features(curve, idx[k], fob) if curve is not None else None))
    return out


def score_input(x, n=None):
    """The scorer's input for a candidate: its features and how crowded its arm path is (log, scaled), then its
    loop features when it has them (--loop) and the scorer takes them (n: its input size)."""
    base = np.r_[x["feat"], np.log1p(x["near"] if isinstance(x["near"], int) else len(x["near"])) / 5]
    if x.get("loop_feat") is not None and (n is None or n > len(base)):
        return np.r_[base, x["loop_feat"]]
    return base


def choose(arm, c, n, q, desk_z, fob="seen", curve=None):
    """The candidate to run (candidates()). With the grasp scorer (W["scorer"], grasp_score.py): the one it rates
    most likely to end held with nothing but the key and desk touched, the arm path's crowding (what it passes
    within CLEAR of, from the depth map) among its inputs. Without: the first in candidates() order whose path is
    uncrowded, else the least crowded. Returns (q_up, down) or None; sets arm.plan_near, arm.candidate (index in
    candidates()), arm.rim_turn (rim deg, turn fraction, tilt deg), arm.score."""
    path = lambda x: np.r_[[q + s * (x["q_up"] - q) for s in np.linspace(0, 1, 21)], x["down"]]
    arm.plan_near, arm.candidate, arm.rim_turn, arm.score = set(), -1, None, None
    cs = candidates(arm, c, n, q, desk_z, fob, curve)
    if not cs:
        return None
    if W.get("scorer") is not None:
        for x in cs:
            x["near"] = arm.near(path(x))
        p = W["scorer"].predict_proba(np.array([score_input(x, W["scorer"].n_features_in_) for x in cs]))[:, 1]
        i = int(np.argmax(p))
        arm.score = float(p[i])
    else:
        i = None
        for j, x in enumerate(cs):
            x["near"] = arm.near(path(x))
            if not x["near"]:
                i = j
                break
        if i is None:
            i = min(range(len(cs)), key=lambda j: (len(cs[j]["near"]), j))
    x = cs[i]
    arm.plan_near, arm.candidate, arm.rim_turn = x["near"], i, (x["rim"], x["turn"], x["tilt"])
    return x["q_up"], x["down"]


def grasps(arm, c, n, q, desk_z, fob="seen"):
    """candidates() in their order as (q_up, down), for the diagnostic scripts; arm.rim_turn: the last one's."""
    for x in candidates(arm, c, n, q, desk_z, fob):
        arm.rim_turn = (x["rim"], x["turn"], x["tilt"])
        yield x["q_up"], x["down"]


def pick(arm, c, n, q, desk_z, fob="seen", curve=None):
    """choose(), then down, close, lift back up the descent, hold."""
    plan = choose(arm, c, n, q, desk_z, fob, curve)
    if plan is None:
        return False
    execute(arm, q, *plan)
    return True


def execute(arm, q, q_up, down, hold_s=2.0):
    """From q: to q_up, down to the pinch point, close, lift back up the descent, hold."""
    arm.phase = "approach"
    q = arm.move(np.array([q, q_up]), 2.5, W["aperture"])
    arm.phase = "descend"
    q = arm.move(down, 1.2, W["aperture"])
    arm.phase = "close"
    arm.hold(q, 0.6, W["aperture"], GRIP)
    arm.hold(q, 0.4, GRIP)
    arm.phase = "lift"
    q = arm.move(down[::-1], 1.5, GRIP)
    arm.phase = "hold"
    arm.hold(q, hold_s, GRIP)
    return q


def held(m, d, arm, z0, top=False):
    """The ring rose 40 mm or more and is still in the jaws: the TCP within 6 mm of its wire, wherever on the rim
    it was pinched (top=True: the old rule, its top wire within 8 mm of the TCP, which fails rim pinches that
    hold)."""
    c, n = ring_frame(m, d)
    p, _ = arm.tcp()
    if top:
        return bool(c[2] > z0 + 0.04 and np.linalg.norm(ks.landmarks(c, n)[0] - p) < 0.008)
    return bool(c[2] > z0 + 0.04 and wire_dist(m, d, p) < 0.006)


def perceive(seed, calib, log=False):
    """Scene `seed`, then steps 1-3 up to the ring fit, the arm left at the last look pose. Returns the episode's
    record so far and (ring centre, axis, coarse key centroid, desk height, joint config, episode logger), or
    None in their place when the scene is rejected or the looks are out of reach."""
    views, m, d, arm, base = W["views"], W["m"], W["d"], W["arm"], W["base"]
    rng = np.random.default_rng(seed)
    wide = W["place"] == "wide"
    if not ks.random_scene(m, d, rng, place=W["place"], ring=W["ring"], physics=W["physics"]):
        return {"seed": seed, "rejected": True}, None
    arm.reset_counts()
    logger = None
    if log:
        from episode_log import EpisodeLog
        logger = EpisodeLog(views, m, W["log_dir"] / f"key_pick_{W['place']}_{seed}.h5",
                            {"seed": seed, "task": "pick up the car key by its ring", "calib_error": calib, "place": W["place"]})
    arm.logger = logger
    return locate(seed, rng, calib)


def locate(seed, rng, calib):
    """Steps 1-3 from the current state: coarse key, looks, ring fit (perceive() after its scene; also a retry
    after a failed pick). Same returns as perceive()."""
    views, m, d, arm, base = W["views"], W["m"], W["d"], W["arm"], W["base"]
    wide = W["place"] == "wide"
    arm.occ = W["occ"] = W["key_pts"] = None
    desk_z, sam_score = None, None
    if W["sam"]:                                                 # step 1 from the top camera alone: no scene truth
        rgb, depth, _ = views.render(d, "top")
        cam_top = ks.camera(m, d, "top")
        if calib:                                                # the top camera's own calibration error
            if W.get("top_err_seed") != seed:
                W["top_err"], W["top_err_seed"] = (ks.rot(rng, 0.2), rng.normal(0, 0.001, 3)), seed
            cam_top = (cam_top[0], cam_top[1] @ W["top_err"][0], cam_top[2] + W["top_err"][1])
        k = pc.key_from_top(W["sam"], rgb, depth, cam_top, region=lambda xy: 0.2 < np.linalg.norm(xy - base[:2]) < 0.45,
                            text=KEY_TEXT, threshold=KEY_TH)
        if k is None:
            return {"seed": seed, "rejected": False, "not_found": True}, None
        c0, sam_score = k["c"], k["score"]
        W["key"] = k                                             # for a re-stage (key_restage.py)
        excl = cv2.dilate(k["mask"].astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        desk_z, _, _ = pc.desk_plane(cam_top, depth, excl, c0)
        W["occ"] = pc.Occupancy(cam_top, depth, desk_z, excl, arm.boxes())
        W["key_pts"] = key_points(cam_top, depth, k["mask"], desk_z)
        arm.occ = W["occ"]
    else:
        c0 = ks.coarse_key(m, d, views, rng)                     # step 1 (GT mask stand-in for SAM3)

    def plan_looks(options):
        for dist, elev in options:
            poses = ks.look_poses(c0, base, BASELINE, dist=dist, elev=np.radians(elev))
            looks = ks.solve_look(arm, poses, W["seeds"] + [arm.home])
            if looks is not None and not arm.near(np.r_[[d.qpos[:6]], looks]):
                return (dist, elev), looks
        return None, None
    if wide:                                                     # the first of LOOKS in reach
        look_elev, looks = plan_looks(LOOKS)
        if looks is None:
            return {"seed": seed, "rejected": False, "look_unreachable": True}, None
    else:
        look_elev, looks = (0.15, 45), []
        for (p, R), seed_q in zip(ks.look_poses(c0, base, BASELINE), W["seeds"]):
            q_look, ok = arm.ik(p, R, seed_q, 1000, check=False)
            if not ok:
                return {"seed": seed, "rejected": False, "look_unreachable": True}, None
            looks.append(q_look)
    if desk_z is None:
        desk_z = ks.desk_height(m, d, views, c0)
    if "cam_err" not in W or W.get("cam_err_seed") != seed:     # hand-eye error, fixed for the episode
        W["cam_err"], W["cam_err_seed"] = (ks.rot(rng, 0.3), rng.normal(0, 0.001, 3), 1 + rng.normal(0, 0.005)), seed
    dR, dt, f = W["cam_err"]
    obs, truth, vis_p, q = [], [], [], d.qpos[:6].copy()
    W["curve"] = None

    def observe(looks, q):
        for q_look in looks:
            arm.phase = "look"
            q = arm.move(np.array([q, q_look]), 2.0, hang.OPEN)
            arm.hold(q, 0.3, hang.OPEN)
            rgb, _, _ = views.render(d, "wrist")
            K, Rc, t = cam = ks.camera(m, d, "wrist")
            truth.append(ks.project(cam, ks.landmarks(*ring_frame(m, d)))[0])
            if calib:
                K, Rc, t = K * np.r_[f, f, 1, 1], Rc @ dR, t + Rc @ dt
            if W["loop"]:                                        # the wire's pixels, whatever the loop's shape
                inst = W["sam"](rgb, LOOP_TEXT, threshold=LOOP_TH)
                v, u = np.nonzero(inst[0][0]) if inst else (np.zeros(0, int), np.zeros(0, int))
                obs.append(((K, Rc, t), np.c_[u, v][np.random.default_rng(0).permutation(len(u))[:400]].astype(float)))
                vis_p.append(float(len(u) > 0))
                continue
            uv, vis = predict((K, Rc, t), rgb, c0)
            vis_p.append(vis)
            obs.append(((K, Rc, t), uv, np.where(vis > 0.5, 1.0, 0.2)))
        return q
    def fit():
        if not W["loop"]:
            return ks.fit_ring(obs)
        seen = [o for o in obs if len(o[1]) >= 5]
        if len(seen) < 2:
            return c0, np.array([0, 0, 1.0]), np.inf
        F = lf.fit_loop(seen, c0)
        W["curve"] = F["P"]
        return F["c"], F["n"], F["rms_px"]
    q = observe(looks, q)
    ce, ne, rms = fit()
    relook = None
    if wide and rms > (LOOP_RELOOK_PX if W["loop"] else RELOOK_PX):   # unsure: two more views from higher up, fit all
        relook, more = plan_looks([o for o in LOOKS if o[0] <= look_elev[0] and o[1] > look_elev[1]])
        if more is not None:
            q = observe(more, q)
            ce, ne, rms = fit()
    c, n = ring_frame(m, d)
    L = ks.landmarks(c, n)
    r = c[:2] - base[:2]
    elev_fit = float(np.degrees(np.arcsin(min(1.0, abs(ne[2])))))
    vis_mean = float(np.mean(vis_p))
    out = {"seed": seed, "rejected": False, "look_elev": look_elev, "truth_free": W["sam"] is not None, "sam_score": sam_score,
           "ring_state": ks.ring_state(m, d), "elev_true": float(np.degrees(np.arcsin(min(1.0, abs(n[2]))))),
           "elev_fit": elev_fit, "vis_mean": vis_mean, "restage": bool(not W["loop"] and (elev_fit > FLAT_ELEV or vis_mean < 0.5)),
           "fob_mass_g": float(m.body_mass[m.body("car_key").id] * 1e3), "relook_elev": relook, "key_xy": d.xpos[m.body("car_key").id][:2].tolist(),
           "key_dist": float(np.linalg.norm(r)),                 # ring axis to the line of sight, 0 = face-on, 90 = edge-on
           "axis_to_sight_deg": float(np.degrees(np.arccos(min(1.0, abs(n[:2] @ r) / np.linalg.norm(n[:2]) / np.linalg.norm(r))))),
           "ring_behind_fob": bool((c - d.xipos[m.body("car_key").id])[:2] @ r > 0), "top_err_mm": float(np.linalg.norm(ks.landmarks(ce, ne)[0] - L[0]) * 1e3),
           "centre_err_mm": float(np.linalg.norm(ce - c) * 1e3), "axis_err_deg": float(ks.axis_error(ne, n)), "rms_px": rms,
           "desk_z_mm": desk_z * 1e3, "coarse_to_fob_com_mm": float(np.linalg.norm(c0 - d.xipos[m.body("car_key").id]) * 1e3),
           "px_err": [np.linalg.norm(o[1] - np.r_[tv[:2], tv[[3, 2]] if np.linalg.norm(o[1][2:] - tv[[3, 2]]).sum() <
                                                  np.linalg.norm(o[1][2:] - tv[2:]).sum() else tv[2:]], axis=1).tolist()
                      for o, tv in zip(obs, truth)] if not W["loop"] else []}
    if W["curve"] is not None:                                   # the fitted loop against the true one
        Pt = loop_points(m, d)[0]
        err, worst = lf.curve_error(W["curve"], Pt)
        per = lambda P: float(np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1).sum())
        out.update(curve_err_mm=err * 1e3, curve_worst_mm=worst * 1e3, perimeter_ratio=per(W["curve"]) / per(Pt),
                   views_seen=int(sum(vis_p)))
    return out, (ce, ne, c0, desk_z, q, arm.logger)


def episode(args):
    seed, calib, log = args
    m, d, arm = W["m"], W["d"], W["arm"]
    out, est = perceive(seed, calib, log)
    if est is None:
        return out
    ce, ne, c0, desk_z, q, logger = est
    c, n = ring_frame(m, d)
    rms = out["rms_px"]
    curve = W.get("curve")
    state = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    for name, (cc, nn) in (("perceived", (ce, ne)), ("privileged", (c, n))):
        mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        arm.reset_counts()
        arm.plan_near, arm.candidate, arm.rim_turn = set(), -1, None
        arm.logger = logger if name == "perceived" else None
        abstain = name == "perceived" and (rms > (LOOP_ABSTAIN_PX if W["loop"] else ABSTAIN_PX) or out["restage"])
        reach = np.linalg.norm(curve - ce, axis=1).max() if curve is not None else ks.RING_R
        arm.occ = W["occ"].without(ce, reach + 0.008) if name == "perceived" and W["occ"] is not None else None
        cv = (curve if name == "perceived" else loop_points(m, d)[0]) if W["loop"] else None
        ok = False if abstain else pick(arm, cc, nn, q, desk_z if name == "perceived" else -1.0,
                                        "seen" if name == "perceived" else fob_points_true(m, d), cv)
        out[name] = {"success": ok and held(m, d, arm, c[2]), "success_top": ok and held(m, d, arm, c[2], top=True), "planned": ok, "abstain": abstain, "finger_desk_steps": arm.finger_desk,
                     "robot_hit": sorted(arm.robot_hit), "key_touched": sorted(arm.touched - arm.robot_hit - {"desk_top"}),
                     "crowded": sorted(arm.plan_near), "candidate": arm.candidate, "rim_turn": arm.rim_turn}
        if logger and name == "perceived":
            logger.close({"success": out[name]["success"], "ring_fit": {"c": ce.tolist(), "n": ne.tolist(), "rms_px": rms}})
            arm.logger = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--log", type=int, default=0, help="log the first N perceived episodes")
    ap.add_argument("--model", default="data/key_kp/model.pt")
    ap.add_argument("--place", default="near", choices=["near", "wide"])
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--out", default=None, help="results JSON (default data/key_kp/pick_eval_<place>_<exact|calib>.json)")
    ap.add_argument("--ring", default="stand", choices=["stand", "drop"])
    ap.add_argument("--physics", action="store_true", help="draw the fob mass and slot friction per scene")
    ap.add_argument("--truth-free", action="store_true", help="SAM3 coarse key, depth desk plane and depth clearance")
    ap.add_argument("--scorer", default=None, help="grasp scorer (grasp_score.py): candidates best first")
    ap.add_argument("--aperture", type=float, default=None, help="finger travel each side on the way down (m; default hang.OPEN, 0.010)")
    ap.add_argument("--variant", default=None, choices=list(loop_objects.VARIANTS), help="another loop object (loop_objects.py)")
    ap.add_argument("--loop", action="store_true", help="any loop: SAM3 'loop' masks + shape-free curve fit (loop_fit.py) "
                    "and pinch points along the curve, instead of the ring landmarks and RING_R (needs --truth-free)")
    args = ap.parse_args()
    if args.loop and not args.truth_free:
        raise SystemExit("--loop needs --truth-free (SAM3)")
    if args.variant:
        os.environ["LOOP_VARIANT"] = args.variant                # read by key_skill.load() in every worker
    log_dir = ks.ROOT / "data/episodes"
    log_dir.mkdir(parents=True, exist_ok=True)
    sam = None
    if args.truth_free:                                          # one SAM3 on the GPU serves every worker
        import multiprocessing as mp
        sam = (f"/tmp/sam3_{os.getpid()}.sock", b"key-skill")
        ready = mp.Event()
        mp.Process(target=pc.serve_sam3, args=(*sam, ready), daemon=True).start()
        if not ready.wait(600):
            raise SystemExit("SAM3 server did not start")
    with Pool(args.workers, initializer=init, initargs=(str(ks.ROOT / args.model), log_dir, args.place, args.ring,
                                                        args.physics, sam, args.scorer and str(ks.ROOT / args.scorer),
                                                        args.aperture, args.loop)) as pool:
        res = pool.map(episode, [(s, args.calib, s < args.seed0 + args.log) for s in range(args.seed0, args.seed0 + args.scenes)], chunksize=2)
    tag = "calib" if args.calib else "exact"
    out = ks.ROOT / (args.out or f"data/key_kp/pick_eval_{args.place}_{tag}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"model {args.model}, place {args.place}, {tag} calibration, results {out}")
    ok = [r for r in res if not r["rejected"] and not r.get("look_unreachable") and not r.get("not_found")]
    print(f"scenes {len(res)}: rejected {sum(r['rejected'] for r in res)}, key not found {sum(bool(r.get('not_found')) for r in res)}, "
          f"look unreachable {sum(bool(r.get('look_unreachable')) for r in res)}, run {len(ok)}")
    if ok and "ring_state" in ok[0]:
        for st in ("stand", "tilt", "flat"):
            g = [r for r in ok if r["ring_state"] == st]
            if g:
                print(f"  ring {st}: {len(g)} scenes; re-stage asked {sum(r['restage'] for r in g)}; perceived success "
                      f"{sum(r['perceived']['success'] for r in g)}, privileged {sum(r['privileged']['success'] for r in g)}")
    if not ok:
        return
    for k in ("coarse_to_fob_com_mm", "desk_z_mm", "top_err_mm", "centre_err_mm", "axis_err_deg", "rms_px", "curve_err_mm", "perimeter_ratio"):
        v = np.array([r[k] for r in ok if k in r])
        if not len(v):
            continue
        print(f"  {k}: median {np.median(v):.2f}, P95 {np.percentile(v, 95):.2f}, max {v.max():.2f}")
    px = np.array([v for r in ok for v in r["px_err"]])
    if len(px):
        print(f"  landmark px error, all views (top, bottom, lateral pair matched): median {np.median(px, 0).round(2).tolist()}, "
              f"P95 {np.percentile(px, 95, 0).round(2).tolist()}")
    if any(r.get("relook_elev") for r in ok):
        print(f"  re-looked {sum(bool(r['relook_elev']) for r in ok)}/{len(ok)}")
    for name in ("privileged", "perceived"):
        s = [r[name] for r in ok]
        print(f"  {name}: success {sum(x['success'] for x in s)}/{len(s)}, abstain {sum(x['abstain'] for x in s)}, "
              f"plan failed {sum(not x['planned'] and not x['abstain'] for x in s)}, finger-desk contact episodes {sum(x['finger_desk_steps'] > 0 for x in s)}, "
              f"crowded plans {sum(bool(x['crowded']) for x in s)}, "
              f"robot hit {sum(bool(x['robot_hit']) for x in s)} episodes {sorted({t for x in s for t in x['robot_hit']})}, "
              f"key touched {sorted({t for x in s for t in x['key_touched']})}")


if __name__ == "__main__":
    main()
