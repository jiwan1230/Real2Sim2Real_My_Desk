"""The loop in the hand re-measured at the hook from the top camera, without simulator truth. The robot already has
the loop's curve in the TCP frame (the pick's wrist looks, loop_fit.py); on the way the wire turns in the pads
(box_heavy: 15-70 deg, loop_hang_eval 4.28) but does not bend. So the curve is moved rigidly about the pinch
until its projection lies on SAM3's "loop" mask in one top image taken where the carry ends: a turn about the
fingers' closing axis (the TCP frame's y) is free, tilts off it and a shift are held near zero.

At the hook the top camera sees the loop nearly face-on about 0.5 m away (0.55 mm per px, 150-430 px of wire);
the wrist camera sees it edge-on 0.12 m away, inside the D435's minimum depth range, so it is not used here.

    est = measure(sam, rgb, cam, p, R, P0, body0)   # rgb, cam: the top camera (ks.camera, its own calibration);
    est["P"], est["body"]                           # p, R: the TCP from the joints (FK); P0, body0 and the
                                                    # result in the TCP frame, as loop_hang takes them
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import loop_fit as lf

CROP, UP = 256, 4                         # top-image crop around where the loop should be (px), upscaled for SAM3
TEXT, TH = "loop", 0.1                    # key_pick_eval's LOOP_TEXT, LOOP_TH
NEAR_PX = 60                              # a mask's centroid this close to the prior's projection (full-image px)
MAX_PTS = 400
TILT_SD, SHIFT_SD = np.radians(10), 0.003   # the prior on the tilts off the closing axis and on the shift
WIRE_SD = np.radians(30)                  # FREE "pinch": the prior on the roll about the wire at the pinch
PRIOR_W = 0.5
PINCH = 0.003                             # the curve passes this close to the TCP (between the pads)
TURNS = np.radians([-90, -60, -30, 0, 30, 60, 90])   # starts for the turn about the closing axis
ROLLS = np.radians([-40, 0, 40])                      # FREE "pinch": starts for the roll about the wire
FREE = "closing"                          # the free turn: about the closing axis only, or also the wire ("pinch")
GAIN_PX = 3.0                             # use the fit only when it beats the prior's RMS by this much (truth masks on
                                          # held states, top camera 0.2 deg / 1 mm off: an unturned prior improves by
                                          # 0.7-2.7 px and the fit is not always closer; turned 30-60 deg, 3.7 px or more)
Y = np.array([0, 1.0, 0])


def move(x, P):
    """x = rotation vector (about the TCP) and shift, applied to points P in the TCP frame."""
    return P @ Rotation.from_rotvec(x[:3]).as_matrix().T + x[3:]


def wire_pixels(sam, rgb, uv0, text=TEXT, th=TH):
    """SAM3 on a CROP x CROP crop around uv0 (the prior curve's projected centroid), upscaled UP times: the
    best-scoring instance whose centroid is within NEAR_PX of uv0, as full-image pixels (at most MAX_PTS), and its
    score. None if there is none."""
    h, w = rgb.shape[:2]
    x0 = int(np.clip(round(uv0[0] - CROP / 2), 0, w - CROP))
    y0 = int(np.clip(round(uv0[1] - CROP / 2), 0, h - CROP))
    crop = cv2.resize(rgb[y0:y0 + CROP, x0:x0 + CROP], None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    best = None
    for mask, score, _ in sam(np.ascontiguousarray(crop), text, th):
        v, u = np.nonzero(mask)
        if not len(u):
            continue
        Q = np.c_[(u + 0.5) / UP - 0.5 + x0, (v + 0.5) / UP - 0.5 + y0]
        if np.linalg.norm(Q.mean(0) - uv0) < NEAR_PX and (best is None or score > best[1]):
            best = (Q, score)
    if best is None:
        return None
    Q = best[0][np.random.default_rng(0).permutation(len(best[0]))[:MAX_PTS]]
    return Q, best[1]


def axes(P0, free=FREE):
    """The rotation axes the prior is written in (rows) and its SD on each: the closing axis (free), then for
    "closing" two tilts off it, for "pinch" the wire's direction at the pinch made normal to the closing axis
    (WIRE_SD) and the axis normal to both, out of the pads' plane (TILT_SD)."""
    if free == "closing":
        return np.array([Y, [1.0, 0, 0], [0, 0, 1.0]]), np.array([np.inf, TILT_SD, TILT_SD])
    w = wire_axis(P0)
    w = w - (w @ Y) * Y
    w /= np.linalg.norm(w)
    return np.array([Y, w, np.cross(Y, w)]), np.array([np.inf, WIRE_SD, TILT_SD])


def _residuals(x, P0, p, R, cam, Q, E, sd):
    Ph = move(x, P0)
    uv = lf.project(cam, p + Ph @ R.T)
    D = np.linalg.norm(uv[:, None] - Q[None], axis=2)
    return np.r_[lf.huber(np.minimum(D.min(1), lf.CAP_PX)) / np.sqrt(len(uv)),   # the curve on the wire (hidden arcs capped)
                 lf.huber(D.min(0)) / np.sqrt(len(Q)),                            # every wire pixel on the curve
                 PRIOR_W * np.r_[(E[1:] @ x[:3]) / sd[1:], x[3:] / SHIFT_SD],
                 max(0.0, np.linalg.norm(Ph, axis=1).min() - PINCH) / 0.001]


def fit(cam, p, R, P0, Q, free=FREE):
    """The rigid move about the pinch (x) that best puts P0's projection on the wire pixels Q, from TURNS (and
    ROLLS for "pinch")."""
    E, sd = axes(P0, free)
    best = None
    for a in TURNS:
        for b in (ROLLS if free == "pinch" else [0.0]):
            sol = least_squares(_residuals, np.r_[a * E[0] + b * E[1], 0, 0, 0], args=(P0, p, R, cam, Q, E, sd),
                                x_scale="jac", max_nfev=200)
            if best is None or sol.cost < best.cost:
                best = sol
    Ph = move(best.x, P0)
    d = np.linalg.norm(lf.project(cam, p + Ph @ R.T)[:, None] - Q[None], axis=2).min(0)
    return best.x, float(np.sqrt(np.mean(d ** 2)))


def rms_px(cam, p, R, P, Q):
    """Wire pixels Q to the projection of P (TCP frame), RMS px."""
    return float(np.sqrt(np.mean(np.linalg.norm(lf.project(cam, p + P @ R.T)[:, None] - Q[None], axis=2).min(0) ** 2)))


def measure(sam, rgb, cam, p, R, P0, body0, text=TEXT, gain_px=GAIN_PX, free=FREE):
    """The loop (P) and the body's centre (body) in the TCP frame, re-measured from one top image: the fitted move
    when it explains the wire pixels at least gain_px better (RMS) than the prior, else the prior unchanged
    (used False). Also the move (x, turn_deg about the closing axis, tilt_deg off it, shift_mm), the fitted
    curve (P_fit), the wire pixels (Q), both RMS, the mask's score and pixel count. None when SAM3 finds no loop near where the prior
    puts it."""
    uv0 = lf.project(cam, p + P0.mean(0) @ R.T)[0]
    found = wire_pixels(sam, rgb, uv0, text)
    if found is None:
        return None
    Q, score = found
    x, rms = fit(cam, p, R, P0, Q, free)
    rms0 = rms_px(cam, p, R, P0, Q)
    rot = Rotation.from_rotvec(x[:3]).as_matrix()
    used = rms0 - rms >= gain_px
    P_fit, body_fit = move(x, P0), rot @ body0 + x[3:]
    return dict(P=P_fit if used else P0, body=body_fit if used else body0, used=bool(used), P_fit=P_fit, x=x, Q=Q,
                rms_px=round(rms, 2), rms_prior_px=round(rms0, 2), score=round(float(score), 3), n_px=len(Q),
                turn_deg=round(float(np.degrees(x[:3] @ Y)), 1),
                tilt_deg=round(float(np.degrees(np.linalg.norm(x[:3] - (x[:3] @ Y) * Y))), 1),
                shift_mm=round(float(np.linalg.norm(x[3:]) * 1e3), 2))


GRIPPER = 0.13, 0.04                      # the hand behind the TCP as the robot models it for the look: a rod
                                          # back to link6 (m) and its radius (m)


def visible(P, p, R, c):
    """The fraction of the loop's points P (TCP frame) the hand (GRIPPER, TCP pose p, R) does not hide from a
    camera at c: from the robot's own model, no image."""
    X = p + P @ R.T
    G = p - np.outer(np.linspace(0, GRIPPER[0], 14), R[:, 2])
    v = X - c
    s = np.clip(((G - c) @ v.T) / (v * v).sum(1), 0, 1)          # each hand point's place along each ray
    near = np.linalg.norm(c + s[..., None] * v[None] - G[:, None], axis=2) < GRIPPER[1]
    hidden = (near & (s < 0.97)).any(0)
    return float(1 - hidden.mean())


def look_poses(P, p, R, c, spins=12, tilts=(0, 25, 45), min_visible=0.7):
    """Hand orientations that show the loop P (TCP frame) to a camera at c from the TCP position p: the loop's
    normal turned onto the camera ray (either sign), each turned about that ray by spins steps, then tilted
    off it by tilts (deg, four ways). [(R_look, visible fraction, tilt, angle from R in deg)] with at least
    min_visible of the loop in the hand's own view, the least tilt first, then the least turn."""
    from loop_hang import loop_geometry
    from piper_hang_demo import spin
    o, k, _ = loop_geometry(P)
    n = c - (p + R @ o)
    n /= np.linalg.norm(n)
    e1 = np.cross(n, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    out = []
    for sgn in (1, -1):
        a = R @ (sgn * k)
        ax = np.cross(a, n)
        ang = np.arctan2(np.linalg.norm(ax), a @ n)
        Ra = spin(ax / np.linalg.norm(ax), ang) @ R if np.linalg.norm(ax) > 1e-9 else R
        for phi in np.linspace(0, 2 * np.pi, spins, endpoint=False):
            for t in tilts:
                for e in ([e1, -e1, e2, -e2] if t else [e1]):
                    Rl = spin(e, np.radians(t)) @ spin(n, phi) @ Ra
                    vis = visible(P, p, Rl, c)
                    if vis >= min_visible:
                        out.append((Rl, vis, t, np.degrees(Rotation.from_matrix(Rl @ R.T).magnitude())))
    return sorted(out, key=lambda t: (t[2], t[3]))


def wire_axis(P):
    """The wire's direction where it passes the pinch (the TCP, the frame's origin): the tangent of the curve
    segment nearest the origin."""
    Q = np.r_[P, P[:1]]
    a, b = Q[:-1], Q[1:]
    ab = b - a
    t = np.clip(-(a * ab).sum(1) / (ab ** 2).sum(1), 0, 1)
    i = int(np.argmin(np.linalg.norm(a + t[:, None] * ab, axis=1)))
    return ab[i] / np.linalg.norm(ab[i])


def turn_axis(P0, P1):
    """The rotation about the TCP that best takes the same curve samples P0 to P1 (Kabsch): its angle (deg), and
    how far its axis is from the wire's direction at the pinch and from the closing axis (deg). Diagnostic."""
    U, _, Vt = np.linalg.svd(P0.T @ P1)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    rv = Rotation.from_matrix((U @ D @ Vt).T).as_rotvec()
    ang = np.linalg.norm(rv)
    if ang < 1e-6:
        return dict(deg=0.0)
    ax = rv / ang
    off = lambda v: round(float(np.degrees(np.arccos(min(1.0, abs(ax @ v))))), 1)
    return dict(deg=round(float(np.degrees(ang)), 1), from_wire_deg=off(wire_axis(P0)), from_closing_deg=off(Y))


def inhand_error(P, P_true):
    """How far a loop in the TCP frame is from the true one: mean curve distance (mm), centroid distance (mm),
    normal angle (deg)."""
    from loop_hang import loop_geometry
    err, _ = lf.curve_error(P, P_true)
    t, k, _ = loop_geometry(P)
    t1, k1, _ = loop_geometry(P_true)
    return dict(curve_mm=round(err * 1e3, 2), centre_mm=round(float(np.linalg.norm(t - t1)) * 1e3, 2),
                normal_deg=round(float(np.degrees(np.arccos(min(1.0, abs(k @ k1))))), 1))
