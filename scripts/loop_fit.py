"""A loop of unknown shape and size from several views: a planar closed curve fitted to 2-D wire points (whatever
found them: SAM3 masks, a centreline net, or the truth for testing). Nothing about the object is assumed: no
radius, no keypoints, no name.

Curve: centre c, unit normal n, and the radius about c as a Fourier series in the plane's angle,
r(th) = a0 + sum_{k=2..K} (a_k cos k th + b_k sin k th) (k = 1 only moves the centre, which c already does).
Fit: in every view, the projected curve against the wire points both ways (each curve sample to its nearest
wire point, capped at CAP_PX for arcs the view does not see; each wire point to its nearest curve sample), Huber
in pixels, so neither a shrunken curve on one arc nor a curve through stray points fits.

    loop = fit_loop([(cam, pts2d), ...], c0)   # cam = (K, R, t) as key_skill.camera
    loop["P"]  # 3-D curve samples, also "c", "n", "coef", "rms_px"
"""
import numpy as np
from scipy.optimize import least_squares

ORDER = 4
M = 96                                          # curve samples
SMOOTH = 0.3
HUBER_PX = 2.0
CAP_PX = 4.0                                    # curve samples farther than this from any wire point are not pulled:
                                                # a hidden arc stays where the rest of the shape puts it (25 % hidden
                                                # per view, loop_fit_test: 1.2-2.3 mm mean error uncapped, 0.2-0.6 capped)
TH = np.linspace(0, 2 * np.pi, M, endpoint=False)


def project(cam, P):
    K, R, t = cam
    p = (np.atleast_2d(P) - t) @ R
    return np.c_[K[0] * p[:, 0] / p[:, 2] + K[2], K[1] * p[:, 1] / p[:, 2] + K[3]]


def basis(n):
    a = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(a, n)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def unpack(x):
    c, (th, ph) = x[:3], x[3:5]
    n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    return c, n, x[5:]


def radius(coef, th=TH):
    r = np.full_like(th, coef[0])
    for i, k in enumerate(range(2, (len(coef) - 1) // 2 + 2)):
        r += coef[1 + 2 * i] * np.cos(k * th) + coef[2 + 2 * i] * np.sin(k * th)
    return r


def curve(x, th=TH):
    c, n, coef = unpack(x)
    e1, e2 = basis(n)
    r = radius(coef, th)
    return c + r[:, None] * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)


def huber(r, delta=HUBER_PX):
    """Residuals (px) whose squares are the Huber loss: robust in pixels, before any per-view weighting (Astra r5:
    least_squares' own loss came after dividing by sqrt(N), a 2 px threshold acting at about 40 px)."""
    a = np.abs(r)
    return np.where(a <= delta, r, np.sign(r) * np.sqrt(np.maximum(2 * delta * a - delta ** 2, 0)))


def _residuals(x, views, scale, smooth=0.0):
    P = curve(x)
    out = []
    for cam, Q, w in views:
        p = project(cam, P)
        D = np.linalg.norm(p[:, None] - Q[None], axis=2)        # curve samples x wire points
        out += [huber(np.minimum(D.min(1), CAP_PX)) * np.sqrt(w / len(p)), huber(D.min(0)) * np.sqrt(w / len(Q))]
    coef = unpack(x)[2]
    out.append(np.minimum(radius(coef), 0) * scale)              # no negative radius
    out.append(smooth * 1e3 * coef[1:] * np.repeat(np.arange(2, ORDER + 1), 2)[:len(coef) - 1])   # px per mm, more for
    return np.concatenate(out)                                   # higher orders: a hidden arc stays plain


def fit_loop(views, c0, r0=0.012, order=ORDER, n_starts=6, smooth=SMOOTH):
    """views: [(cam, wire points px (N x 2))] or with a weight. c0: a 3-D point near the loop (the object's
    coarse centre). Several starting normals; returns the best fit."""
    views = [(v[0], np.asarray(v[1], float), v[2] if len(v) > 2 else 1.0) for v in views]
    views = [v for v in views if len(v[1]) >= 5]
    if len(views) >= 2:                                          # start at the wire points' centroids triangulated
        c0 = triangulate([v[0] for v in views], [v[1].mean(0) for v in views])
    best = None
    starts = [(np.arccos(z), ph) for z in (0.05, 0.7, 0.98) for ph in np.linspace(0, np.pi, n_starts // 3 + 1)[:-1]]
    for th, ph in starts:
        x0 = np.r_[c0, th, ph, r0, np.zeros(2 * (order - 1))]
        sol = least_squares(_residuals, x0, args=(views, 1e4, smooth), x_scale="jac", max_nfev=200)
        cost = sol.cost
        if best is None or cost < best[0]:
            best = (cost, sol)
    sol = best[1]
    c, n, coef = unpack(sol.x)
    P = curve(sol.x)
    rms = float(np.sqrt(np.mean(np.concatenate([np.linalg.norm(project(v[0], P)[:, None] - v[1][None], axis=2).min(0)
                                                for v in views]) ** 2)))
    return dict(c=c, n=n, coef=coef, P=P, rms_px=rms, x=sol.x)


def triangulate(cams, uvs):
    """Least-squares meeting point of the cameras' rays through uvs."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for (K, R, t), (u, v) in zip(cams, uvs):
        d = R @ np.array([(u - K[2]) / K[0], (v - K[3]) / K[1], 1.0])
        d /= np.linalg.norm(d)
        Pp = np.eye(3) - np.outer(d, d)
        A += Pp
        b += Pp @ t
    return np.linalg.solve(A, b)


def polyline_dist(A, B):
    """Distance of each point A to the closed polyline B."""
    B2 = np.r_[B, B[:1]]
    a, b = B2[:-1], B2[1:]
    ab = b - a
    t = np.clip(((A[:, None] - a[None]) * ab[None]).sum(2) / (ab ** 2).sum(1)[None], 0, 1)
    return np.linalg.norm(A[:, None] - (a[None] + t[..., None] * ab[None]), axis=2).min(1)


def curve_error(P, P_true):
    """Mean and max distance (m) from fitted samples to the true polyline, and back."""
    d1, d2 = polyline_dist(P, P_true), polyline_dist(P_true, P)
    return float(np.mean(np.r_[d1, d2])), float(max(d1.max(), d2.max()))
