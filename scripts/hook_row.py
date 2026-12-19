"""Single-view registration of the six-hook shelf. Public coordinates are metres.

The map axes are x towards the plate, y towards hook 1, z up. The look
pose sees the rounded ends from -x. Internal geometry uses millimetres.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass
class Hook:
    index: int
    tip: np.ndarray
    base: np.ndarray
    conf: float
    mask_id: int | None


@dataclass
class Row:
    hooks: dict[int, Hook]
    T: np.ndarray
    ambiguous: bool
    reason: str
    n_detected: int
    rms_mm: float


def target(row: Row, k: int) -> Hook | None:
    return None if row.ambiguous else row.hooks.get(k)


def gate(row: Row, k: int, predicted_tip: np.ndarray, radius=0.015) -> bool:
    hook = target(row, k)
    return bool(hook is not None and hook.mask_id is not None
                and np.linalg.norm(hook.tip - predicted_tip) <= radius)


_PITCH = 43.0
_RADIUS = 3.1
_ANGLE = np.deg2rad(50)
# From the end towards the bend, in the x,z cross section.
_DOWN = np.array([np.cos(_ANGLE), -np.sin(_ANGLE)])
_NORMAL = np.array([np.sin(_ANGLE), np.cos(_ANGLE)])


@dataclass
class _Observation:
    mask_id: int
    score: float
    tip: np.ndarray
    normal_xz: np.ndarray


def _points(depth, K, R, t, v, u):
    fx, fy, cx, cy = K
    z = depth[v, u]
    good = np.isfinite(z) & (z > 0)
    u, v, z = u[good], v[good], z[good]
    camera = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    return (camera @ R.T + t) * 1000


def _measure(p, mask_id, score):
    """Fit the circular cap and the tangent face of a single bent bar."""
    if len(p) < 60:
        return None
    # Mask edges often include depth from the back plate. Seed the centre
    # using the foremost 4 mm, where the full width of the cap is visible.
    x = np.percentile(p[:, 0], 1) + _RADIUS
    front = p[p[:, 0] < x + 1]
    if len(front) < 25:
        return None
    lo, hi = np.percentile(front[:, 1], [3, 97])
    if not 1.8 < hi - lo < 4.8:
        return None
    y = (lo + hi) / 2
    z = np.percentile(front[:, 2], 98) - _RADIUS
    # Reject merged instances, long links and background-dominated masks.
    inside = ((abs(p[:, 1] - y) < 4) & (abs(p[:, 2] - z + 6) < 12)
              & (abs(p[:, 0] - x - 15) < 20))
    if inside.mean() < 0.55:
        return None

    # Exclude the two flat sides at +/-1.5 mm. On the visible face, points
    # above the tangency lie on a circle, the rest on a 19.1 mm incline.
    section = p[abs(p[:, 1] - y) < 1.2][:, [0, 2]]
    center = np.array([x, z])
    for tol in (0.85, 0.5, 0.35):
        q = section - center
        r = np.linalg.norm(q, axis=1)
        cap = (q @ _DOWN < -0.4) & (abs(r - _RADIUS) < tol)
        if cap.sum() < 20:
            return None
        # Gauss-Newton step for signed distance to the fixed-radius arc.
        J = q[cap] / r[cap, None]
        step, _, _, singular = np.linalg.lstsq(J, r[cap] - _RADIUS, rcond=None)
        if singular[-1] < 0.2 * singular[0]:
            return None
        center += step

    q = section - center
    s, h = q @ _DOWN, q @ _NORMAL
    face = (s > 1) & (s < 17) & (abs(h + _RADIUS) < 1.6)
    if face.sum() < 20 or np.ptp(s[face]) < 5:
        return None
    # A rotation about the row changes the slope of this face. Measure
    # that degree of freedom explicitly since the tip centres are collinear.
    slope = s[face] @ (h[face] + _RADIUS) / (s[face] @ s[face])
    inliers = face & (abs(h + _RADIUS - slope * s) < 0.5)
    if abs(slope) > 0.13 or inliers.sum() < 20 or np.ptp(s[inliers]) < 5:
        return None
    normal = _NORMAL - slope * _DOWN
    return _Observation(mask_id, float(score), np.array([center[0], y, center[1]]), normal)


def _unit(v):
    return v / np.linalg.norm(v)


def _lattice(observations):
    """Find a unique largest consensus, counting each pitch slot once."""
    if len(observations) < 3:
        return None
    tips = np.array([o.tip for o in observations])
    best = {}
    tied = False
    for i, j in combinations(range(len(tips)), 2):
        delta = tips[j] - tips[i]
        gap = round(abs(delta[1]) / _PITCH)
        if not 1 <= gap <= 5 or abs(np.linalg.norm(delta) - gap * _PITCH) > 2:
            continue
        axis = -np.sign(delta[1]) * _unit(delta)
        if axis[1] > -0.99:
            continue
        slots = np.rint((tips - tips[i]) @ axis / _PITCH).astype(int)
        errors = np.linalg.norm(tips - tips[i] - np.outer(slots * _PITCH, axis), axis=1)
        hits = {}
        for k in np.flatnonzero(errors < 2):
            key = int(slots[k])
            obs = observations[k]
            if key not in hits or obs.score > hits[key].score:
                hits[key] = obs
        # SAM scores can break ties between masks for one slot, but
        # cannot resolve two equally well supported, distinct rows.
        if len(hits) > len(best):
            best, tied = hits, False
        elif len(hits) == len(best):
            if {o.mask_id for o in hits.values()} != {o.mask_id for o in best.values()}:
                tied = True
    if tied or len(best) < 3 or max(best) - min(best) > 5:
        return None
    first = min(best)
    return {i - first: best[i] for i in sorted(best)}


def _pose(hits):
    """Return rotation and world position of the first *observed* slot."""
    tips = np.array([o.tip for o in hits.values()])
    distances = np.array(list(hits)) * _PITCH
    # Least squares line fit with known pitch and gaps.
    y = -_unit((distances - distances.mean()) @ tips)
    origin = (tips + np.outer(distances, y)).mean(axis=0)
    residual = tips + np.outer(distances, y) - origin
    rms = np.sqrt(np.mean(np.sum(residual**2, axis=1)))

    # Lift the median xz face normal into the plane perpendicular to y.
    nx, nz = np.median([o.normal_xz for o in hits.values()], axis=0)
    n = _unit(np.array([nx, -(nx * y[0] + nz * y[2]) / y[1], nz]))
    down = np.cross(y, n)
    x = _DOWN[0] * down + _NORMAL[0] * n
    rotation = np.column_stack((x, y, np.cross(x, y)))
    return rotation, origin, float(rms)


def _tray_edges(depth, K, R, t, rotation, origin):
    """Locate both ends of the tray front relative to the first detection."""
    v, u = np.mgrid[0:depth.shape[0]:4, 0:depth.shape[1]:4]
    p = _points(depth, K, R, t, v.ravel(), u.ravel())
    x, y, z = ((p - origin) @ rotation).T
    # Tray front is 0.6 mm ahead of the tip axis and 10..43 mm above it.
    strip = -y[(abs(x + 0.6) < 3) & (z > 16) & (z < 36) & (abs(y) < 260)]
    if len(strip) < 100:
        return None
    left, right = np.percentile(strip, [1, 99])
    if abs(right - left - 229) > 12:
        return None
    if np.min(np.histogram(strip, bins=10, range=(left, right))[0]) < 5:
        return None
    return left, right


def _ambiguous(reason, n=0, rms=np.inf):
    return Row({}, np.eye(4), True, reason, n, rms)


def register_row(rgb, depth, K, R, t, masks, scores, map_tip, map_base,
                 max_map_error=0.015) -> Row:
    """Fit a rigid shelf pose using aligned depth and SAM instances.

    Returns only directly observed hooks. conf is the accepted SAM score,
    rms_mm is the RMS of measured tip centres about the rigid lattice.
    On ambiguity T is an identity sentinel and no hooks are actionable.
    """
    observations = []
    for i, (mask, score) in enumerate(zip(masks, scores)):
        p = _points(depth, K, R, t, *np.nonzero(mask))
        obs = _measure(p, i, score)
        if obs is not None:
            observations.append(obs)
    hits = _lattice(observations)
    if hits is None:
        return _ambiguous("no consistent row of at least three hooks")

    rotation, origin, rms = _pose(hits)
    n = len(hits)
    if rms > 1:
        return _ambiguous("inconsistent hook centres", n, rms)

    # Enumerate all ways to embed the observed slots in the finite row.
    # Never snap an individual hook independently to its nearest map tip.
    # Even a full-span hypothesis must agree with a visible tray.
    ends = _tray_edges(depth, K, R, t, rotation, origin)
    both_hooks = max(hits) == 5
    model = np.vstack((map_tip, map_base))
    candidates = []
    for start in range(6 - max(hits)):
        translation = origin / 1000 - rotation @ map_tip[start]
        fitted = model @ rotation.T + translation
        near = np.max(np.linalg.norm(fitted - model, axis=1)) <= max_map_error
        if ends is not None:
            expected = np.array([-5, 5 * _PITCH + 9]) - start * _PITCH
            if np.max(abs(ends - expected)) > 10:
                continue
        if near or ends is not None or both_hooks:
            candidates.append((start, translation, fitted, near))
    if len(candidates) != 1:
        return _ambiguous("no unique placement from map or visible ends", n, rms)
    start, translation, fitted, near = candidates[0]
    reason = "map prior" if near else ("both row ends" if both_hooks else "tray ends")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, translation
    hooks = {}
    for slot, obs in hits.items():
        j = start + slot
        # Shrink the instance's measured translation toward the shared
        # pose. Keep the entire tip-to-bend vector rigid on each hook.
        correction = 0.25 * (obs.tip / 1000 - fitted[j])
        hooks[j + 1] = Hook(j + 1, fitted[j] + correction, fitted[j + 6] + correction,
                            obs.score, obs.mask_id)
    return Row(hooks, T, False, reason, n, rms)
