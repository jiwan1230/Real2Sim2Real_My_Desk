"""Path constraints for one key-hanging run (ReKep-style, Astra r4). Feed observations in time order.

Written by Astra (gpt-6.3-astra via Codex, sim/astra/skill_design/r4_monitor) to the spec in its prompt.md,
reviewed here; change from Astra's version: the target hook must be observed only in S5 (during the S4 carry
the hook is usually out of view, which made every carry UNKNOWN). Act on the first FAIL: each FAIL that sends
the skill back to S0/S2 counts toward the abort limit."""

from dataclasses import dataclass
from itertools import combinations
from statistics import median

import numpy as np

_EPS = 1e-9  # Roundoff at inclusive distance, angle and time boundaries.


@dataclass
class Obs:
    t: float
    stage: str
    tcp_pos: np.ndarray
    tcp_R: np.ndarray
    jaw_gap: float | None
    jaw_cmd_closed: bool
    ring_c: np.ndarray | None
    ring_n: np.ndarray | None
    ring_conf: float
    fob_c: np.ndarray | None
    fob_conf: float
    hook_index: int | None
    hook_occupied: bool | None
    hung: bool | None


@dataclass(frozen=True)
class MonitorCfg:
    gap_min_mm: float = 1.2
    gap_max_mm: float = 2.6
    lift_mm: float = 15.0
    settle_s: float = 0.2
    lift_fraction: float = 0.6
    ring_conf_min: float = 0.5
    fob_conf_min: float = 0.5
    drift_mm: float = 3.0
    tilt_deg: float = 10.0
    window_s: float = 0.25
    min_samples: int = 3
    horizon_s: float = 0.3
    outward_mm_s: float = 4.0
    prediction_count: int = 3
    drop_gap_mm: float = 0.6
    drop_fob_mm: float = 120.0
    drop_drift_mm: float = 15.0
    fob_above_mm: float = 0.0
    verify_s: float = 5.0
    occlusion_s: float = 0.25
    max_failures: int = 3
    fob_required: bool = True  # False: acquire on the jaw gap when the fob is out of view (it hangs below the fingers)


@dataclass
class Verdict:
    """Distances are in mm. Unavailable or inactive diagnostics are zero."""

    status: str
    reason: str
    recovery_stage: str | None
    predicted_slip_mm: float = 0.0
    drift_mm: float = 0.0
    tilt_deg: float = 0.0


def _valid(x):
    return x is not None and np.all(np.isfinite(x))


def _ring(o, cfg):
    """Return the independently observable TCP-frame centre (mm) and unit axis."""
    centre = axis = None
    if _valid(o.ring_conf) and o.ring_conf >= cfg.ring_conf_min and _valid(o.tcp_R):
        if _valid(o.ring_c) and _valid(o.tcp_pos):
            centre = 1000 * (o.tcp_R.T @ (o.ring_c - o.tcp_pos))
        if _valid(o.ring_n):
            n = o.tcp_R.T @ o.ring_n
            length = np.linalg.norm(n)
            if length > 0:
                axis = n / length
    return centre, axis


def _fob_z(o, cfg):
    if _valid(o.fob_conf) and o.fob_conf >= cfg.fob_conf_min and _valid(o.fob_c):
        return float(o.fob_c[2] * 1000)
    return None


class KeyMonitor:
    def __init__(self, cfg: MonitorCfg = MonitorCfg()):
        self.cfg = cfg
        self._target = None
        self._failures = 0
        self._released = self._acquired = False
        self._centre = self._axis = self._tcp_z = self._fob_z = None
        self._lifted = self._missing = self._hung = self._last_t = None
        self._stage = None
        self._history = []
        self._streak = 0

    def set_reference(self, obs: Obs, target_hook: int) -> None:
        """Start a grasp attempt. The first target persists across retries."""
        if self._target is None:
            self._target = target_hook
        self._centre, self._axis = _ring(obs, self.cfg)
        self._tcp_z = float(obs.tcp_pos[2] * 1000) if _valid(obs.tcp_pos) else None
        self._fob_z = _fob_z(obs, self.cfg)
        self._acquired = self._released = False
        self._lifted = self._missing = self._hung = None
        self._history.clear()
        self._streak = 0

    def release(self) -> None:
        self._released = True
        self._missing = None
        self._history.clear()
        self._streak = 0

    def _predict(self, t, drift):
        """Theil–Sen slope of radial displacement, with a robust intercept."""
        c = self.cfg
        if drift is None:
            self._streak = 0
            return 0.0
        self._history = [(s, d) for s, d in self._history if t - s <= c.window_s + _EPS]
        self._history.append((t, drift))
        if len(self._history) < c.min_samples:
            self._streak = 0
            return drift
        slopes = [(b - a) / (u - s) for (s, a), (u, b) in combinations(self._history, 2)
                  if u > s]
        speed = median(slopes) if slopes else 0.0
        predicted = median(d + speed * (t + c.horizon_s - s) for s, d in self._history)
        danger = speed > c.outward_mm_s + _EPS and predicted > c.drift_mm + _EPS
        self._streak = self._streak + 1 if danger else 0
        return max(0.0, predicted)

    def update(self, obs: Obs) -> Verdict:
        """Count each requested restart once per FAIL verdict, across attempts."""
        if self._failures >= self.cfg.max_failures or obs.stage == "abort":
            return Verdict("FAIL", "abort", "abort")
        if obs.stage != self._stage:
            self._missing = self._hung = self._lifted = None
            self._stage = obs.stage
        if self._last_t is not None and obs.t - self._last_t > self.cfg.occlusion_s + _EPS:
            self._hung = self._lifted = None
        self._last_t = obs.t

        verdict = self._evaluate(obs)
        if verdict.reason != "missing":
            self._missing = None
        elif self._missing is None:
            self._missing = obs.t
        elif obs.t - self._missing > self.cfg.occlusion_s + _EPS:
            verdict.reason = "occluded"
        if verdict.recovery_stage in ("S0_detect", "S2_look"):
            self._failures += 1
            if self._failures >= self.cfg.max_failures:
                verdict.recovery_stage = "abort"
        return verdict

    def _verify(self, o):
        if not o.hung:
            self._hung = None
            if o.hung is None:
                return Verdict("UNKNOWN", "missing", None)
            return Verdict("FAIL", "not_hung", "S0_detect")
        if self._hung is None:
            self._hung = o.t
        if o.t - self._hung + _EPS >= self.cfg.verify_s:
            return Verdict("PASS", "done", None)
        return Verdict("UNKNOWN", "verifying", None)

    def _acquire(self, o, tcp_z, fob_z, gap):
        """On acquisition, fall through to held checks on this same frame."""
        c = self.cfg
        if o.jaw_cmd_closed is not None and not o.jaw_cmd_closed:
            self._lifted = None
            return Verdict("PASS", "ok", None)  # Approach, before closure.
        if tcp_z is None or self._tcp_z is None or o.jaw_cmd_closed is None:
            self._lifted = None
            return Verdict("UNKNOWN", "missing", None)
        lift = tcp_z - self._tcp_z
        if lift + _EPS < c.lift_mm:
            self._lifted = None
            return Verdict("UNKNOWN", "lifting", None)
        if self._lifted is None:
            self._lifted = o.t
        if o.t - self._lifted + _EPS < c.settle_s:
            return Verdict("UNKNOWN", "settling", None)
        # An empty jaw at the acquisition check is a miss, not a lost grasp.
        bad_gap = gap is not None and not c.gap_min_mm - _EPS <= gap <= c.gap_max_mm + _EPS
        stationary = (fob_z is not None and self._fob_z is not None
                      and fob_z - self._fob_z + _EPS < c.lift_fraction * lift)
        if bad_gap or stationary:
            return Verdict("FAIL", "grasp_missed", "S2_look")
        if gap is None or (c.fob_required and (fob_z is None or self._fob_z is None)):
            return Verdict("UNKNOWN", "missing", None)
        self._acquired = True
        return None

    def _evaluate(self, o):
        c, stage = self.cfg, o.stage
        if stage == "done":
            return Verdict("PASS", "done", None)
        if stage == "S6_verify":
            return self._verify(o)
        transport = stage in ("S4_carry", "S5_hang")
        if not transport and stage != "S3_pinch":
            return Verdict("PASS", "ok", None)

        predicted = drift = tilt = 0.0

        def result(status="PASS", reason="ok", back=None):
            return Verdict(status, reason, back, predicted, drift, tilt)

        missing = False
        if not self._released:
            gap = float(1000 * o.jaw_gap) if _valid(o.jaw_gap) else None
            tcp_z = float(o.tcp_pos[2] * 1000) if _valid(o.tcp_pos) else None
            fob_z = _fob_z(o, c)
            if stage == "S3_pinch" and not self._acquired:
                verdict = self._acquire(o, tcp_z, fob_z, gap)
                if verdict is not None:
                    return verdict

            centre, axis = _ring(o, c)
            have_drift = centre is not None and self._centre is not None
            have_tilt = axis is not None and self._axis is not None
            if have_drift:
                drift = float(np.linalg.norm(centre - self._centre))
            if have_tilt:
                # A plane normal and its negative describe the same ring axis.
                cosine = min(1.0, abs(float(axis @ self._axis)))
                tilt = float(np.degrees(np.arccos(cosine)))
            predicted = self._predict(o.t, drift if have_drift else None)
            if ((o.jaw_cmd_closed and gap is not None and gap < c.drop_gap_mm - _EPS)
                    or (tcp_z is not None and fob_z is not None
                        and tcp_z - fob_z > c.drop_fob_mm + _EPS)
                    or drift > c.drop_drift_mm + _EPS):
                return result("FAIL", "dropped", "S0_detect")
            if drift > c.drift_mm + _EPS or tilt > c.tilt_deg + _EPS:
                return result("FAIL", "slip", "S2_look")
            if stage == "S4_carry" and fob_z is not None and centre is not None:
                if fob_z - o.ring_c[2] * 1000 > c.fob_above_mm + _EPS:
                    return result("FAIL", "fob_side", "S4_carry")
            missing = (not have_drift or not have_tilt or fob_z is None
                       or o.jaw_cmd_closed is None or (o.jaw_cmd_closed and gap is None))

        if transport:
            if self._target is not None and o.hook_index is not None and o.hook_index != self._target:
                return result("FAIL", "wrong_hook", "S4_carry")
            if o.hook_occupied:
                return result("FAIL", "hook_occupied", "S4_carry")
            missing |= stage == "S5_hang" and (self._target is None or o.hook_index is None or o.hook_occupied is None)

        if self._streak >= c.prediction_count:
            return result("FAIL", "slip_predicted", stage)
        if missing:
            return result("UNKNOWN", "missing")
        return result()
