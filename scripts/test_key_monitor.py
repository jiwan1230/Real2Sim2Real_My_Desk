"""Deterministic 20 Hz observations in metres, with an independently swinging fob."""

import unittest
from dataclasses import replace
from math import cos, radians, sin, tau

import numpy as np

from key_monitor import KeyMonitor, MonitorCfg, Obs, Verdict


def sample(t=0.0, stage="S4_carry", *, lift=0.0, drift=0.0, tilt=0.0, swing=0.0, **changes):
    # Translate and yaw the TCP. Input offsets are mm and angles are degrees.
    a = 1.7 * t
    R = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])
    p = np.array([0.3 + 0.05 * sin(t), 0.2 + 0.04 * cos(t), 0.1 + lift / 1000])
    centre = p + R @ np.array([drift, 0, -11.5]) / 1000
    n = R @ np.array([cos(radians(tilt)), 0, sin(radians(tilt))])
    fob = centre + R @ np.array([0, sin(radians(swing)), -cos(radians(swing))]) * 0.065
    o = Obs(t, stage, p, R, 0.0018, True, centre, n, 1.0, fob, 1.0, 2, False, None)
    return replace(o, **changes)


def monitor(cfg=MonitorCfg()):
    m = KeyMonitor(cfg)
    m.set_reference(sample(stage="S3_pinch"), 2)
    return m


def noisy_carry():
    rng = np.random.default_rng(42)
    for i in range(101):
        t = i / 20
        o = sample(t, lift=40 * sin(t), tilt=rng.normal())
        yield replace(o, ring_c=o.ring_c + rng.normal(0, 0.0003, 3))


def pinch(i, **changes):
    return sample(i / 20, "S3_pinch", lift=min(15, 5 * i), **changes)


class KeyMonitorTests(unittest.TestCase):
    def test_stable_carry(self):
        m = monitor()
        for o in noisy_carry():
            v = m.update(o)
            self.assertEqual(v.status, "PASS", (o.t, v))

    def test_noisy_start(self):
        # A short run of rising measurement errors followed by a plateau.
        m = monitor()
        for i, drift in enumerate([0.350, 0.756, 1.159, 1.049, 0.915, 0.670]):
            self.assertEqual(m.update(sample(i / 20, drift=drift)).status, "PASS")

    def test_pitch_and_translation(self):
        m = monitor()
        for i in range(20):
            o = sample(i / 20)
            a = i / 20
            R = np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])
            o.tcp_R = R @ o.tcp_R
            o.ring_c = o.tcp_pos + R @ (o.ring_c - o.tcp_pos)
            o.ring_n = R @ o.ring_n
            v = m.update(o)
            self.assertEqual(v.status, "PASS")
            self.assertAlmostEqual(v.drift_mm, 0)
            self.assertAlmostEqual(v.tilt_deg, 0, places=5)

    def test_pendulum(self):
        m = monitor()
        for i in range(101):
            t = i / 20
            v = m.update(sample(t, swing=20 * sin(tau * 1.5 * t)))
            self.assertEqual(v.status, "PASS")
            self.assertAlmostEqual(v.drift_mm, 0)

    def test_missed_grasp(self):
        desk = sample().fob_c
        for changes in (dict(jaw_gap=0, fob_c=desk), dict(fob_c=desk), dict(jaw_gap=0),
                        dict(jaw_gap=0.0027)):
            with self.subTest(changes=changes):
                m = monitor()
                for i in range(7):
                    self.assertEqual(m.update(pinch(i, **changes)).status, "UNKNOWN")
                v = m.update(pinch(7, **changes))  # 150 ms to lift + 200 ms settling
                self.assertEqual(v, Verdict("FAIL", "grasp_missed", "S2_look"))

    def test_acquisition_boundaries_then_drop(self):
        for gap in (0.0012, 0.0026):
            m = monitor()
            fob = sample().fob_c + [0, 0, 0.009]
            for i in range(8):
                v = m.update(pinch(i, jaw_gap=gap, fob_c=fob))
            self.assertEqual(v.status, "PASS")
            self.assertEqual(m.update(pinch(8, jaw_gap=0)).reason, "dropped")

    def test_progressive_slip(self):
        m = monitor()
        for i in range(51):
            t = i / 20
            v = m.update(sample(t, drift=6 * max(t - 2, 0)))
            if v.status == "FAIL":
                break
            self.assertEqual(v.status, "PASS")
        self.assertEqual((v.status, v.reason, v.recovery_stage),
                         ("FAIL", "slip_predicted", "S4_carry"))
        self.assertLess(v.drift_mm, 3)
        self.assertGreater(v.predicted_slip_mm, 3)
        self.assertAlmostEqual(v.predicted_slip_mm, v.drift_mm + 1.8)

    def test_prediction_needs_three_consecutive_samples_above_threshold(self):
        m = monitor()
        for i in range(16):
            v = m.update(sample(i / 20, drift=4 * i / 20))
            self.assertEqual(v.status, "PASS")
        m = monitor()
        for i in range(10):
            v = m.update(sample(i / 20, drift=i * 0.3, ring_conf=0 if i == 7 else 1))
            self.assertEqual(v.status, "UNKNOWN" if i == 7 else "PASS")
        self.assertEqual(m.update(sample(0.5, drift=3)).reason, "slip_predicted")

    def test_sudden_drop(self):
        fallen = np.array([0.3, 0.2, -0.05])
        for changes in (dict(jaw_gap=0, fob_c=fallen), dict(jaw_gap=0, ring_c=None),
                        dict(fob_c=fallen), dict(drift=16, ring_n=None)):
            m = monitor()
            self.assertEqual(m.update(sample()).status, "PASS")
            v = m.update(sample(0.05, **changes))
            self.assertEqual((v.status, v.reason, v.recovery_stage),
                             ("FAIL", "dropped", "S0_detect"))

    def test_occlusion(self):
        m = monitor()
        for i in range(61):
            hidden = 20 <= i < 30
            o = sample(i / 20, ring_conf=0.49 if hidden else 0.5, drift=30 if hidden else 0)
            v = m.update(o)
            if hidden:
                self.assertEqual(v.status, "UNKNOWN")
                self.assertEqual(v.reason, "occluded" if i > 25 else "missing")
                self.assertIsNone(v.recovery_stage)
            else:
                self.assertEqual(v.status, "PASS")

    def test_missing_observations(self):
        for changes in (dict(jaw_gap=None), dict(ring_c=None), dict(ring_n=None),
                        dict(ring_n=np.zeros(3)), dict(fob_c=None), dict(fob_conf=0.1),
                        dict(hook_index=None), dict(hook_occupied=None), dict(tcp_R=None)):
            stage = "S5_hang" if "hook_index" in changes or "hook_occupied" in changes else "S4_carry"
            m = monitor()
            for t in (0, 0.3):
                v = m.update(sample(t, stage, **changes))
                self.assertEqual(v.status, "UNKNOWN", changes)
            self.assertEqual(v.reason, "occluded")
            self.assertEqual(m.update(sample(0.35, stage)).status, "PASS")
        m = monitor()                               # the hook is not needed in view during the carry
        self.assertEqual(m.update(sample(0, hook_index=None, hook_occupied=None)).status, "PASS")

    def test_missing_reference(self):
        m = KeyMonitor()
        m.set_reference(sample(ring_conf=0.1), 2)
        self.assertEqual(m.update(sample()).status, "UNKNOWN")
        m.set_reference(sample(fob_c=None), 2)
        for i in range(14):
            v = m.update(pinch(i))
        self.assertEqual(v, Verdict("UNKNOWN", "occluded", None))

    def test_gap_only_acquisition(self):
        m = monitor(MonitorCfg(fob_required=False))
        for i in range(8):
            v = m.update(pinch(i, fob_c=None))
        self.assertTrue(m._acquired)
        self.assertEqual(m.update(pinch(8, jaw_gap=0, fob_c=None)).reason, "dropped")
        m = monitor(MonitorCfg(fob_required=False))
        for i in range(8):
            v = m.update(pinch(i, jaw_gap=-0.0004, fob_c=None))
        self.assertEqual(v, Verdict("FAIL", "grasp_missed", "S2_look"))

    def test_hook_frozen(self):
        m = monitor()
        m.set_reference(sample(), 3)
        for i, stage in enumerate(("S4_carry", "S5_hang")):
            v = m.update(sample(i, stage, hook_index=3))
            self.assertEqual(v, Verdict("FAIL", "wrong_hook", "S4_carry"))
            v = m.update(sample(i + 0.05, stage, hook_occupied=True))
            self.assertEqual(v, Verdict("FAIL", "hook_occupied", "S4_carry"))
            self.assertEqual(m.update(sample(i + 0.1, stage)).status, "PASS")

    def test_release(self):
        m = monitor()
        self.assertEqual(m.update(sample(stage="S5_hang")).status, "PASS")
        m.release()
        for i in range(1, 11):
            o = sample(i / 20, "S5_hang", drift=30, tilt=50, jaw_gap=0, fob_c=None)
            self.assertEqual(m.update(o).status, "PASS")
        self.assertEqual(m.update(sample(0.6, "S5_hang", hook_index=4)).reason, "wrong_hook")

    def test_abort(self):
        m = KeyMonitor()
        for i, recovery in enumerate(("S0_detect", "S2_look", "abort")):
            m.set_reference(sample(i, "S3_pinch"), 2)
            v = m.update(sample(i + 0.1, jaw_gap=0 if i != 1 else 0.0018, tilt=12))
            self.assertEqual((v.status, v.recovery_stage), ("FAIL", recovery))
        self.assertEqual(m.update(sample(4)), Verdict("FAIL", "abort", "abort"))

    def test_replay(self):
        seq = list(noisy_carry()) + [sample(5.05, ring_c=None), sample(5.35, ring_c=None)]
        seq.extend(sample(6 + i / 20, drift=0.3 * i) for i in range(12))
        self.assertEqual(list(map(monitor().update, seq)), list(map(monitor().update, seq)))

    def test_held_bounds_and_side(self):
        m = monitor()
        self.assertEqual(m.update(sample(drift=3, tilt=10)).status, "PASS")
        self.assertEqual(m.update(sample(0.05, tilt=180)).status, "PASS")
        for change in (dict(drift=3.1), dict(tilt=10.1)):
            v = monitor().update(sample(**change))
            self.assertEqual((v.reason, v.recovery_stage), ("slip", "S2_look"))
        v = m.update(sample(0.1, swing=120))
        self.assertEqual((v.reason, v.recovery_stage), ("fob_side", "S4_carry"))

    def test_continuous_verification(self):
        m = monitor()
        for i in range(151):
            v = m.update(sample(i / 20, "S6_verify", hung=None if i == 49 else True))
            if i < 150:
                self.assertEqual(v.status, "UNKNOWN")
        self.assertEqual(v, Verdict("PASS", "done", None))
        v = monitor().update(sample(stage="S6_verify", hung=False))
        self.assertEqual(v, Verdict("FAIL", "not_hung", "S0_detect"))

    def test_config_and_time_gap(self):
        m = monitor(MonitorCfg(verify_s=0.2, occlusion_s=0.1))
        for t in (0, 0.05, 0.25, 0.35):
            self.assertEqual(m.update(sample(t, "S6_verify", hung=True)).status, "UNKNOWN")
        self.assertEqual(m.update(sample(0.45, "S6_verify", hung=True)).reason, "done")


if __name__ == "__main__":
    unittest.main()
