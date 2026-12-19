"""Run with pytest -s to display the benchmark and error summaries."""
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from hook_row import gate, register_row, target


_FRAMES = sorted(Path(__file__).with_name("data").glob("frame_*.npz"))
_INPUTS = "rgb depth K R t masks scores map_tip map_base".split()


def _read(path):
    with np.load(path) as data:
        inputs = {name: data[name] for name in _INPUTS}
        truth = {name: data[name] for name in
                 ("truth_tip", "truth_base", "truth_R", "truth_t", "calib_error")}
    return inputs, truth


def _shift(inputs, mm):
    offset = np.array([0., mm / 1000, 0.])
    return dict(inputs, map_tip=inputs["map_tip"] + offset,
                map_base=inputs["map_base"] + offset)


def _select(inputs, ids):
    return dict(inputs, masks=inputs["masks"][ids], scores=inputs["scores"][ids])


def _score(row, inputs, truth, context):
    """Check both the assigned SAM instance and the resulting 3D position."""
    assert row.n_detected == len(row.hooks)
    rot = row.T[:3, :3]
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(rot), 1., atol=1e-9)
    np.testing.assert_array_equal(row.T[3], [0, 0, 0, 1])
    assert np.isfinite(row.rms_mm)

    tips = truth["truth_tip"]
    camera = (tips - truth["truth_t"]) @ truth["truth_R"]
    K = inputs["K"]
    u, v = np.rint(camera[:, :2] / camera[:, 2:] * K[:2] + K[2:]).astype(int).T
    assert len({h.mask_id for h in row.hooks.values()}) == row.n_detected
    errors = []
    for k, hook in row.hooks.items():
        assert 1 <= k <= 6 and hook.index == k, context
        assert hook.mask_id is not None and 0 <= hook.mask_id < len(inputs["masks"])
        covered = inputs["masks"][hook.mask_id, v, u]
        assert covered.sum() == 1 and covered[k - 1], (context, k, hook.mask_id)
        distances = np.linalg.norm(tips - hook.tip, axis=1)
        assert distances.argmin() + 1 == k and distances.min() < 0.0215, (context, k)
        base_error = np.linalg.norm(truth["truth_base"][k - 1] - hook.base)
        assert base_error < 0.0215, (context, k)
        for name, point in (("map_tip", hook.tip), ("map_base", hook.base)):
            fitted = rot @ inputs[name][k - 1] + row.T[:3, 3]
            assert np.linalg.norm(fitted - point) < 0.001, (context, k, name)
        errors.append([distances[k - 1] * 1000, base_error * 1000])
    return errors


def _same(a, b):
    assert (a.ambiguous, a.reason, a.n_detected, a.rms_mm) == (
        b.ambiguous, b.reason, b.n_detected, b.rms_mm)
    np.testing.assert_array_equal(a.T, b.T)
    assert a.hooks.keys() == b.hooks.keys()
    for k, h in a.hooks.items():
        other = b.hooks[k]
        assert (h.index, h.conf, h.mask_id) == (other.index, other.conf, other.mask_id)
        np.testing.assert_array_equal(h.tip, other.tip)
        np.testing.assert_array_equal(h.base, other.base)


def test_frames():
    assert len(_FRAMES) == 24
    errors = defaultdict(list)
    accepted, correct = Counter(), Counter()
    timings = defaultdict(list)
    for path in _FRAMES:
        inputs, truth = _read(path)
        keep = np.argsort(-inputs["scores"], kind="stable")[2:]
        partial = _select(inputs, keep)
        for dropped, sample in ((False, inputs), (True, partial)):
            for shift in (0, 43, -43):
                case = (dropped, shift)
                args = _shift(sample, shift)
                start = perf_counter()
                row = register_row(**args)
                timings[case].append((perf_counter() - start) * 1000)
                if not shift:
                    _same(row, register_row(**args))
                if row.ambiguous:
                    assert all(target(row, k) is None for k in range(1, 7))
                    continue

                context = (path.name, case)
                assert row.n_detected == (4 if dropped else 6), context
                result = _score(row, args, truth, context)
                accepted[case] += 1
                correct[case] += len(result)
                if not dropped and not shift:
                    errors[bool(truth["calib_error"])].extend(result)

    print("\ndropped  map_dy_mm  accepted  correct_hooks  ms_median  ms_p95  ms_max")
    for case, times in timings.items():
        print(2 * case[0], case[1], accepted[case], correct[case],
              *np.round(np.percentile(times, [50, 95, 100]), 2))
        assert np.percentile(times, 95) < 500
    assert accepted[False, 0] >= 22
    print("hand_eye  hooks  tip_mm_median/p95/max  base_mm_median/p95/max")
    for calib in (False, True):
        stats = np.percentile(errors[calib], [50, 95, 100], axis=0)
        print(calib, len(errors[calib]), *stats.T.round(3))
        if not calib:
            assert stats[0, 0] < 2 and stats[1, 0] < 4
            assert stats[1, 1] < 4


def test_target_gate_and_missing_evidence():
    inputs, _ = _read(_FRAMES[4])
    full = register_row(**inputs)
    h = target(full, 3)
    assert h is not None and gate(full, 3, h.tip)
    assert not gate(full, 3, full.hooks[4].tip)
    assert not gate(full, 3, h.tip + [0.002, 0, 0], radius=0.001)
    assert target(full, 7) is None and not gate(full, 7, h.tip)
    unsafe = replace(full, ambiguous=True)
    assert target(unsafe, 3) is None and not gate(unsafe, 3, h.tip)
    inferred = replace(full, hooks={3: replace(h, mask_id=None)})
    assert not gate(inferred, 3, h.tip)

    # Hide the tray and both outer hooks. The remaining slots have several
    # possible numberings unless the map supplies a sufficiently close prior.
    middle = _select(inputs, [full.hooks[k].mask_id for k in (4, 2, 5, 3)])
    middle["depth"] = np.where(middle["masks"].any(axis=0), inputs["depth"], np.nan)
    unknown = register_row(**middle, max_map_error=0)
    assert unknown.ambiguous and target(unknown, 3) is None
    assert not gate(unknown, 3, h.tip)
    near = register_row(**middle)
    assert not near.ambiguous and set(near.hooks) == {2, 3, 4, 5}
    assert target(near, 1) is None and not gate(near, 1, full.hooks[1].tip)
    assert register_row(**_select(inputs, [])).ambiguous
    assert register_row(**dict(inputs, depth=np.zeros_like(inputs["depth"]))).ambiguous


def test_high_scoring_clutter_and_shuffled_masks():
    inputs, truth = _read(_FRAMES[8])
    # This frame includes a merged row mask and chain masks covering tip 3.
    shuffled = _select(inputs, np.arange(len(inputs["masks"]))[::-1])
    shuffled["scores"] = 1 - shuffled["scores"]
    row = register_row(**shuffled)
    assert not row.ambiguous and row.n_detected == 6
    _score(row, shuffled, truth, "reversed scores")
