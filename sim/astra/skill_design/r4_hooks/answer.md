Implemented [hook_row.py](hook_row.py) and [test_hook_row.py](test_hook_row.py). Both use NumPy and the standard library only.

**All acceptance criteria passed.** The requested pytest command completed with 3 tests passed in 3.96 seconds.

## Index accuracy and stress tests

| Scenario | Correct indices | Ambiguous frames | Wrong indices |
|---|---:|---:|---:|
| Original | 144/144 | 0/24 | 0 |
| Map +43 mm | 144/144 | 0/24 | 0 |
| Map −43 mm | 144/144 | 0/24 | 0 |
| Drop top two masks | 96/96 | 0/24 | 0 |
| Drop two, map +43 mm | 96/96 | 0/24 | 0 |
| Drop two, map −43 mm | 96/96 | 0/24 | 0 |

I also tested all 15 possible pairs of missing hooks across all frames and three map positions. **All 1,080 registrations were correct**, with zero ambiguous results.

## Position errors

All values are in millimetres.

| Hand-eye error | Hooks | Tip median | Tip P95 | Tip max | Base median | Base P95 |
|---|---:|---:|---:|---:|---:|---:|
| Without | 72 | 0.156 | 0.212 | 0.245 | 0.149 | 0.201 |
| With | 72 | 1.314 | 4.279 | 4.812 | 1.351 | 4.351 |

The hand-eye error dominates the remaining position error, particularly on frame 15.

## Timing

Measured on the available CPU, excluding NPZ loading and SAM inference.

| Scenario | Median | P95 | Maximum |
|---|---:|---:|---:|
| Original | 17.09 ms | 22.70 ms | 25.02 ms |
| Drop two masks | 13.13 ms | 19.15 ms | 23.76 ms |

## Implementation decisions

- Fits the rounded tip and inclined bar surface independently for each instance, then fits a rigid 43 mm pitch lattice.
- Resolves identity through the map prior, both row ends, or tray ends. Visible tray ends also veto inconsistent assignments.
- Returns only directly detected hooks. Missing hooks cannot pass `gate()`.
- Requires at least three geometrically consistent detections. Unresolved assignments return `ambiguous=True`.
- Uses no scoring-only fields during registration.

One limitation remains inherent to the prior. If both absolute cues are unavailable and a map displaced by exactly one pitch appears consistent with a partial row, the geometry alone cannot distinguish the two assignments.

## Changes for real D435i depth

I would prioritize four changes before hardware deployment.

1. **Temporal fusion** — collect several stationary frames and combine valid depth samples robustly.
2. **Noise-aware fitting** — replace the tight simulated-depth residual thresholds with measured sensor uncertainty and robust losses.
3. **Missing-depth handling** — use RGB contours and tray geometry to constrain the pose when thin metal produces holes. Reject insufficiently supported hooks.
4. **Uncertainty gating** — propagate hand-eye and fit uncertainty into the hanging decision, with a second look pose when confidence is insufficient.

The submillimetre results above are specific to the supplied simulated frames. They should not be assumed achievable on real hardware without validation.