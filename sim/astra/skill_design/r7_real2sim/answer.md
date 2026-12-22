# Round 7 — Make the simulator predict real failures

**Keep `--tip 3` and the pre-thread check as the real baseline. Prioritise grasp coverage, then robust insertion, then re-staging.** The 11/11 holds suggest the current scorer is useful once a candidate exists. The 3/3 hangs are encouraging, but grasp depth and hook correction changed together.

## 1. Sim updates, ranked by expected real benefit

| Rank | Update | What to measure on the PiPER |
|---|---|---|
| 1 | Reproduce real reach, encoder limits and clearances throughout the skill. | Import `real_pick.py`’s registration, joint offsets, J5 ±70°, J6 ±120°, D455 housing and 4 mm finger floor. Verify desk height at five locations and replay saved encoder paths. |
| 2 | Model stock fingers, split ring, attachment, tag and fob accurately. | Caliper finger profiles, pad length, wire diameter, double-wire region, aperture, attachment and body dimensions. Weigh parts. Photograph known pinch depths from the side. |
| 3 | Reproduce pose-dependent calibration error and hook measurement. | Extend checkerboard captures into actual look, pinch and threading configurations. Repeat tip triangulation three times per hook. Measure hook cross-section and bend directly. |
| 4 | Replace simulated top-camera perception with the deployed wrist RGB pipeline. | Use measured intrinsics, distortion, rotation and mount. Match finger silhouettes at open and closed widths. Record SAM3 failures versus viewing angle. |
| 5 | Calibrate articulation, pad slip and landing physics. | Measure gravity settling, breakaway angle, swing decay, desk sliding and repeated drop outcomes separately for tag and fob. |
| 6 | Match execution dynamics. | Log commanded versus measured joints and jaw width during the 100 Hz trajectories. Replay timing and tracking lag. |

Two important findings from the files:

- `1221b/base_in_desk.json` puts `base_link` **75.9 mm** below the desk. Reconcile that with the reported 85 mm before changing the scene.
- **All six successful pre-thread camera poses** were outside the stated calibration range. Hook 4 reached J5 = −50°. Model correlated pose-dependent errors, including cancellation between measurement and execution.

I cannot reliably estimate percentage gains yet. Also, `loop_objects.py` specifies centreline radius and wire radius. An 8 mm inner radius with 1.2 mm diameter wire implies **8.6 and 0.6 mm**, respectively.

## 2. What to search and transfer

**First, build a real-trial replay benchmark.** Reconstruct each December 21 attempt from images, fits, encoder poses and plans. I counted 20 saved fits, six without corresponding plans. Record rejection reasons and compare predicted versus observed outcomes.

1. **Pick.** `key_pick_eval.candidates()` limits rim normals to ±35°, spacing to 4 mm and in-plane tilt to the first point. Search ±90°, 2 mm spacing, both jaw signs, continuous approach rotations and pinch depths of 1–5 mm from the ends. Retain bounded IK and collision checks. Physically simulate 10–20 diverse feasible grasps per scene. Rank the best five by retention and availability of clear insertions.
2. **Hang.** Search insertion parameters and two-dimensional opening offsets. Evaluate the full bent-hook sweep against wire, pads and dangling body. `check_legs()` currently exempts finger contact with the target hook. Add explicit interference scoring there.
3. **Re-stage.** Learn which primitive produces another feasible pick, conditioned on visible geometry.
4. **In-hand state.** Estimate a small empirical error distribution initially.

Defer end-to-end RL, learned IK, another insertion classifier and wrist-only pose regression. The existing insertion scorer has no demonstrated held-out gain. Preserve the seven/five split and leave `earbuds_case` completely untouched.

## 3. Re-stage — implement the retry loop

**Fix re-observation first.** `real_pick.py` requests extra looks only when `F is not None`. In `1936/fit_03.jpg`, one view detects the ring at 0.86 and the other misses entirely. On failed fit, try a different azimuth by 30–60° and a higher view, subject to reach.

Trigger re-staging after a supported flat fit (normal elevation >60°), or a reliable fit with zero feasible grasps after expanded search. Missing masks alone are insufficient evidence.

Rank primitives:

1. **Facing ring:** pinch body across its narrow dimension, rotate yaw 60–90°, place gently near the middle of the reachable band.
2. **Flat ring:** lift body 80 mm, wait one second, lower and release 20–30 mm above its original height.
3. **Fallback:** controlled edge nudge or tilted placement. Defer tossing.

Use the body mask, desk plane and measured thickness. Verify body capture, retreat, re-observe and replan. Stop on success, two unsuccessful re-stages, lost localisation, unsafe clearance or displacement outside reach.

**I would not trust current drop probabilities.** The existing test uses privileged body geometry, and 17/18 carabiner recoveries obscure 5/25 on new bodies. Calibrate attachment friction and angular constraints first, then desk contact. Compare distributions of final angle, displacement and actual graspability.

## 4. In-hand state and hook approach

| Method | Verdict |
|---|---|
| Distribution over closure error, tilt and slip | Deploy first. |
| Fixed calibrated side camera | Best additional measurement. Borrow one for calibration if possible. |
| Show-to-camera pose | Useful with an external camera or mirror. Wrist motion alone preserves gripper-relative occlusion. |
| Jaw gap, pinch depth, threaded photos | Useful conditioning variables and diagnostics. Insufficient for full pose recovery. |

The `1928/04_after.png` and threading photos confirm severe occlusion. The green curve is a prediction.

Sample **32 perturbations per shortlisted insertion**. Transform the estimated opening into the hand frame, correct systematic bias, and maximise tenth-percentile swept clearance while requiring successful geometric threading. Apply the measured hook correction separately, then repeat hard checks. Abstain if no robust path exists.

The simulated hook is 6.2 mm tall. An ideal centred crossing leaves approximately **4.9 mm** vertical margin before tilt and obstruction. Hook 4’s 7 mm map discrepancy is consequential.

## 5. Real evaluation — 40 trials

| Order | Trials | Comparison |
|---|---:|---|
| 1 | 8 | Tag/fob × tip 0/3 × two repeats, pre-thread correction throughout. Collect side measurements if available. |
| 2 | 16 | Eight matched scene pairs, current versus expanded hang-aware grasp search. Include facing and tilted rings. |
| 3 | 8 | Four matched pairs, current versus robust insertion on graspable scenes. |
| 4 | 8 | Four flat starts per object, up to two re-stages each. |

Randomise paired order and balance hooks 4/5. Count a trial from initial overview. Success requires hanging on the intended hook for five seconds after withdrawal, without physical assistance or unintended collision. Count abstentions and manual reseating as failures. Report fit, candidate, hold, thread, retention and recovery separately. These are pilot comparisons.

## 6. One week

- **Day 1:** Real configuration and replay benchmark.
- **Day 2:** Finger/object geometry, calibration measurements and eight pilot trials.
- **Days 3–4:** Grasp search, robust insertion sweep and frozen sim comparison.
- **Day 5:** RGB re-observation and body recovery integration.
- **Days 6–7:** Remaining 32 trials and paired failure analysis.

Run one heavy simulation batch at a time and cache GPU masks.

**Tomorrow morning:** extract `real_pick.py`’s planner configuration into a shared sim/real module, replay the six fits without plans, and produce a table of how many expanded-search grasps survive each constraint. That establishes whether the next improvement needs better search or physical reorientation.