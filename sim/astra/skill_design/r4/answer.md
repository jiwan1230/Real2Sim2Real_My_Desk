# Round 4 — Keep the ring pinch, build explicit recovery

**Approve A with changes, strengthen B, deprioritize C.** The biggest new risk is whether the real key can be reliably brought into a pinchable configuration.

My ranked priorities are

1. Establish realistic grasp and articulation physics.
2. Remove privileged perception and planning inputs.
3. Implement observable failure constraints and recovery.
4. Establish the hanging error budget.
5. Develop active ring repositioning.

## 1. S1 — Re-stage the fob, then inspect the ring

**Do not assume lowering leaves the ring standing.** On desk contact, continued lowering compresses an articulated mechanism. Small lateral offsets, tag contact and slot friction determine which way it folds. Higher friction can also prevent a folded ring from unfolding during lifting.

Two modeling corrections before testing:

- The slot is 10.5 mm above the fob bottom. A perfectly horizontal ring through that fixed pivot cannot lie flush on the desk. Allow realistic slot play or accept inclined resting configurations.
- MuJoCo normally excludes parent–child collisions. Your current ring can consequently pass through the housing. Add explicit ring–housing collision pairs away from the slot. [MuJoCo collision filtering](https://mujoco.readthedocs.io/en/stable/computation/index.html)

For a 2 g ring, gravity supplies at most \(0.002(9.81)(0.0115)=2.26\times10^{-4}\) Nm about the slot, before tag loading.

**Initial flip `frictionloss` sweep:** log-uniform \(10^{-5}\)–\(10^{-3}\) Nm, plus zero and \(2\times10^{-3}\) stress cases. This is an experimental prior. Measure breakaway angles on the real assembly, with and without the tag.

Rank the strategies:

1. Pinch any exposed wire with sufficient opposing-pad clearance, including inclined rings.
2. Fob grasp, lift 60 mm, settle, place at 0.31 m, inspect again. Test a small horizontal motion during lowering to bias folding.
3. Controlled fingertip sweep against the exposed ring edge, using the desk as support. Test separately for desk-side and fob-top rings.
4. Add a small passive staging fixture if free-space repositioning remains unreliable.

Run 100 trials per initial configuration per strategy. Score subsequent successful pinch-and-lift, not simply upright appearance.

**C:** The straightforward fob-above-ring approach is effectively blocked. The XML leaves only **6.9 mm** between the rounded tip crown and tray underside. Even the fob thickness is 14 mm. An articulated sideways threading maneuver might exist, but I would defer it.

## 2. Failure constraints and recovery

Use ReKep’s stage semantics with explicit **PASS / FAIL / UNKNOWN** observations. Occlusion produces UNKNOWN.

| Constraint | Observation | Initial threshold |
|---|---|---|
| Grasp acquired | Wrist fob co-motion and measured jaw gap | 15 mm test lift, 200 ms settle |
| Held | Ring centre and normal relative to measured TCP | Drift <3 mm, <10° |
| Supported orientation | Fob centre relative to signed ring plane | Remains on planned lower side during tilt |
| Target valid | Registered hook index and occupancy | Same index, unoccupied |
| Hung | Independent rear view after withdrawal | Ring supported on selected hook for 5 s |

Activate held constraints **after acquisition**, deactivate on intentional release. In S1 monitor the fob relative to the jaws instead.

**Train a separate in-hand landmark head.** Wrist RGB, native-resolution finger crop, 20–30 Hz. Predict visible rim samples, slot, fob ends, disc centre and visibility. Fit the known circle with a closure-pose prior. Use calibrated finger geometry and measured FK. The fob centroid alone cannot distinguish normal articulation from slipping.

Use rear RGB-D for independent inspection when the wrist loses observability. Your contact sheet makes continuous wrist-only ring reconstruction doubtful.

**Prediction rule:** At 20 Hz, fit a robust velocity over the last 250 ms of confident TCP-relative ring displacement. If outward slip exceeds 4 mm/s and predicted displacement 300 ms ahead exceeds 3 mm, decelerate and inspect. Require three consecutive observations. Recalibrate against stationary jitter.

- Missed grasp → retract, S2.
- Still held but shifted → inspect, recompute insertion, resume only if stable.
- Confirmed drop → stop, localize again, S0. Reject inaccessible landings.
- UNKNOWN for 250 ms → controlled pause and independent inspection.
- Three failed attempts → stop and report.

Test 200 clean and 300 disturbed episodes with missed pinches, progressive force reduction, impulses, camera occlusions and delayed observations. Target P95 drop detection <200 ms, <0.05 false alarms/clean episode, ≥80% recovery among reachable drops. Report unconditional recovery too.

## 3. The 45 g pinch — encouraging preliminary result

I ran four privileged hook-5 simulations with **45 g fob, 2 g ring, 10 g tag**, retaining the existing single hinge.

| Squeeze command | Contact model | Measured N/pad after lift | Retained |
|---:|---|---:|---|
| 6 N | 4 | 3.13 | Yes |
| 8 N | 4 | 4.12 | Yes |
| 10 N | 4 | 5.00 | Yes |
| 10 N | 3 | 5.00 | Yes |

These are single deterministic runs. The 10 N `condim=3` run had 2.6 mm lateral tip error versus 0.36 mm with `condim=4`.

**Important:** Your wire radius is 0.9 mm, diameter **1.8 mm**. Measured simulated gap was 1.78–1.79 mm. Calibrate real compressed-pad gap against empty closure.

Use `condim=4` for rubber pads, `3` as a conservative comparison. Avoid `6` unless measured rolling resistance warrants it. Your effective torsional coefficient is currently **5 mm**, potentially optimistic. Sweep 0.1–5 mm using explicit contact pairs. [MuJoCo friction definitions](https://mujoco.readthedocs.io/en/stable/computation/index.html)

Test 35/45/55 g, 6/8/10 N, accelerations 0.2/0.5/1 m/s². Preserve lower-finger support throughout rotation. Measure real pull-out force and twisting torque before selecting parameters.

## 4. Hook identity and runtime perception

**B needs an absolute reference.** Mount an asymmetric ChArUco board rigidly beside the row. Register measured hook transforms using the rear camera. Count from the marked end. Treat occupied hook 3 as corroboration only.

- Freeze target identity before pickup.
- Reject ambiguous registration. Never switch to the nearest detected hook.
- Use ±15 mm for association, then require approximately 2 mm registration uncertainty before insertion, pending the error budget.
- Align laterally outside the shelf, settle swing, then approach along the scripted path. Avoid sideways travel among hooks.

A centred disc leaves 5.4 mm within its half-pitch corridor. Track its actual swept envelope, including clasp offset. Prefer hook 5 initially.

For S0 use SAM3 plus robust housing-shape fitting and depth, resolve yaw ambiguity from the slot. Maintain a calibrated desk plane refined by RANSAC. Replace `Arm.near()`’s privileged scene geometry with measured occupancy and calibrated fixtures. Remove the least-crowded fallback.

## 5. Next 48 hours

**Day 1:** Restart wide training, batch 32, 30 epochs. The log shows 5,408 training views and one completed epoch before validation OOM. Run paired 200-scene wide evaluations. Concurrently run the corrected 100-scene A–E hanging budget with 8–12 workers. Benchmark SAM3 on 100 saved top views.

**Day 2:** Add flip physics, remove `random_scene()`’s upright-only rejection, run staging trials and collect disturbed in-hand sequences.

**Delegate first:** `key_monitor.py`, a pure timestamped constraint monitor.

`update(stage, timestamp, tcp, jaw_gap, ring_est, fob_est, hook_est) → status, reason, recovery_stage, predicted_slip`

Acceptance tests cover missed grasp, stable carry, normal pendulum motion, progressive slip, sudden drop, prolonged occlusion, wrong hook and intentional release. Require deterministic replay, no MuJoCo imports, and identical decisions when evaluator truth is removed.