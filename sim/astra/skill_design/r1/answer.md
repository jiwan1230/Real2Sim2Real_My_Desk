# Recommendation: learn perception and local correction, script the manipulation

Your existing MuJoCo expert is already a valuable asset. **Keep its motion planning, grasp logic, collision checking and threading geometry. Train neural networks to replace its privileged observations.** Introduce learned motion corrections only where measured failures justify them.

I would build the first version around the car key. It exposes the difficult problems of articulated objects, grasp stability, occlusion and precise placement while giving you a working expert for comparison.

## 1. Architecture

Use a finite-state machine with explicit failure transitions. Run visual estimation at 10 Hz, with a separate higher-rate trajectory controller. Astra stays offline for development, data analysis and generating new experts.

| Skill | Implementation | Interface and success check |
|---|---|---|
| **1. Find object** | Foundation model, then tracking | `text + top RGB-D → object ID, bounding box, mask, coarse XYZ`. Start with YOLOE. Reject ambiguous detections or inconsistent depth. |
| **2. Estimate grasp** | Learned keypoints + analytic geometry | `wrist RGB + coarse pose + camera calibration → grasp SE(3), confidence`. Move to the existing 45° observation pose. Estimate ring centre, top wire, axis and fob orientation. Require feasible IK and a collision-free carry plan. |
| **3. Pick** | Scripted, visually corrected | `grasp pose → held object, estimated object-in-TCP transform`. Refine at pre-grasp, descend, close, lift 60 mm and settle. Verify using gripper width and visual co-motion of the object. Retry from observation on failure. |
| **4. Locate target** | Calibrated geometry + learned refinement | `target ID + held-object state → target frame, relative alignment, uncertainty`. Register the fixed shelf once using ChArUco or a rigid fiducial. Estimate which hooks are occupied. Reobserve the held ring before insertion. |
| **5. Place / hang** | Analytic trajectory + bounded visual servo | `relative alignment → corrected waypoints → release → verification`. Preserve the expert’s 30° orientation and threading path. Verify the key remains on the intended hook after retreat and five seconds. |

Every skill returns a timestamped estimate in a common robot-base frame, uncertainty, status and failure reason. Keep simulator truth exclusively in the teacher and evaluator.

### Three important corrections to your sketch

**A mask is insufficient for grasping.** The key mask includes the fob, ring and tag. Its centroid is almost exactly the wrong place for your grasp. Define object-specific functional landmarks.

**Depth alone cannot protect the desk.** Calibrate a desk plane in robot coordinates. Enforce minimum fingertip height using FK, measured finger geometry and a conservative uncertainty margin. Use depth for obstacle detection and plane refinement.

**Plan the destination before picking.** Your expert already chooses finger-closing direction and whether to slide the key based on the carry trajectory. Preserve this. A locally successful grasp can make the destination unreachable.

### Which camera should guide hanging?

I replayed your hook-5 expert with `camera_rig.py` and measured visible pixels using individual MuJoCo geoms at 1280×720.

| Phase | Wrist ring | Wrist hook end | Top hook end |
|---|---:|---:|---:|
| Pre-grasp | 1,678 | 0 | 84 |
| After lift | 1,245 | 0 | 84 |
| 30 mm before entry | 862 | 0 | 84 |
| At entry | 864 | 0 | 84 |
| At bend | 867 | 1,093 | 84 |

The wrist sees part of the inclined hook during entry, but its rounded end is occluded. This is one successful simulated trajectory.

**Use the wrist to observe the held ring and the fixed camera to localize the shelf.** Mount the spare RealSense obliquely toward the hooks if calibration and visibility tests show the top view is insufficient.

## 2. What to learn

Start with two small supervised perception models.

| Model | Inputs → outputs | Training |
|---|---|---|
| **Grasp landmark network** | 256×256 wrist RGB crop → heatmaps for ring centre, top wire, hinge, fob ends, plus visibility and ring-axis orientation | ResNet-18 + lightweight upsampling head, approximately 13M parameters. Gaussian heatmap MSE, visibility BCE, orientation cosine loss modulo 180°. |
| **In-hand alignment network** | 256×256 wrist RGB crop including fingers → ring centre and visible rim landmarks, visibility | Same architecture. Fit the known ring geometry with calibrated projection and a prior from the gripper frame. |

Use a shared architecture with separate checkpoints initially. Both should comfortably fit 6 GB with mixed precision and batch size 8–16.

Recover metric geometry analytically from calibrated views, known dimensions and joint state. If monocular geometry is ambiguous, acquire a second view. Avoid treating a thin wire's depth pixel as its reliable 3D position.

For hanging, compute the desired TCP pose from the estimated ring-in-TCP transform and the desired ring pose. Apply small bounded corrections, initially ≤2 mm and ≤2° per update, with settling before entry.

**My learning choice is privileged-state supervision followed by geometric control.** Skip ACT, diffusion policies, RL and action distillation initially. They introduce additional failure modes when you already have the correct motion structure.

Later, if systematic insertion errors remain observable, train a small residual MLP on relative landmark errors, proprioception and phase to predict bounded TCP corrections using Huber loss against expert corrections.

## 3. Simulation data collection

Modify `piper_hang_demo.py` into a phase-addressable generator. Save restorable simulator snapshots at observation, pre-grasp, lift, carry and pre-insertion. Branch many examples from each snapshot.

This avoids repeatedly paying for a complete trajectory and expensive IK restarts.

### Initial dataset budget

| Data | Quantity | Purpose |
|---|---:|---|
| Randomized key scenes | 2,000 scenes × 4 views | Grasp perception |
| Pick attempts | 500 | Grasp and lift validation |
| In-hand / hook branches | 2,000 × 4 views | Alignment perception |
| Complete executions | 100–200 | End-to-end evaluation and failure discovery |

Start with these proposed randomization ranges, then replace them with measured real distributions.

- **Scene:** key XY ±50 mm, yaw ±60°, nearby free objects ±20 mm. Randomize hinge and tag, settle physics, and label ungraspable configurations.
- **Observation:** TCP translation ±15 mm, rotation ±8°, camera extrinsics ±2 mm/±1°, focal length ±2%.
- **Contact:** friction ×0.7–1.3, mass ×0.8–1.2, actuator gains ×0.8–1.2, simulated observation delay 0–100 ms.
- **Appearance:** illumination ×0.5–1.5, light direction, desk textures, exposure, white balance, shadows and mild blur.
- **Insertion:** lateral/vertical offsets ±8 mm, angular errors ±8°, physically generated partial grasps and slip.

Make approximately 30% of examples difficult or failed attempts. Include empty grasps, incorrect ring orientation, occlusions, missed hooks and premature release. Preserve failure labels. Script recovery as retreat, reobserve, replan, retry or abort.

**Use DAgger-style collection after the first model.** Execute the learned perception stack for 200 attempts, save states where estimates drift or confidence fails, relabel from simulator truth and retrain. Two iterations should reveal whether coverage is improving.

### Record

- At **10 Hz**, synchronized camera observations, calibration, joint positions/velocities, TCP, gripper opening, commanded action and skill phase.
- At **100 Hz**, compact robot and contact telemetry for diagnosing failures.
- Separately, privileged body transforms, ring pose, projected landmarks, visibility, contacts, expert targets, success and randomization seed.

Render at native resolution for precision-critical examples, then store 256–384 px crops with updated intrinsics. Use 320×240 RGB for coarse observations where sufficient. Save sparse full-resolution reference frames and simulator snapshots. Target under 15 GB initially.

Split by scene seed and episode, never randomly by adjacent frames.

## 4. Closing the sim-to-real gap

**Use GT segmentation for labels and initial crop generation. Deploy with predicted detections.**

Train with bounding-box jitter ±15%, mask erosion/dilation, missing regions and distractors. Prefer RGB crops without mask multiplication so segmentation errors cannot erase the ring. Evaluate separately with actual YOLOE detections. SAM3 can be evaluated later as an interchangeable detector.

Simulate depth holes, edge bleeding, range-dependent noise and invalid thin-object depth. Measure these distributions with your actual cameras before final training.

For real data:

1. Install the intended gripper and D435i. Calibrate intrinsics, hand-eye, desk plane and TCP.
2. Collect 300–500 real observation images across varied poses and lighting. Manually annotate functional landmarks.
3. Fine-tune using approximately 25% real and 75% simulated samples initially.
4. Collect 50–100 real pick attempts, including failures, then supervised hanging attempts.

Use Pika Sense for demonstrations, difficult recoveries and discovering feasible motions. Keep Pika data as a separate embodiment until TCP, finger geometry, camera transforms and command semantics are reconciled.

## 5. First experiment today — ring localization to successful lift

**Do this before training any hanging policy.**

1. Generate 1,000 settled key configurations, initially XY ±25 mm and yaw ±30°, with four perturbed wrist views each.
2. Restrict the first benchmark to upright, graspable rings. Use noisy privileged coarse localization to isolate the fine-perception problem.
3. Train the grasp network for 20 epochs, batch 16, AdamW, learning rate 0.0003, mixed precision.
4. Run 100 held-out simulated picks using predicted landmarks, with identical seeds for the privileged baseline.

At your measured 80 ms rendering cost, 4,000 complete camera observations cost about **5.3 minutes of rendering alone**. Cache reachable observation configurations and warm-start IK. Budget 2–3 hours including training and evaluation, subject to measured generator throughput.

**Pass criteria**

- Median top-wire position error ≤2 mm, 95th percentile ≤4 mm.
- Median closing-axis error ≤5°.
- At least 85/100 successful 60 mm lifts held for two seconds, within 10 percentage points of the privileged baseline.
- Zero unintended finger–desk contacts. Count rejected attempts as failures.

Then replace coarse localization with YOLOE and measure the performance drop.

## 6. Top five risks

| Risk | Early detection |
|---|---|
| Gripper/contact mismatch | Perform 20 real wire-pinching and lift tests. Measure slip and compare with simulated 10 N behavior. |
| Calibration and servo error | Measure repeated TCP positioning against known landmarks at both desk and shelf, stationary and moving. |
| Ring and hook occlusion | Generate per-phase visibility statistics across all five available hooks. Check real images before committing to a camera arrangement. |
| Synthetic appearance overfitting | Maintain an untouched real landmark test set. Compare simulated and real metric errors weekly. |
| Expert fragility | Sweep pose and contact perturbations using privileged control first. Track unintended contacts separately. My successful hook-5 replay still registered contact with the lens cloth. |

The workstation becomes valuable when scaling randomized data generation, multi-object training and residual-policy experiments. **The immediate bottleneck is establishing whether camera observations can replace the expert's privileged geometry accurately enough.** Your laptop is sufficient to answer that first.