# Round 3 — Learn perception, collect complete skill executions

**Your 92/98 versus 92/98 result changes the priority.** The narrow pick is now limited by manipulation planning. The wide pick remains perception-limited. Keep those failure modes separate.

## 1. Hanging — register the shelf, predict the held geometry, measure slip

**Do not build a wrist-based hook visual servo.** Your contact sheet shows that simultaneous visibility arrives too late to guide entry.

### A. Perception architecture, ranked

1. **Shelf registration.** Mount a ChArUco board rigidly on the shelf. Measure each hook's tip and bend relative to it once. Use the rear RealSense to register the board in robot coordinates before picking and confirm occupancy immediately before approach. Use RGB geometry for precision and depth for obstacle clearance.
2. **Ring-in-hand prediction.** Transform the pre-grasp estimated ring centre and axis into the TCP frame using measured FK at closure. Propagate that transform through the carry. Estimate fob side using the signed distance of the observed fob centre from the fitted ring plane. Preserve the normal-sign convention through grasp selection.
3. **Independent held-object inspection.** If slip proves significant, introduce a settled inspection pose visible obliquely from the rear camera, fingers and ring exposed. Fit the known circle relative to the observed fingers. This is where I would spend the **one additional learned estimator** if classical edge fitting fails.

Your tilted grasps make step 2 particularly important. A 30° tilt shifts the nominal TCP-frame ring centre by about 6 mm compared with the vertical grasp, even without slip.

Keep the scripted threading trajectory. Recompute TCP waypoints from estimated held geometry, settle before entry, and verify placement from the rear camera after retreat.

### B. Perturbations

Start with these engineering stress tests, then replace them with measured real distributions.

| Source | Initial perturbation |
|---|---|
| Shelf registration | 1, 2, 4 mm translation and 0.2°, 0.5°, 1° rotation about board centre |
| Individual hook manufacturing error | ±1 mm |
| Hand-eye calibration | Your existing shared error |
| Pinch placement | Actual perceived grasps, including tilted candidates |
| Slip | Friction ×0.6–1.4, squeeze 6–10 N, payload mass ±20%, varied carry acceleration |

Keep registration errors fixed throughout an episode. Generate slip through dynamics. Separately sweep synthetic held-transform estimation errors to measure insertion tolerance.

### C. Tonight's decisive experiment

Save 100 successful post-lift snapshots, balanced across five hooks and grasp tilts. Run paired branches.

| Branch | Shelf | Ring-in-hand |
|---|---|---|
| A | Truth | Truth |
| B | Perturbed map | Truth |
| C | Truth | Predicted at closure |
| D | Perturbed map | Predicted at closure |
| E | Perturbed map | Truth refreshed before entry |

E measures the potential value of inspection.

Record entry-relative XYZ error, axis error, slip during carry, threading before release, tray collision and correct-hook retention five seconds after retreat. Transform the existing `hung()` test into shelf coordinates when perturbing shelf pose.

**Pass:** ≥85/100 retained, within five percentage points of A, zero unintended hard collisions. Count abstentions. If E substantially beats D, build inspection. If B fails, improve registration first.

## 2. Crowded rings — push the fob

Remove `pick()`'s least-crowded fallback.

Trigger repositioning when every otherwise feasible pinch violates the 10 mm swept clearance, including camera housing and subsequent lift.

- Estimate the tumbler footprint and fob outline from top RGB-D.
- Sample 20–50 mm planar translations away from the obstacle.
- Push the solid fob near its centre with closed fingers, contacting its side above the desk. Avoid the ring and tag.
- Reject candidates whose pusher approach or predicted object sweep intersects inflated obstacles.
- Retract, settle, re-perceive and replan. Allow two pushes.

If the obstacle blocks access to the required pushing face, abstain. Test the six failures first, then 100 randomized crowded scenes. Score eventual lift and unintended object displacement.

## 3. Outside the workspace — distinguish observation from manipulation

Use this priority order.

1. **Pinch reachable, look unreachable:** try top/rear stereo or an asymmetric, steeper wrist observation. Validate reconstruction accuracy.
2. **Pinch unreachable:** use the same fob-push primitive toward a preferred radius of 0.30–0.32 m, provided the pushing trajectory is reachable.
3. **Neither reachable:** reject or relocate the robot base.

Build an offline XY × yaw feasibility map for observation, pinch, push and carry independently. Treat 0.36 m as an observation envelope until pinch feasibility is demonstrated.

## 4. How to collect the robot's training data

| Stage | Collect | Learn |
|---|---|---|
| **Now** | Wide scenes, occlusions, failed fits, rejected looks, detector crops | Robust ring perception and uncertainty |
| **Next** | 500–1,000 paired pick/hang executions, perturbations, pushes, failures | Placement tolerance, inspection necessity, recovery selection |
| **Real pilot** | 300–500 annotated images, 20 slip tests, 50–100 supervised picks, then hangs | Calibration distributions, perception fine-tuning, contact-model corrections |
| **Scale** | Thousands of successful multi-object skill episodes plus corrective demonstrations | Shared grasp model, action imitation and recovery policies |

Keep your existing logger. Add native-resolution critical crops, rear-camera observations, candidate rejection reasons, estimated transforms with uncertainty, intervention boundaries and restorable snapshots. At 13 MB/pick, 1,000 picks cost approximately 13 GB.

**Start perception DAgger now.** Run the wide model, collect learner-induced failures and confidently wrong predictions, relabel with simulator truth, retrain. Low reprojection RMS alone cannot detect mutually consistent wrong landmarks.

**Start action DAgger after behavioral cloning.** Query the expert from states visited by the learned controller. Use real PiPER teleoperation for difficult recoveries, keeping Pika embodiment differences explicit.

**End-to-end IL becomes worthwhile** once several thousand diverse successful episodes exist across multiple skills, with meaningful recovery coverage. Benchmark a goal-conditioned ACT policy against the modular stack on unseen scenes, including collision and recovery rates.

Keep geometry, diagnostics, small networks and real calibration on the laptop. Move parallel simulation generation, large archives, multi-object training and ACT experiments to the workstation. The immediate priority is establishing the hanging error budget.