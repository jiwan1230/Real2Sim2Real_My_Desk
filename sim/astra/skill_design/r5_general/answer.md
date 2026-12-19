# Round 5 — Learn the affordance, generalise the geometry

**Keep the modular approach. Learn where to grasp and which grasp will lead to a successful hang.** Represent the task geometrically, so the learned policy transfers across objects without anyone specifying their landmarks or trajectories.

The important change from your draft is that **grasp selection must account for the subsequent hang**. A successful pickup that leaves the fingers blocking the opening is a bad action.

## 1. What to build, ranked by expected gain per hour

I aggregated the 480 baseline episodes.

| Posture | Episodes reaching fit | Abstained | Picked | Privileged pick |
|---|---:|---:|---:|---:|
| Standing | 85 | 29 | 33 | 46 |
| Tilted | 81 | 29 | 25 | 31 |
| Flat | 99 | 91 | 1 | 2 |

Another 83 were undetected, 46 had unreachable looks and 86 failed to settle. Overall **59/480** succeeded. Flat loops are a separate manipulation problem. Better perception alone cannot solve them.

| Rank | Build | Estimated engineering time |
|---|---|---:|
| 1 | D1+D2, generic localisation and curve fit | 3–4 h |
| 2 | D3, curve candidates and multi-object learned scorer | 4–6 h |
| 3 | D4+D6, measured opening and geometric insertion | 3–5 h |
| 4 | Flat-loop recovery through body grasp | 3–4 h |
| 5 | Centreline network if SAM3 remains limiting | 3–5 h |

Keep D5. Reuse the existing carry planner for now, replacing object-specific distances with geometry-derived ones. Defer RRT-Connect, unknown hooks, learned insertion residuals and DAgger. Restrict D8 to modest randomisation around existing generators.

## 2. Perception

**SAM3 first, centreline network second, extreme landmarks last.** Extremes change identity with viewpoint and poorly constrain hidden arcs.

Two corrections from inspecting the actual data:

- `look_poses()` specifies TCP distance. Across the 94 saved views, median optical depth is **273 mm**, range 227–306 mm. Your 0.9–1.6 mm wire radii therefore give approximately **6–11 px diameter** at median depth.
- `loop_view_dump.py` uses privileged coarse localisation and disables calibration error. I replayed the saved masks with sampled evaluation-style hand-eye and focal-length errors. Of 24 scenes, 23 fitted. Median symmetric mean curve error was **1.52 mm**, comprising 1.38 mm on new bodies and 2.55 mm on key bodies. Six fits had maximum errors above 8 mm. Small sample, simulated cameras.

My implementation:

1. Top-camera desk subtraction and connected depth components generate object proposals. Rank using SAM3 `loop` evidence and reachability. Inspect multiple proposals when ambiguous.
2. Extract subpixel mask ridges, retaining local width estimates. Raw mask pixels bias the fit toward thick visible regions.
3. Keep Fourier order 4, six normals, triangulated mask centroids and the 4 px cap. Initialise scale from projected extents. Use a bilinearly sampled distance transform forward and nearest projected segments backward.
4. Fix `loop_fit.py`'s robust loss. It applies Huber **after** dividing residuals by √N, making the nominal 2 px transition approximately 40 px for 400 observations. Robustify in pixel units before normalisation.
5. Return per-arc observation support and uncertainty. Reject unsupported pinch regions even when global RMS is low.

If needed, reuse ResNet-18 with one dense centreline heatmap and one visibility channel. Train on 5–10k randomised renders with occlusion, distractors and lighting variation. Target median error below 1.5 mm with calibration enabled. I would not promise submillimetre real-world accuracy.

## 3. One learned grasp policy

Sample 24 arc-length positions, both closing signs and three approach rotations. Prune geometrically, then execute up to 20 diverse candidates per scene.

Retain the existing finger-box and swept-clearance features. Add local curvature, supported arc length, height, estimated wire thickness, opposite-wire clearance, body extent and lever arm, and **remaining usable opening after finger occlusion**.

Train one HistGB classifier on clean lift plus one-second retention. For the best 2–3 candidates per scene, collect hang outcomes and train a second conditional scorer. Rank by

\[
P(\mathrm{hold}\mid g,x)\,P(\mathrm{hang}\mid\mathrm{hold},g,x).
\]

Use estimated geometry only. Exclude variant ID, simulator mass, joint type, true posture, privileged geometry and execution diagnostics unavailable before action.

Start with **7 training variants × 80 scenes × 20 candidates ≈ 11,200 rollouts**. Benchmark 100 rollouts before committing to that budget. Cache perception once per scene.

For flat loops, add a body-grasp action that exposes the opening. A rigid object can potentially go directly to hanging. For articulated objects, try reorientation and re-observation.

## 4. Threading and the dangling body

D1 needs an attachment estimate, body envelope and uncertainty in addition to \(C\).

Refit the previously estimated shape in the TCP frame after lifting. Estimate its rigid pose first, keeping shape fixed. A wrist camera moving with the grasp provides little additional parallax, so use the independent top view when necessary.

Choose the insertion point that maximises clearance inside the polygon after accounting for wire thickness, projected hook cross-section, fingers and uncertainty. Check the complete bent-hook sweep and withdrawal.

For articulated bodies, start with acceleration-limited transport, a conservative swing envelope and settling before insertion. Mass primarily changes grasp loading and slip. Estimate motion from successive observations. Rigid bodies require the entire transformed body envelope throughout insertion.

**The power bank can hang.** I tested its actual MJCF against the isolated shelf in MuJoCo. With the long axis vertical, loop centre at z = 344 mm and horizontal insertion to x = 653 mm, all six hooks retained it for five seconds after release. Minimum sampled clearance was only **1.50 mm**, against the tray. This establishes object feasibility. Gripper access remains unverified.

## 5. What earns a generalisation claim

Train on key, small, big, oval, heavy box, cylinder and light tag. Hold out D-ring, carabiner, disc, rigid cylinder and flat box. Reserve the new case as a genuinely untouched final test.

Run 40 fresh matched drops per variant. Report:

- All-drop success, settled-scene success, detection, grasp, conditional hang and five-second retention.
- Per-variant and posture-stratified results, macro-average, held-out gap and binomial intervals.
- Fixed ranking versus learned ranking versus best executed candidate, with identical perception and collision checks.

My proposed milestones are **≥50% held-out standing/tilted pick, ≥70% conditional hang, ≤15 percentage-point generalisation gap**, and ≥10 points improvement from learning over fixed ranking. These are targets, not forecasts. Report flat performance independently.

Important audit finding: `key_hang_eval.py` branch F still uses simulator truth for the in-hand measurement and excludes hook 3. Correct both before claiming fully perceived six-hook hanging.

## 6. Today’s order and delegation

Morning: freeze splits, implement generic localisation and curve candidates. Afternoon: launch scorer data collection on 12–16 workers, train the centreline model concurrently if needed. Evening: integrate in-hand estimation and insertion. Day two: flat recovery and frozen evaluation.

**Delegate `loop_grasp.py` to me.**

```python
propose(curve_xyz, wire_radius, arc_confidence,
        body_xyz, desk_plane, finger_boxes,
        occupancy, max_candidates=40) -> list[Grasp]
```

Each grasp returns TCP pose, approach, aperture, feature vector and remaining opening clearance. Pure NumPy/SciPy, independent of MuJoCo and object identity.

Acceptance tests cover all 12 generated outlines, rigid-transform equivariance with gravity transformed, cyclic shift and reversal invariance, circle compatibility with existing top grasps, desk/finger collision rejection, and safe abstention when no accessible arc exists.

**The research contribution is a learned, object-independent action-selection policy over perceived loop geometry.** Demonstrate transfer there first. End-to-end policy distillation can follow once the expert reliably succeeds across objects.