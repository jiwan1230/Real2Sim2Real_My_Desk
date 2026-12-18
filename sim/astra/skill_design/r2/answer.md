# Round 2 — Run the key experiment, with three geometric corrections

**Go ahead with the proposed dataset and ResNet-18.** Change the landmark definitions, use constrained multi-view reconstruction, and validate the observation geometry before generating training data.

## 1. Generality — key first, shared grasp model second

The key is an excellent test of precision manipulation. Training across 16 objects immediately would confound perception, grasp selection, contact physics and task compatibility.

Make the **interface** general now. Each grasp estimator returns ranked candidates containing TCP pose, opening width, approach direction, confidence and intended contact region. The existing planner selects among feasible candidates.

The first general version should be:

- **Input:** wrist RGB-D, target mask, calibrated desk-relative height.
- **Output:** dense grasp quality, closing angle `(sin 2θ, cos 2θ)`, width and contact height for vertical parallel-jaw grasps.
- **Labels:** generate antipodal candidates analytically, then execute sampled candidates in simulation. Score sustained lift, slip and collision under randomized physics.
- **Evaluation:** hold out entire object identities.

Train across ordinary rigid objects first. Retain functional grasp estimators for rings, handles and articulated parts where *which part you grasp* determines downstream feasibility. Eventually share the visual backbone.

## 2. Thin-wire reconstruction — constrained two-view fitting

**Use two calibrated RGB views and known ring geometry.** Use fob depth as a weak prior. Skip learned depth offsets.

Three corrections to your proposal:

1. **The hinge is not necessarily antipodal to the top.** `key_assembly` allows the ring to swing in its plane. The expert defines the top using gravity projected into that plane. Your midpoint estimator therefore introduces systematic error.
2. **Image-x ordering can break correspondence** across viewpoints. Define the lateral diameter perpendicular to projected gravity within the ring plane. Treat its endpoints as an unordered pair and test both assignments.
3. **Fit the circle jointly.** Optimize centre and unit normal against both views’ heatmaps using the known 11.5 mm radius, robust reprojection loss and visibility weights. Derive the grasp point exactly as `piper_hang_demo.py` does. Keep the hinge as an auxiliary landmark.

Use subpixel heatmap decoding. Visibility should test the local projected wire surface, allowing for its 0.9 mm radius. Filter segmentation by `mjOBJ_GEOM` before indexing geom metadata.

A 30–40 mm baseline may be marginal. At 250 mm optical range, 35 mm baseline and 915 px focal length, one pixel of disparity error means approximately **2 mm depth error**. Test 35, 60 and 90 mm baselines, measuring actual camera-centre separation and ray angles.

## 3. Targets — register fixtures, observe movable objects

**Shelf:** register a rigid fiducial board once, measure hook transforms relative to it, and periodically check registration. Use top RGB for occupancy and wrist RGB for ring-in-gripper estimation. Treat the previous pixel counts as approximate evidence from one trajectory. Reserve the rear RealSense for registration failures, occlusion or independent insertion verification.

**Movable targets:** start with top RGB-D and mask. Fit the tumbler’s rim circle and opening plane, or the notebook’s top plane and usable support polygon. Return geometry, uncertainty and clearance.

Acquire an additional wrist view when uncertainty consumes the placement clearance, preferably **before picking**.

For safe observation:

- Sample poses 200–350 mm from the target, 35–65° elevation, multiple azimuths.
- Reject IK failures, joint-limit violations, occluded views and swept-path collisions, including camera housing and payload.
- Enforce desk clearance and inflate reconstructed obstacles by localization uncertainty.
- Rank remaining candidates by expected visible target geometry, angular diversity and travel distance.

Use the rear camera when no safe wrist view exists.

## 4. Robot data to retain from every execution

| Stream | Rate | Fields |
|---|---:|---|
| Top + wrist RGB | 20 Hz | 640×360 each, H.264, timestamps |
| Depth | 5 Hz | 320×180, uint16 millimetres, compressed |
| Robot state | 100 Hz | Joint positions/velocities, TCP pose, gripper width/force |
| Commands | Every control update | Joint targets, TCP targets, gripper commands, controller mode |
| Task | On change | Object, goal, phase, retries, outcome, failure reason |
| Teacher | 20 Hz | Object/link poses, landmarks, contacts, expert targets, privileged state |
| Metadata | Per episode | Calibration, units, seed, model/controller versions, timebase |

Save native-resolution wrist crops at critical phases. Preserve observation-to-command timing and episode boundaries for action chunking. Separate teacher fields from policy inputs.

At 2 Mbps per RGB stream, 1,000 thirty-second episodes cost approximately **15 GB for RGB alone**. Measure compressed depth on 20 episodes, cap the initial execution archive at 30 GB, and retain failures with explicit labels.

## 5. Changes before starting

- **Run a 100-scene geometry-only pilot.** Inject 0–3 px landmark noise, calibration perturbations and occlusions. Measure reconstruction errors before training.
- **Check crop coverage.** `camera_rig.py` aims at the privileged ring top. Your coarse centroid includes the tag and fob. Measure ring containment after all jitter and enlarge the source crop accordingly.
- Generate four views as two realistic pairs. Teleport only to reachable, collision-free configurations. Verify settling by velocity.
- Report expert rejection rate separately. Count perception abstentions as failures. Evaluate axis error modulo 180°.
- Preserve round-1 lift thresholds. Separate carried-tag contact with the cloth from robot collisions.

**Start with the geometry pilot.** If perfect landmarks cannot meet the 2 mm median / 4 mm P95 target under realistic calibration errors, fix the observation geometry before spending time training.