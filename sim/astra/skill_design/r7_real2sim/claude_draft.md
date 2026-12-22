# Round 7, Claude's own draft (written before reading Astra's answer)

Principle: real → sim → real, with the real arm as the judge. Update the sim only where a real gap changed an outcome. Learn only decisions the sim can predict (where to pinch, how deep, which insertion, which re-stage). Keep the IK planner for motion.

## A. Sim updates, ranked by real impact
1. **Real objects:**
   - Black keychain: split ring inner r ~8 mm, wire ~1.2 mm, tag size and mass.
   - Car key with fob.
   - Measure with calipers, a kitchen scale and photos.
   - Without these, the deep pinch where the tag blocks the ring opening cannot happen in the sim.
2. **Real stock fingers:**
   - Measured shape replaces the sim boxes. Check it by projecting into the wrist image: the fingers reach row 480.
   - Pinch depth (`--tip`) becomes a grasp variable.
3. **Real arm in the sim scene itself** (today only in real_pick's Planner): encoder limits (J6 ±120, J5 ±70), base 8.5 cm below the desk, D455 mount and intrinsics from the hand-eye, joint offsets.
4. **Error model:**
   - TCP and camera error: 2-3 mm inside the calibrated range, up to 10 mm outside.
   - Hook map error: 2-7 mm.
   - Inject these as random offsets per episode.
   - Add the pre-thread measurement as an action: sim camera, click noise ~1 px.
5. **In-hand physics:**
   - Calibrate the ring pivot friction and damping, and how the tag hangs under the fingers.
   - Method: the real gripper holds the keychain at 3-4 wrist angles, and a phone photographs it from the side.
6. **Drop physics for re-stage:** 20 real hand drops of the keychain from 5 and 10 cm. Record the landing state (flat / stand / tilt / facing the robot) and match the sim's distribution.
7. **D455 depth in the sim:**
   - Model: min-Z, noise, holes on thin wire.
   - The sim already had RGB-D hook registration (`hook_row.py`, 0 wrong indices at 1 mm noise).

## B. What to learn or search in the sim
1. **Hang-aware grasp** (first). Candidate = (position along the ring, pinch depth, approach tilt, roll). Label = pick and then hang success under the real limits and the error model. This targets the real failure directly: deep pinch 1/3, `--tip 3` 3/3.
2. **Insertion robust to the in-hand pose.** The wrist camera cannot see the ring after the grasp. So sample the in-hand pose from the sim's post-grasp distribution given the grasp, and pick the insertion with the best expected hang over the samples. Add a small retry offset after a miss.
3. **Re-stage policy** for no-candidate states (flat, facing the robot, edge-on). Primitives:
   - **Body pinch, yaw-rotate, place.** Deterministic, and fixes the facing-the-robot case.
   - **Body pinch, lift, drop from h.**
   - **Nudge.**

   Learn which primitive and parameters lead to a graspable ring. Stop after 3 re-stages, or when two in a row give the same state. Trust the drop only after item A6.
4. **Not yet:**
   - An end-to-end visuomotor policy.
   - A learned in-hand pose from wrist images (not observable).
   - Learned hook localisation (measure it instead).

## C. In-hand state
1. Model it as a distribution and make the insertion robust (no hardware).
2. A fixed external camera on the hook shelf area. It sees the in-hand ring before threading, gives automatic hung/not labels, and supports real data collection.
3. Proxies: jaw gap, pinch depth.
4. A show-to-camera pose is impossible: the camera rides on link6 with the fingers.

## D. Depth (the user's mid-turn idea): yes for hooks, obstacles and the body; weak for the ring wire
- D455 official min-Z is ~52 cm at 1280x720. Our ranges are 18 cm (hook at the pre-thread views) and 23-30 cm (looks, overview).
  - Min-Z scales with the depth focal length in pixels. My estimate: ~25 cm at 640x360 and ~16 cm at 424x240.
  - Disparity shift lowers it further.
  - Check on the real camera first.
- **Uses:**
  1. Automatic hook-tip measurement at the pre-thread pose (no clicks), or row registration as in `hook_row.py`.
  2. A desk obstacle map, so the user no longer has to clear the desk.
  3. Body and tag position for re-stage.
  4. The 1.2 mm ring wire is ~1 px at 424x240 and 25 cm, so mostly holes. Keep SAM3 RGB multi-view for the ring.

## E. Real evaluation (~35 trials)
1. **Baseline:** current pipeline (`--tip 3` + pre-thread) on hooks 3-6, 8 trials.
2. **Hang-aware grasp vs `--tip 3`:** 8 + 8, paired key placements.
3. **Depth hook tip vs clicked tip:** measured on the same runs, no extra trials.
4. **Re-stage:** 10 trials from bad placements. Success = graspable ring within 3 re-stages, then a held pick.
5. **Sim-real agreement:** replay every logged real state in the sim and compare predicted with actual outcomes.

## F. Week plan
- **Day 1:** measure objects and fingers; real depth min-Z test at 424x240 and 640x360 at hook and look distances; 20 hand drops; in-hand side photos.
- **Day 2:** sim v2 (objects, fingers, limits, camera, base, error model). Replay the 11 real picks and 8 real hangs. Does the sim reproduce the tag blocking at depth 0?
- **Day 3:** hang-aware grasp data (airslab GPU 1) and scorer; robust insertion.
- **Day 4:** re-stage primitives (rotate-place, drop) calibrated to the real drops; depth hook measurement on the real arm.
- **Day 5:** real A/B.
