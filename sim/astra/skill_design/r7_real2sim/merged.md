# Round 7 merged plan (Claude draft + Astra answer, 2026-12-22)

## Verified Astra claims
- All 6 pre-thread views (1928, 1936) were outside the hand-eye calibrated range (J2 90-106, J5 -50..+47). The check still worked, because measurement and threading share the pose error. The sim error model must keep that correlation.
- 20 real fits, 14 plans: 6 fits never got a plan.
- `LOOP_RIM_DEG` 35, `LOOP_RIM_STEP` 4 mm, `LOOP_RIM_N` 7 cap the pick candidates.
- real_pick relooks only when a fit exists (line 1217). A failed fit gives up (1936 fit_03: one view 0.86, the other 0 masks).
- The base sits 75.9 mm below the desk (base_in_desk.json). The 85 mm in my brief was the user's earlier estimate.
- `check_legs` exempts finger contact with the target hook.

## Agreed by both
- Put the real arm configuration into the sim itself: limits, base, D455 mount, offsets, finger floor.
- Model the real fingers, split ring, tag and fob.
- Add pose-dependent error with the pre-thread measurement in the loop.
- Treat the in-hand pose as a distribution and make the insertion robust (tenth-percentile swept clearance, 32 samples). A fixed external camera is the best extra sensor; a show-to-camera pose is useless with the wrist camera only.
- Re-stage:
  - Facing ring: body pinch, yaw rotate, place.
  - Flat ring: lift 80 mm, lower, release 20-30 mm up.
  - Stop after 2 re-stages.
  - Do not trust the current drop physics before calibrating it.
- Defer: end-to-end policy, learned IK, wrist-only in-hand regression, another insertion classifier.

## Where they differ, and the pick
- **Pick side:** Astra says expand the candidate search and check it with physics: ±90° rim normals, 2 mm spacing, both signs, pinch depth 1-5 mm, 10-20 physics checks per scene. I said learn a hang-aware grasp scorer. Pick: search first (cheaper; no learned model to validate); learn only if the search is too slow on the real arm.
- **Depth:** only mine (Astra got the brief before the user's depth remark).
  - D455 official min-Z is ~52 cm at 1280x720. Our ranges are 18-30 cm, so lower the depth resolution (estimated ~16 cm at 424x240) or use disparity shift.
  - Use it for hook tips and the hook row (no clicks), the desk obstacle map and the body position for re-stage. Keep SAM3 RGB for the 1.2 mm ring wire.
- **Order:** Astra adds the hook swept-interference scoring and execution-dynamics logging. I add 20 hand drops plus phone side photos of the held keychain as day-1 calibration data.

## Merged order
0. **No arm, half a day.**
   - A shared sim/real config module.
   - A replay benchmark of every real attempt (20 fits, 8 hangs).
   - A table of the 6 no-plan fits: how many expanded-search grasps survive each constraint. This decides search vs re-stage.
1. **Quick real fix:** after a failed fit, relook from another azimuth (30-60°) or a higher view.
2. **Measurements:**
   - Calipers and scale for the objects and fingers.
   - Depth min-Z test on the real camera (no arm motion).
   - 20 hand drops.
   - Side photos of the held key.
   - Optional external camera.
3. **Sim v2:** objects, fingers, error model with correlation, D455 depth.
4. **Search in the sim:** expanded hang-aware grasp search (pinch depth included); robust insertion with finger and body interference against the target hook.
5. **Re-stage:** rotate-place first, drop after calibration.
6. **Real evaluation, 40 trials (Astra's table):**
   - 8: tip 0/3 × tag/fob.
   - 16: current vs expanded grasp.
   - 8: current vs robust insertion.
   - 8: flat starts with re-stage.
   - Success = hung 5 s after withdrawal, no help. Abstain and reseat count as failures.
