Round 7. Context: ../r5_general/answer.md and ../r6_insert/answer.md are your earlier plans for the sim skill (general loop-object hanging). Since then the skill was ported to the real PiPER, unchanged. Answer under 1100 words, Markdown, decisive, ranked, numbers where you can; say when unsure. Read the code and photos you need (paths relative to the working directory, 00_Real2Sim_Desk).

## Real setup (2026-12-21)
- PiPER, stock parallel gripper, one RealSense D455 on the wrist (RGB only, no depth used, mounted upside down), no other camera. SAM3 runs on a remote GPU (0.1-0.5 s per image). Six identical hooks on a shelf on the desk partition.
- `scripts/real_pick.py` runs the sim skill on the real arm: overview shot, SAM3 object text, cut with the desk plane gives c0. Then 2-4 looks with SAM3 "loop", `loop_fit`, pinch candidates along the curve ranked by `data/loops/grasp_scorer_loop.pkl`, streamed descent, close, jaw-gap check. Then the hang (loop_hang_eval branch K): the fitted curve is carried in the hand, insertions are ranked by `data/loops/insert_scorer.pkl`, plan_hang runs with hard checks, then carry, thread, release, back out. Every move is gated by the user.
- Added on the real side only: hand-eye calibration (23 poses), real encoder limits, a close-range hook-tip check, and a pre-thread hook check. The pre-thread check takes two wrist views near the threading pose with the threading's hand orientation; the user clicks the hook tip, the rays are crossed, and the threading moves onto the measured tip. Also added `--tip t`: the pinch is t mm closer to the fingertips.

## Real results
Results are in `real/pick/1221_*`: `*_after_result.json`, `*_hung_result.json`, `prethread_*.json`, photos.
- **Pick:** 11 of 11 executed picks held (jaw 1.1-1.6 mm). Several attempts never reached a pick: no candidate, or the fit failed.
- **Hang:** 4 of 8.
  - 0/2 with the car key before the close hook check (the hook passed beside the ring).
  - 1/3 with a keychain (split ring, black tag body). One of the two misses was re-seated by hand, so it counts as a failure. The user's diagnosis: the pinch was too deep, so the tag blocked the ring opening and the hook hit the tag.
  - 3/3 with `--tip 3` plus the pre-thread check (hook 5 2/2, hook 4 1/1).

## Real problems (gaps to the sim)
1. **Joint limits:** J6 ±120 and J5 ±70 (the sim allowed J6 ±180). About half of the grasp candidates were past the J6 limit. A ring facing the robot gets no candidate, because J5 would need 77-99°.
2. **Reach:** the look poses reach c0 only 0.34-0.45 m from the base. The desk is 7.6 cm higher relative to the base than in the sim (the base is 8.5 cm below the desk top).
3. **Accuracy:**
   - Hand-eye residual is 4-6 px (2-3 mm at 30 cm) inside the calibrated range (J2 ≤ 90, J5 ≥ -4). Outside it, errors depend on the pose and reach about 1 cm.
   - Hook map against the pre-thread measurement: hook 5 within 2 mm, hook 4 off 7 mm (+3.9, -5.8, +1.0).
4. **Objects:**
   - The real split ring has an inner radius of about 8 mm (the sim key ring is 12 mm), wire about 1.2 mm. There is a black tag body, and a car-key fob.
   - The grasp depth decides whether the body blocks the ring opening.
5. **Perception:**
   - A ring seen edge-on in a look gives 0 SAM3 masks, so the fit fails.
   - Flat rings get no candidate.
   - The overview needs a per-object text prompt.
6. **Fingers and camera:**
   - The stock fingers fill the image below row 480 of 720 in every wrist photo. The sim finger boxes project much smaller.
   - Camera mount: real is link6 (-64, 11, 35) mm, tilted 16° toward the fingers. Sim is (-72, 5, 32) mm, 18.5°.
   - After a grasp, the wrist camera sees only a sliver of the ring between the fingertips (`real/pick/1221_1928/04_after.png`). Pre-thread and threaded views: `real/pick/1221_1928/06_prethread1_hang.jpg`, `08_threaded_hang.jpg`. Hung: `real/pick/1221_1936/13_hung.png`. So the in-hand ring pose is not observed on the real arm.
7. **No depth:** there is no obstacle map, so the user clears the desk.
8. **Motion:** MOVE J per waypoint was jerky, so descent and lift are now streamed min-jerk at 100 Hz.

## Sim state
- MuJoCo desk scene rebuilt from the real desk with a virtual PiPER.
- 12 loop objects in `scripts/loop_objects.py`. `earbuds_case` is the untouched final test and must never be used for training or tuning.
- Physics:
  - The ring is on a ball joint.
  - The slot frictionloss (4e-4 N m) exceeds the loop's weight torque, so a lifted loop stays as it was in the hand.
- Re-stage test (`scripts/loop_restage_test.py`): dropping the body in place brings a flat loop back to stand or tilt in 32 of 66 scenes. That is mostly the carabiner (17/18); the new bodies manage 5/25.
- Results:
  - Truth-free pick: 105/480.
  - Generic hang, conditional on a pick: 34 %.
  - Learned insertion: 40 → 57 % on the training objects, no gain on held-out objects.
  - Grasp scorer AUC 0.917, but the candidate set caps the result.
- Compute: one remote GPU, plus a laptop that takes one heavy job at a time.

## What the user wants
Use the problems met on the real arm to update the sim. Get useful skills or knowledge from the updated sim and bring them back to the real arm. Their ideas:
- (a) Explore grasps in the sim instead of relying only on IK and fixed candidates.
- (b) If the ring offers no grasp, grasp the body, lift it and drop it so the ring lands graspable. Try several times, then give up. They see this as the ideal behaviour.
- (c) Learn from real in-hand camera views how the ring actually sits in the hand, and change the hook approach to match.
- (d) Project the skill learned on the real arm into the sim. From there, find what is worth learning and which behaviours can go sim-to-real.

## Questions
1. **Sim updates:** rank them by expected effect on the real success rate. For each, say what must be measured on the real side and how.
2. **What to learn or search in the sim** that is likely to transfer with few real trials: pick, re-stage, in-hand state, hang. What should not be learned yet?
3. **Re-stage (b):** primitive design (body grasp plus drop, toss or nudge), how to detect "needs re-stage" from wrist RGB, and the stopping rule. Will the sim's drop physics be trustworthy for the real tag and fob? What should be calibrated first?
4. **In-hand state (c):** the wrist camera cannot see the ring after the grasp. Compare a fixed external camera, a show-to-camera pose, proxies (jaw gap, grasp depth, the threaded photos), and modelling the in-hand pose as a distribution and making the insertion robust to it. How should the result feed the hook approach?
5. **Real evaluation** with a budget of about 30-40 real trials: what comparisons, in what order, and what counts as success?
6. **Staged plan** for about one week, with deliverables per stage and the first thing to do tomorrow.
