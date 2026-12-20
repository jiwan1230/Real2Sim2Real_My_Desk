Round 6. Context: ../r5_general/answer.md is your round-5 plan (general loop-object hanging, learned affordances; split and targets there). Answer under 900 words, Markdown, decisive, ranked, numbers where you can; say when unsure. Read the code you need (paths relative to the working directory, 00_Real2Sim_Desk).

## Where it stands (2026-12-20)
- Pick: curve candidates + cross-object grasp scorer (scripts/grasp_score.py, data/loops/grasp_scorer_loop.pkl). Truth-free stand+tilt pick: training objects 54 %, held-out 32 %. The candidate set caps it (oracle 42 % of scenes), tilted loops fail (fingers on the body), the rigid loop cylinder 2/21 even with the true curve.
- Generic hang (scripts/loop_hang.py): target = curve centroid in the TCP frame, hand orientation from the loop normal and the pinch-to-target direction; insertion numbers were hang_key's. Truth-free pick then hang with the in-hand loop measured (sim truth, your D4 not done): 33/97 (34 %): key 9/13, cylinder 7/11, other rings and box_heavy ~0.
- Sweep (scripts/loop_hang_sweep.py, data/loops/sweep_*.json): from the same held state, best of 8 random insertions hangs 10/27 non-key states vs 4/27 for the default. Most failures: no IK at the hook.

## The user's choice: learn the insertion
What I built in the last hour (please review):
1. loop_hang.py: plan_hang (IK only: carry, threading lines and the way back out) split from run_hang; a quick IK reach check; a new parameter psi (hand turned about the loop's axis at the hook, +-90 deg) besides beta, gamma, roll, delta, shift; insert_features (30 features: the insertion numbers, sign, loop size and ray clearances around the target in its plane, body/approach/closing/TCP directions at the hook in world, hook y; no object identity); choose_insertion (48 draws + INSERT, scorer order, plan in turn, max 24 plans).
2. scripts/loop_insert_data.py: privileged pick (true curve, grasp scorer), then insertions planned in turn (INSERT first, then draws) until 6 have a plan or 24 were tried; every planned one run from the saved state. Label: hung 5 s after the arm is home.
3. scripts/loop_insert_score.py: HistGB, leave-one-object-out; per held state compares default / fallback (first planned in fixed order) / random planned / scorer's top planned / oracle.
4. data/loops/chain15.sh: train, then truth-free pick + hang on all 12 objects (30 scenes each, the same scenes as before) with branches A (default), F (fallback), L (learned).

Data so far (80 scenes per object, 12 workers; laptop still running key and cylinder):
| object | held states | tries | planned | hung (of planned) | default planned | default hung | any hung |
|---|---|---|---|---|---|---|---|
| key_big_ring | 31 | 651 | 91 | 35 | 11 | 4 | 10 |
| key_small_ring | 14 | 264 | 71 | 9 | 13 | 3 | 9 |
| key_oval_ring | 14 | 285 | 75 | 29 | 10 | 3 | 11 |
Big ring: 19 of 31 states have any plan; planned and hung tries concentrate at psi 0 to +45 deg.

## Questions
1. Flaws: leakage or bias in the offline evaluation (scorer picks among <= 6 planned tries; at run time among up to 49 candidates planned in score order), labels, or the A/F/L comparison. Anything that would make a claimed gain wrong?
2. Features: what is missing or harmful for transfer to the held-out objects (d_ring, carabiner, disc, rigid cylinder, flat box)? Keep it to what is computable before acting.
3. Reach is the main loss (12 of 31 big-ring states: no insertion plans). Is the right next fix (a) a learned P(reach) to order planning, (b) hang-aware grasp choice (score pick candidates by whether some insertion will be reachable from the predicted in-hand pose), (c) a regrasp/hand-over, or (d) something else? Rank with expected gain per hour.
4. What to report so the result is a fair generalisation claim, in 5 lines.
