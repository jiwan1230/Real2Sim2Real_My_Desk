# Round 6 — Learn insertion, but make the grasp hang-aware

**Keep the insertion scorer. My next investment is (d) geometric reach screening, then (b) hang-aware grasp selection.** I would defer learning reach until measuring what geometry leaves unsolved.

## 1. Evaluation and label audit

Ranked by importance.

1. **The offline scorer result estimates a different policy.** Selecting the best of six feasible insertions is legitimate supervised evaluation, with no direct outcome leakage. Deployment ranks 49–50 proposals before spending 24 planning attempts. It can exploit a larger pool, suffer more extreme prediction errors, or exhaust its budget. Neither estimate bounds the other. Keep offline LOO as a diagnostic. Make paired online **L−F** the primary learning result, and F−A the search result.

2. **A and F disagree even when INSERT works.** `plan_hang(sign=None)` optimises across both signs and carries. F takes the first feasible sign. Offline default also takes the first feasible sign, whereas the data collector's printed default considers only try zero. Make F call exactly A first, then search on failure. Add a fixed-budget comparison where F and L choose from the identical 24 proposals, isolating ranking from proposal selection.

3. **The five-second label needs correction.** `run_hang` moves home for 3 s and holds for 2 s. `after` is five seconds after `placed`, only two seconds at home. More importantly, `hung()` approximates intersection at the loop centre's x and rejects normals with \(|n_x|<0.5\). Use the existing `threaded()` segment-plane intersection throughout a five-second post-home interval. Report unintended collisions separately. One of the historical 33 successes hit the tumbler.

4. **Training distribution differs from deployment.** Privileged picks use `desk_z=-1` in grasp features and simulator clearance instead of depth occupancy. The laptop script disables the grasp scorer for key and cylinder. Record collection policy, then supplement with perceived-pick held states. The insertion LOO is conditional on a grasp scorer already trained on all seven objects. The five external objects remain valid for evaluating the frozen system.

5. **Statistical hygiene.** Weight planned rows by inverse planned count per state. Replace one sampled random baseline with the exact mean success among planned tries per state. Report within-state ranking, not just pooled AUC. Separate planning exceptions from execution failures in `loop_hang_eval.py`. Make `chain15.sh` fail immediately on training failure to avoid evaluating a stale pickle.

## 2. Features, ranked

1. **Effective opening along the actual hook sweep.** Transform the bent hook into the candidate loop frame. Compute minimum signed clearance to wire segments, subtract estimated wire thickness and projected hook radius, and include finger-box clearance through insertion and withdrawal. The current four rays are pinch-relative, ignoring how ψ rotates the opening relative to the hook. Sorting lateral rays loses asymmetry. Particularly important for D-ring and carabiner.

2. **Grasp stability and body interference.** Add absolute loop-normal alignment with closing and approach axes, target depth along TCP z, pinch-to-attachment distance, estimated body extents, gravity lever arm and minimum body-to-shelf clearance. Estimate swing from successive observations. A body centroid cannot represent the flat box.

3. **Remove arbitrary signs.** SVD normal reversal flips `sign` and `body_side` without changing the physical action. Replace them with invariant quantities such as \(|f|\), \(sf\), and transformed directions. Retain world orientation because the shelf and robot are fixed.

4. **After planning, before execution**, optionally rerank three feasible plans using joint-limit margin, carry rotation, predicted body elevation and path clearance. Keep this separate from the cheap proposal scorer.

## 3. Reach — ranked by expected gain per engineering hour

I reaggregated the saved runs. **Reach dominates certain grasps, not the whole pipeline.**

- Historical `hangL_*` A had 17/97 planning errors and 47/97 executed failures. On held-out objects, only 3/24 had planning errors.
- Non-key sweep had 21/27 default plans and 22/27 with search. Default and fallback both hung 4/27. All six additional oracle wins came from states already reachable with INSERT.
- In the older big-ring sweep, all five unreachable states had \(|n_{\rm TCP,y}|\le0.515\). All four reachable states were approximately 1. Small sample, compelling diagnostic.

| Rank | Intervention | Estimated effort |
|---|---|---:|
| 1 | (d) Analytic reach filter and diversified proposals | 1–2 h |
| 2 | (b) Hang-aware grasp ranking | 3–5 h |
| 3 | (a) Learned planning probability | 1–2 h |
| 4 | (c) Regrasp or hand-over | 1–2 days |

**Concrete filter.** From PiPER's MJCF, approximate wrist centre as TCP minus 221 mm along approach. Maximum shoulder-to-wrist distance is approximately 538 mm including the wrist offset. Reject proposals exceeding 541 mm at any waypoint.

I sampled 100,000 insertions per failed big-ring sweep state using the saved poses. Three had zero passes, with best maximum distances of 580–593 mm. Two passed approximately 7% and 13%, but neither passed within ψ = 0–45°. This is a necessary geometric test, not full IK or proof of impossibility.

Use this filter before IK and on the top five grasp candidates, perturbing predicted closure pose for uncertainty. Prefer high pick probability with multiple reachable, clear insertions. Keep broad ψ exploration. Audit `reachable()` false negatives against bounded `key_skill.ik`, verifying actual rotation error.

I cannot confidently forecast percentage gains yet. A reach classifier can save planning time but cannot rescue geometrically impossible holds.

## 4. Report in five lines

1. Freeze the seven/five split, reserve earbuds for final testing, run 40 fresh matched drops per variant.
2. Report all-drop and settled success, detection, pick, plan, threading and five-second retention.
3. Show per-object and posture results, macro averages, held-out gap and paired confidence intervals.
4. Compare A/F/L with matched budgets, planning time, collisions and separately labelled executed-set oracle.
5. Disclose privileged in-hand geometry, object-specific SAM prompts and five hooks. Retain round-five targets of 50% pick, 70% conditional hang, ≤15-point gap and ≥10-point learning gain.