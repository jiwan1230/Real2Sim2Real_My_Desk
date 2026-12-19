Round 5, a new direction. Earlier rounds (../r1 to ../r4, read ../r4/answer.md only if you need the history) built a truth-free car-key skill on a PiPER desk in MuJoCo: pick the key by its split ring, hang it on one of six identical hooks. Answer under 1200 words, Markdown, decisive, ranked, numbers where you can; say when unsure. Time is short: the plan must fit 1-2 days on one RTX 5090 + 32 cores.

## The user's request (translated)
"Waypoints only work for this one situation. If I want to hang a slightly different object that also has a loop, I want an approach that generalises. Not a narrow approach where you and Astra look at this object, extract keypoints and solve this case, but a skill that is learned and can be used generally."

## Where the key skill stands (all truth-free: SAM3 + depth + hand-eye error)
- Pick of a dropped key: 72/146 first try, 84/146 with a grasp monitor and retries; standing ring 45/50.
- Hang (branch A: true shelf pose, ring in the hand measured): 43/50; with the hook row registered from the wrist camera: 37/50.

What is specific to the key today:
1. Ring perception: a ResNet-18 heatmap net trained on key renders predicts 4 landmarks (top, bottom, lateral pair) per wrist view. A 5-parameter fit (centre, axis) uses the KNOWN ring radius 11.5 mm.
2. Grasp candidates are angles around a circle of that radius (rim 0, +-15, +-30 deg from the top; a turn about the wire; an in-plane tilt), and the "fob points" are the key's points that are not on that circle. A HistGB scorer ranks the candidates: 14 perception features, labels from executing every candidate in sim.
3. Hang: the ring centre is assumed RING_R below the pinch. The approach to the hook is scripted: lift 13 cm, tilt outward 20-40 deg, an optional "slide toward the robot first", a mid-way waypoint, and the insertion along the hook's bent tip.
4. SAM3 prompt "key fob"; constants: wire 0.9 mm, fob 45 g.

## What I built tonight
loop_objects.py writes MJCF variants of the scene, swapping the key's body and loop. The loop is a chain of 16 capsules; it is free on a ball joint at the attachment, or rigid. 12 variants, all drop-tested (sheet: loop_variants.jpg). The success checks are now generic: "held" means the TCP is within 6 mm of the wire polyline; "threaded" and "hung" mean the hook point is inside the loop polygon in its plane.

| variant | body | loop (m) | joint |
|---|---|---|---|
| key | Chevrolet flip key 45 g | circle R 0.0115, wire 0.0009 | ball |
| key_small_ring / key_big_ring | key | circle 0.008 / 0.015 | ball |
| key_oval_ring / key_d_ring | key | oval 0.0125 x 0.0075 / D 0.010 | ball |
| key_carabiner | key | stadium 0.032 x 0.007, wire 0.0016 | ball |
| box_heavy / cylinder / disc / light_tag | 120 / 40 / 20 / 12 g | circle 0.0115 | ball |
| rigid_loop_cylinder | cylinder 50 g | circle 0.008 | rigid |
| flat_loop_box ("power bank") | box 90 x 40 x 18 mm, 150 g | stadium 0.030 x 0.009, lies flat | rigid |

## Baseline: the key skill unchanged on every variant
Truth-free pick of a dropped object, 40 scenes per variant (same seeds), scorer v2 trained on the key only. "found" = the top camera's SAM3 object prompt found it; "abstain" = ring fit RMS > 6 px or re-stage asked; "priv" = same state, privileged ring pose (no occupancy check in that run, so it hits clutter more). The hang (branch A) is still running.

| variant | run | not found | rejected (not at rest) | ring fit RMS px | top-wire err mm | abstain | perceived | priv | stand/tilt/flat |
|---|---|---|---|---|---|---|---|---|---|
| key | 30 | 0 | 6 | 1.5 | 2.4 | 6 | 15 | 18 | 14/14/2 |
| key_small_ring | 29 | 1 | 3 | 5.2 | 3.6 | 13 | 4 | 10 | 12/15/2 |
| key_big_ring | 26 | 1 | 8 | 7.1 | 4.4 | 18 | 5 | 5 | 6/5/15 |
| key_oval_ring | 26 | 2 | 6 | 4.2 | 3.8 | 11 | 8 | 9 | 12/7/7 |
| key_d_ring | 30 | 3 | 2 | 7.3 | 3.7 | 20 | 3 | 12 | 23/6/1 |
| key_carabiner | 31 | 0 | 5 | 7.1 | 11.2 | 21 | 2 | 2 | 6/6/19 |
| box_heavy | 17 | 13 | 8 | 7.0 | 2.8 | 11 | 3 | 3 | 2/6/9 |
| cylinder | 16 | 12 | 9 | 9.5 | 2.9 | 12 | 3 | 3 | 0/7/9 |
| disc | 23 | 8 | 5 | 10.6 | 6.3 | 15 | 7 | 8 | 5/4/14 |
| light_tag | 27 | 5 | 3 | 8.2 | 6.0 | 17 | 8 | 8 | 5/5/17 |
| rigid_loop_cylinder | 9 | 5 | 25 | 5.3 | 5.2 | 4 | 1 | 1 | 0/6/3 |
| flat_loop_box | 1 | 33 | 6 | - | - | 1 | 0 | 0 | 0/0/1 |

My reading: (a) the known-radius fit breaks for any other loop: RMS 4-11 px, so the skill abstains; (b) naming the object breaks detection ("keychain" misses the box and cylinder 12-13/40; the white "power bank" on the white desk 33/40); (c) loops lie flat far more often with other bodies, and the skill has no flat-loop grasp; (d) even with the true ring pose the key-trained candidates and scorer do badly on new bodies (box_heavy has the key's exact ring: 3/17); (e) the rigid cylinder rolls (25/40 scenes not at rest).

## Tonight's first test of D2 (sam_loops.jpg: green = true wire, red = SAM3 mask off the wire)
- SAM3 text prompts on the skill's own wrist looks, 9 objects, 10-12 views each, no training. Share of views where the best instance covers at least half the true wire: "loop" 0.83, "wire loop" 0.82, "metal ring" 0.81, "key ring" 0.78, "ring" 0.63, "split ring" 0.29, "hole" 0.00. Precision (mask pixels within 3 px of the wire) 0.75-1.0. Worst: the D ring (recall 0.28).
- Shape-free fit (loop_fit.py): r(theta) Fourier order 4 in an unknown plane; both-way chamfer in each view, with the curve-to-wire distance capped at 4 px so hidden arcs are free; 6 starting normals; start point triangulated from the masks' centroids; ~3 s CPU.
  - True wire points, 1 px noise, 25 % of the wire hidden per view: 0.2-0.7 mm mean 3-D error on all 9 objects (uncapped: 1.2-2.3 mm).
  - SAM3 "loop" mask pixels (truth-free): new bodies 0.2-0.8 mm mean error. Key-body variants 1.0-2.5 mm, one 4.9 mm. The small and D rings shrink (perimeter 0.55-0.77 of the truth) where the wire crosses the black fob.

## My draft of a general skill (critique, fix, rank)
- D1 Interface. The object's loop is a closed 3-D wire curve C plus the wire radius, and everything else of the object is "body points". Everything downstream uses only C, the body points and an occupancy grid from depth: no object name, radius or keypoint semantics.
- D2 Loop perception. From the wrist looks, either SAM3 text masks of the loop or a centreline-heatmap net trained on the procedural loops (pixels on the wire, not semantic points). Then a multi-view fit of a planar closed curve, r(theta) as a Fourier series of order 3 in an unknown plane, by chamfer to the 2-D centreline. This replaces the 4 landmarks and the known radius.
- D3 Grasp. Candidates sampled along C by arc length; turn and tilt are taken from the local tangent and the plane. Features are made relative to C (curvature, distance to the body along the curve, opening size, wire radius). One scorer is trained on execution outcomes over all training variants, and variants are held out to test it.
- D4 In hand. After the lift, a wrist (or top) re-look fits C in the TCP frame, replacing "centre = RING_R below the pinch".
- D5 Hook. Today: the six-hook row registered from the wrist camera. Later: hook tip and shaft from depth for unknown hooks.
- D6 Threading as a relation. The hook tip passes through the interior of C with a clearance from the opening size and the hook cross-section. A learned success predictor or residual on the insertion offset; this is DAgger-able.
- D7 Planner. RRT-Connect in joint space against the occupancy grid. The dangling body is swept as a capsule under the grasp. This replaces the lift/tilt/aside/waypoint heuristics.
- D8 Data. Continuous random loops and bodies around the 12 variants: shape, R 7-35 mm, wire 0.8-1.8 mm, body 10-160 g, ball/hinge/rigid, standing or flat. Held out: flat_loop_box, rigid_loop_cylinder, and an AirPods-case-like object (lanyard loop on a pill-shaped case, to be modelled).
- D9 Later. Distil the modular skill (privileged-observation expert) into a visuomotor policy with DAgger.

Related work I verified: OmniHang (You, Shao, Migimatsu, Bohg, ICRA 2021); SKT-Hang (Kuo, Chao, Chen, ICRA 2024: object-agnostic semantic keypoint trajectory on the support, object pre-grasped); RPDiff (Simeonov et al., CoRL 2023: relational rearrangement with diffusion on point clouds).

## Questions
1. Is D1-D9 the right decomposition for "a learned, general hanging skill" under a 1-2 day limit? What do you cut or merge? What should be learned and what analytic, ranked by expected gain per hour?
2. Loop perception: SAM3 text masks vs a trained centreline heatmap vs generic extreme-point landmarks with free extents. Expected accuracy for a 0.9-1.6 mm wire at 12-16 cm: wrist D435i RGB 1280 x 720, fx 916, so a 0.9 mm wire is about 11 px wide at 15 cm. Curve model and fit (order, chamfer with a distance transform, initialisation from the top camera's object mask, outliers from the body)?
3. Grasp across objects: are candidates along C and curve-relative features enough for one scorer? Labels per variant, the train/held-out split, and what the scorer must NOT see (variant id).
4. Threading and the dangling body: is "tip through the interior of C" plus the measured in-hand C enough, or must the body's swing be modelled (120 g box vs 12 g tag)? With a rigid loop the body orientation is fixed by the grasp: does that change the hang, and does the flat power bank hang on a 3 mm bar with a 20 mm tray gap at all?
5. What evaluation would honestly support "general", and with which numbers (per-variant success, held-out gap)?
6. Order of work for today and one self-contained coding task to delegate to you (interface and acceptance test).
