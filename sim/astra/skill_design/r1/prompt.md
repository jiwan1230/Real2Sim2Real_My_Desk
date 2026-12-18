You are advising on how to collect training data and what to learn for a camera-based, skill-based PiPER manipulation stack that goes real -> sim -> real. Give a concrete, opinionated plan, not a survey. Be specific about what is scripted, what is learned, how data is generated, the models, and the first experiment that fits the compute below. Point out where the user's sketch is weak.

## Setup (all measured or built already)
- Robot: one AgileX PiPER (6-DoF, parallel gripper). Sim uses mujoco_menagerie agilex_piper (stock fingers). The real arm currently carries a Pika gripper (D405 + fisheye, teleop with Pika Sense); the plan is a RealSense D435i on PiPER's dedicated wrist bracket.
- Sim: MuJoCo 3.17 twin of the user's office desk (first image: camera views; second image: the scripted demo). 42 rigid objects measured from COLMAP dense + ChArUco (pens, keyboard, mouse, tumbler (open, hollow), notebook, power bank, candies, car key with a 23 mm ring on a hinge and a tag disc on a ball joint, AirPods case hanging by a carabiner on a hook shelf). A hook shelf with six J-hooks (bent-up tips) sits on the right partition, hook ends at z 0.352 m, 0.63 m right of the robot base. Desk top z = 0, 1 ms timestep, soft contacts tuned (solref 0.002). Physics runs 4.9x real time single-threaded on the laptop (16 cores).
- Cameras in sim (RoboShadow's real calibration): wrist D435i (RGB lens 72 mm off the wrist axis, pitched 18.5 deg toward the fingers, fingers visible at the bottom of the image), top D435i 0.83 m over the desk, 18.25 deg off vertical, both 1280x720 with K from the real cameras, depth aligned to colour, ground-truth per-object segmentation. Rendering RGB + depth + seg for both cameras at 1280x720 costs 80 ms; RGB only at 320x240 costs 4 ms per camera. The user also has another RealSense behind the robot that could look at the target area.
- Existing scripted expert (privileged state, no perception): picks the car key by pinching the ring's top wire from above, carries it with a collision-margin check (arm 1 cm clear of the scene, fob kept below the ring plane), threads the ring over a J-hook tip with a planned approach (hook reachable only with the gripper pointing +x, tilted up 30 deg because of joint 5 limits), releases and backs out. Works on hooks 1, 2, 4, 5, 6. IK via MuJoCo Jacobian; joint position servos stiffened 8x (0.3 mm TCP error at rest, 3 mm lag in motion); gripper squeezes 10 N.
- Reference: RoboShadow (arXiv 2612.09980) uses the same PiPER + D435i rig; its policies see top RGB-D + wrist RGB at 1280x720 + proprio, act at 10 Hz in joint / tcp / delta_tcp modes; its demos come from code policies that read sim truth plus a cuRobo skill library. The user wants RoboShadow-like tasks (tabletop pick/place, stack, hang, insert).

## The user's sketch (their words, translated)
Skill-based, not one end-to-end policy:
1. SAM3 segments the objects (text prompt).
2. Output a grasp pose from the mask and depth, move to it.
3. Pick using depth so the gripper does not drive into the desk.
4. If the grasp succeeded, find the expected target location: move to a safe pose where the target is in the wrist camera's view, or use the RealSense behind the robot to see the target and give guidance.
5. Precise approach to the target from image + depth.
Ask: how to collect the robot's training data for this, and how to learn it.

## Compute
- Now: laptop only. RTX 4050 Laptop 6 GB VRAM, 16 CPU threads, 27 GB RAM, 60 GB free disk. torch 2.12 cu126 available.
- Later (VPN): workstation with 2x RTX 5090 32 GB, shared with others.
- SAM3 weights are gated on Hugging Face and not downloaded yet (needs the user's HF login). Ultralytics 8.4 (YOLOE text-prompt segmentation, SAM 2.1) is available without login.
- GPT-6.3 Astra (you) is reachable through Codex CLI on the user's ChatGPT Plus plan with a usage cap, so Astra cannot sit inside a 10 Hz loop.

## What I need from you
1. Architecture: for each of the 5 steps, say scripted/analytic, learned, or foundation model, and why. Include the interfaces between skills (what each skill takes and returns) and the success checks between them.
2. Data: how to generate data in sim for the learned parts (privileged expert, randomisation ranges, failure/recovery data, DAgger or not, number of episodes, what to record, at what rate and resolution). How real data would be added later (teleop with Pika Sense?).
3. Learning: which model for each learned part (size, inputs, outputs, loss), and whether it trains on the 6 GB laptop. Distill a privileged teacher? Residual on top of a scripted approach? Keypoint/pose regression vs. diffusion/ACT chunk policy? Be decisive.
4. Perception in training vs. deployment: train on GT masks or on SAM3/YOLOE masks? How to keep the sim-to-real gap small (depth noise, colour, mask errors).
5. The first experiment to run today on the laptop (a few hours of compute at most), with the metric that says it worked. Prefer the car-key-to-hook task or a simpler pick-place on this desk.
6. Top 5 risks and how you would detect each early.

Answer in English, Markdown, at most about 1,500 words.
