# Real2Sim2Real: My Desk

**English** | [한국어](README.ko.md)

A phone video of my desk becomes a MuJoCo scene. A skill built in that scene, picking up a key and hanging it on a hook, then runs on a real AgileX PiPER arm. Failures on the real arm go back into the simulator to be fixed.

| Real: pick (2x speed) | Real: hang (2x speed, partly cut) |
|:--:|:--:|
| ![real pick](docs/media/real_pick.gif) | ![real hang](docs/media/real_hang.gif) |

| Photo and simulation | Pick and hang in simulation (3x speed) |
|:--:|:--:|
| ![photo vs sim](docs/media/photo_vs_sim.gif) | ![sim hang](docs/media/sim_key_4view.gif) |

## Results

### Real robot (2026-12-21 to 12-22)

These are small samples. Read them as evidence that the skill works, not as success rates.

| Grasp | Held / tries with a plan |
|:--|:--:|
| Fingertip pinch | 1 / 4 |
| Centre grasp, first design | 1 / 3 |
| **Centre grasp, fingertip edge aligned with the ring** | **8 / 10** |
| Pinch across the faces of a standing ring (evening of 12-22) | 6 / 6 |

In the six runs on the evening of 12-22, the ring was found 29 times. No grasp plan was found for 10 of those, and they are not counted in the table.

| How the hook position was set | Hung / released |
|:--|:--:|
| A person clicked the hook tip just before threading | 3 / 3 |
| Hook map measured earlier, no check | 2 / 4 |
| **Hook tips found automatically in a photo** | **3 / 3** (2 more stopped before release) |

The first four hangs on 12-21 (1 hung) came before the shallower pinch and the click check, and are not in the table.

Log of each try on the evening of 12-22: [summary.md](data/centre_grasp/real_runs/summary.md)

### Simulation

| Experiment | Comparison | Result |
|:--|:--|:--|
| Picking a dropped key, 146 scenes | Fixed order → learned choice of grasp | 52 → 72 |
| Hanging after a pick, training objects, 68 tries | Default path → learned choice of insertion | 27 → 39 |
| Hanging after a pick, **unseen objects**, 23 tries | Default path → learned choice of insertion | 3 → 6 |
| Whole task, 12 objects, 323 valid scenes | Picked → hung | 89 → 33 |

The learned insertion choice did not transfer well to new loop shapes. Measuring the loop in the hand again with the top camera, just before the hook, did not help either (33/89 both ways).

## How it was built

### 1. Real2Sim: from video to scene

![reconstruction](docs/media/reconstruction_orbit.gif)

1. Pick sharp frames from two iPhone videos and recover the camera poses with COLMAP (650 images registered in the final model).
2. Use a ChArUco board to set the metric scale and the desk coordinate frame (0.45 mm corner RMS).
3. Measure object sizes and positions in a dense MVS cloud of 2.68 million points and write them as MJCF.
4. Overlay renders on photos and correct the shapes. Shapes and issues suggested by GPT Astra were checked against the point cloud and photos before use.
5. Check the physics with drop, push and settle tests. The deepest an object sank into the desk went from 33.5 mm to about 5 mm.

![render compare](docs/media/render_compare.jpg)

The black mouse could not be fitted from photos alone, so it became a dome fitted to depth.

![mouse](docs/media/strip_mouse_en.jpg)

### 2. Building the skill in simulation

- **Perception**: SAM3 masks from two wrist camera views are fitted with a 3D curve of the loop. No simulator ground truth is used at run time.
- **Choosing a grasp**: candidates cover where on the ring to pinch and from which direction. A model trained on simulated outcomes ranks them.
- **Choosing an insertion**: the path onto the hook depends on how the loop sits in the hand.

| Grasp candidates | Insertion path |
|:--:|:--:|
| ![grasp candidates](docs/media/grasp_candidates_fig.png) | ![insertion](docs/media/insert_path_fig.png) |

Generalisation was tested on 12 objects with loops, including the key.

![loop objects](docs/media/loop_variants.jpg)

### 3. Sim2Real: onto the real PiPER

- The wrist camera (D455) was hand-eye calibrated, and the robot base and six hooks were registered in the simulated desk frame.
- In early runs the fingers touched the desk. The arm goes about 10 mm lower than the model at grasp poses, so grasps are now planned that much higher.

![registration](docs/media/register_top.jpg)

### 4. Real2Sim again: fixing real failures

**Tilted rings slipped away.** The fingertip edge was 22° off the ring wire, so one corner touched first and pushed the ring out. The grasp was redesigned to align the edge with the wire.

![edge](docs/media/edge_fig.png)

**The key was hung between hooks.** The rack had moved about 12 mm from its map. The hook tips are now found in a photo taken just before threading, and the path is shifted automatically.

| Hook tips found automatically | The key on the hook |
|:--:|:--:|
| ![auto hook](docs/media/r2316_hook_auto.jpg) | ![hung](docs/media/r2241_hung.jpg) |

**Flat rings and the hook shape.** Simulation showed that a light 2 N pinch lets a flat ring swing upright when lifted. The hook shape was also refitted to the point cloud.

| Standing up a flat ring | Hook profile fit |
|:--:|:--:|
| ![flat pinch](docs/media/flat_pinch.gif) | ![hook profile](docs/media/hook_profile.jpg) |

## Try it

Used on Ubuntu with Python 3.10.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/fetch_menagerie.sh      # PiPER and D435i models
cd scripts
```

```bash
python view_scene.py                 # open the desk scene
python view_scene.py --cameras       # with live wrist and top camera images
python settle_test.py ../sim/desk_v1.xml
MUJOCO_GL=egl python piper_hang_demo.py --hook 4
```

`piper_hang_demo.py` is the early scripted demo. The physics of the key and ring changed after it was written: in the current scene it works on hook 4 but fails on hook 5.

You can also replan a hang from a recorded real pick, without a robot:

```bash
python real_pick.py --hook 5 --dry-hang ../real/pick/1222_2241:11
```

### Real robot

> **Warning:** this code moves a real arm. The calibration in `real/` only fits this desk and robot. Anywhere else, measure the hand-eye transform, base, hooks and desk height again. There is no obstacle perception, so clear the area around the key and keep an emergency stop within reach.

SAM3 runs on a GPU machine and is reached through an SSH tunnel. Set the same `REAL2SIM_SAM_KEY` on both machines.

```bash
export REAL2SIM_SAM_KEY="a long string of your own"
python sam3_server.py                                          # GPU machine
ssh -N -L 47123:127.0.0.1:47123 <gpu-host>                     # robot machine
python real_pick.py --obj keychain --tip 3 --grasp auto --hook 5,4 --no-prethread
```

Every stage that moves the arm waits for `y` and Enter. Terminal messages in `real_pick.py` are in Korean; its options are described in English at the top of [real_pick.py](scripts/real_pick.py).

## Layout

| Path | Contents |
|:--|:--|
| `scripts/` | Reconstruction, scene building, perception, training, evaluation and real robot code |
| `sim/` | Scene JSON and MJCF; `astra/` holds the prompts sent to Astra and its answers |
| `data/` | Trained ranking models and main evaluation results |
| `real/` | Calibration, and the poses, plans and outcomes of real runs |
| `charuco/` | Printable calibration boards |

Main scripts:

| Stage | Files |
|:--|:--|
| Reconstruction | `extract_frames.py`, `run_colmap.py`, `align_charuco.py`, `dense_mvs.py` |
| Scene | `make_scene_v1.py`, `build_mjcf.py`, `drop_test.py` |
| Perception | `perception.py`, `loop_fit.py`, `hook_row.py` |
| Pick and hang | `key_pick_eval.py`, `grasp_score.py`, `loop_hang.py`, `loop_insert_score.py` |
| Grasps for the real arm | `flat_pinch_bench.py`, `key_pinch_bench.py`, `centre_grasp_bench.py` |
| Real robot | `handeye_solve.py`, `scene_register.py`, `real_pick.py` |

### Not included

The original videos and frames, COLMAP output, training data, keypoint network weights and raw robot camera photos are left out for size and privacy. The reconstruction therefore cannot be repeated from scratch, and evaluations that need the weights or SAM3 will not run as they are. The `.pkl` models are pickle files: only open ones from a source you trust.

## Limitations

- A tilted ring gets no grasp plan when the body of the key blocks the approach.
- A small hook position error remains and varies with the arm pose. The automatic correction only shifts the whole rack.
- The position of the ring in the hand is estimated from a model, not measured.
- Real tests covered only two keys and hooks 4 and 5.

## About the commit history

Git was not used during the work. On 2026-12-23 the commits were rebuilt from real intermediate versions left in the edit history and from file modification times. The author date is when the work was done; the commit date is when the history was rebuilt. Not every intermediate state survived, so some older commits may not run. Personal paths and the SAM3 connection key were replaced throughout the history before publishing.

## References

- [RoboShadow](https://github.com/CSCG-FIT/roboshadow): camera placement and real-to-sim procedure
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): PiPER and RealSense D435i models, under the licence in each folder
- COLMAP / pycolmap, SAM3, MuJoCo
- Claude Code was used to write code and run experiments, and GPT Astra to propose shapes and review designs.
