Task 2 (round 4, hook identity): write `hook_row.py` and `test_hook_row.py` in this directory. I review and test them, then integrate. numpy, scipy, opencv-python and the standard library only; no MuJoCo; Python 3.10+. Run the tests yourself before finishing (`python3 -m pytest -q -p no:anyio test_hook_row.py`).

## Situation
Six identical hooks in a row under a shelf tray (43 mm pitch). Before hanging, the robot stops at a look pose 18-28 cm in front of the shelf and takes one wrist RGB-D frame (D435i, 1280x720, depth aligned to colour, metres). SAM3 with the text "hook" gives instance masks with scores: the six hooks score 0.75-0.94; false positives (the AirPods chain hanging on hook 3, the plate's legs below the hooks, the gripper) mostly score < 0.45 but not always (see hook_check_1219.jpg, an overlay: red = SAM3 masks, green = true tips). The target hook index is chosen before the pickup and must never switch to a neighbour.

Hook geometry (shelf frame = world frame when the shelf is where the map says): hook k (1..6) is a flat bar 3 mm thick along y, 6.2 mm tall; its base runs level from the back plate face at x = 0.665 m out to x = 0.644 (21 mm), top at z = 0.342; then the tip bends up 50 deg for 19.1 mm towards -x, ending in a rounded end (radius 3.1 mm) centred at about (0.6336, y_k, 0.3520). y_k = -0.016 - 0.043 (k - 1). The tray above spans x 0.633-0.665, y -0.240..-0.011, z 0.362-0.395. Hook 3 holds an AirPods case on a chain.

## Data: data/frame_XX.npz (24 frames)
rgb (720,1280,3) uint8; depth (720,1280) float32 m; K = (fx, fy, cx, cy); R (3x3, world from camera, OpenCV axes: x right, y down, z forward), t (camera centre, world) = the camera the robot BELIEVES (odd frames carry a hand-eye error: 1 mm, 0.3 deg); masks (N,720,1280) bool, scores (N,); map_tip, map_base (6,3) = where the robot's map says the hook tips/bases are; occupied (6,) = what the map says. In these frames the real shelf is moved off the map by up to 2 cm and 3 deg (shelf_offset_mm).
FOR SCORING ONLY (your code must not read them): truth_tip, truth_base (6,3), truth_R, truth_t, shelf_offset_mm, calib_error.
Back-projection: a pixel (u, v) with depth z -> world = R @ [(u - cx) / fx * z, (v - cy) / fy * z, z] + t.

## Interface
```python
@dataclass
class Hook:
    index: int            # 1..6
    tip: np.ndarray       # (3,) world, centre of the rounded tip end
    base: np.ndarray      # (3,) world, centre of the level bar's outer end at the bend (map: x 0.644, z 0.3389), where a hung ring rests
    conf: float
    mask_id: int | None   # which SAM3 instance (None if inferred from the row model)

@dataclass
class Row:
    hooks: dict[int, Hook]     # the indices found
    T: np.ndarray              # (4,4) world from shelf-map frame (rigid), fitted
    ambiguous: bool            # index assignment not certain: the caller must not hang
    reason: str
    n_detected: int
    rms_mm: float

def register_row(rgb, depth, K, R, t, masks, scores, map_tip, map_base, max_map_error=0.015) -> Row
def target(row: Row, k: int) -> Hook | None        # None when ambiguous or k missing
def gate(row: Row, k: int, predicted_tip: np.ndarray, radius=0.015) -> bool   # is the hook seen at k within radius of where the robot expected it
```

## Requirements
- Fit the known row model (6 hooks at 43 mm pitch, the bent-up tip shape) rigidly to the depth points of the accepted instances; estimate each detected hook's tip and base from its own points + the fitted model.
- Index assignment: by the map prior when the fitted row is within `max_map_error` (15 mm, well under half the pitch) of the map; otherwise only from absolute cues visible in the frame (both row ends, the tray ends, the occupied hook 3); if neither is decisive -> ambiguous=True. Never return a confident wrong index.
- Reject false positives (instances off the fitted row, wrong shape/size, chain).
- Speed: < 0.5 s per frame on a laptop CPU.

## Acceptance (test_hook_row.py, on the 24 frames, scoring against truth_*)
1. Index: 100 % correct on non-ambiguous frames; ambiguous on at most 2 frames.
2. Tip error: median < 2 mm, P95 < 4 mm over all hooks on frames without hand-eye error; report the frames with it separately (expect ~+1-2 mm).
3. Map error stress: re-run with map_tip/map_base shifted by one pitch (43 mm along y) -> must be ambiguous or still correct (never a confident wrong index), because the fitted row is then > 15 mm from the map and absolute cues must decide.
4. Drop the two highest-scoring instances (simulated occlusion) -> indices still correct or ambiguous.
5. Deterministic.
Report: the tables (index accuracy, tip errors with/without hand-eye error, stress tests), timing, and what you would change for real D435i depth (noise, holes on thin metal).
