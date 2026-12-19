Task (from round 4, your proposal): write `key_monitor.py` and `test_key_monitor.py` in this directory. I will review and test them, then integrate. Only numpy and the standard library; no MuJoCo, no simulator imports. Python 3.12. Run the tests yourself before finishing (`python -m pytest -q` or `python test_key_monitor.py`).

## Context
PiPER pinches a car key's split ring (radius 11.5 mm, wire diameter 1.8 mm) by its top wire, carries it and hangs it on one of six identical hooks (43 mm pitch). A 45 g fob hangs from the ring. The monitor is ReKep-style: per stage, path constraints that must hold for every state in the stage; on violation, back off to an earlier stage. Observations come from perception (wrist camera in-hand ring estimate, top/rear camera checks) and robot state; any of them may be missing (occlusion) -> UNKNOWN, never PASS.

Stages: "S0_detect", "S1_restage" (fob pick-and-place), "S2_look", "S3_pinch" (approach, close, test lift 15 mm), "S4_carry", "S5_hang" (insert, release, withdraw), "S6_verify", "done", "abort".

## Interface
```python
@dataclass
class Obs:
    t: float                         # s
    stage: str
    tcp_pos: np.ndarray              # (3,) world, from FK
    tcp_R: np.ndarray                # (3,3) world
    jaw_gap: float | None            # m, measured finger opening
    jaw_cmd_closed: bool             # gripper commanded closed
    ring_c: np.ndarray | None        # (3,) world ring centre estimate (None = not observed)
    ring_n: np.ndarray | None        # (3,) ring axis estimate
    ring_conf: float                 # 0..1
    fob_c: np.ndarray | None         # (3,) world fob centre estimate
    fob_conf: float
    hook_index: int | None           # registered target hook index (None = not observed)
    hook_occupied: bool | None
    hung: bool | None                # independent view: ring supported on the selected hook

class KeyMonitor:
    def __init__(self, cfg: MonitorCfg = MonitorCfg()): ...
    def set_reference(self, obs: Obs, target_hook: int) -> None   # call at closure (in-hand reference) and freezes the target hook
    def update(self, obs: Obs) -> Verdict
    def release(self) -> None                                      # intentional release: held constraints off

@dataclass
class Verdict:
    status: str            # "PASS" | "FAIL" | "UNKNOWN"
    reason: str            # e.g. "grasp_missed", "slip", "dropped", "fob_side", "wrong_hook", "occluded", "not_hung"
    recovery_stage: str | None   # stage to back off to (None = continue)
    predicted_slip_mm: float     # predicted TCP-relative ring displacement 300 ms ahead
    drift_mm: float              # current TCP-relative ring displacement from the reference
    tilt_deg: float              # current ring-axis change in the TCP frame
```

## Rules (defaults in MonitorCfg, all tunable)
- Grasp acquired (S3, after close + 15 mm test lift, 200 ms settle): jaw_gap within [1.2, 2.6] mm when closed on the wire (empty closure ~0 mm) AND the fob moved up with the TCP (fob displacement along z >= 60 % of the TCP's). Fail -> "grasp_missed", back to "S2_look".
- Held (S3 after acquisition, S4, S5 before release): ring centre in the TCP frame stays within 3 mm and its axis within 10 deg of the reference set at closure. Use only observations with ring_conf >= 0.5.
- Prediction: at ~20 Hz, robust (e.g. Theil-Sen or Huber) velocity of the TCP-relative ring displacement over the last 250 ms of confident observations; if outward slip > 4 mm/s and the predicted displacement 300 ms ahead > 3 mm for 3 consecutive observations -> "slip_predicted", recovery_stage = current stage (decelerate and inspect), status FAIL.
- Dropped: jaw_gap < 0.6 mm while commanded closed, or the fob below the TCP by more than 120 mm, or ring drift > 15 mm -> "dropped", back to "S0_detect".
- Fob side (S4): the fob centre must stay on the lower side of the ring plane (signed distance along the ring axis with the sign fixed at closure, or below the ring centre in z by >= 0) -> else "fob_side", recovery_stage "S4_carry" (re-plan the carry pose).
- Target (S4, S5): hook_index must equal the frozen target and the hook must be unoccupied; a different index -> "wrong_hook", FAIL, back to "S4_carry"; never switch targets.
- Hung (S6): hung True for 5 s continuous -> PASS ("done"); hung False -> "not_hung" back to "S0_detect".
- UNKNOWN: if the observations a stage needs are missing for > 250 ms -> UNKNOWN "occluded", recovery_stage None (caller pauses and inspects). Normal pendulum swing of the fob (fob moves, ring fixed in the TCP frame) must NOT fail.
- After 3 FAILs that send the skill back to S0 or S2 -> "abort".
- Deterministic: same input sequence -> same verdicts. Keep it small (< 300 lines).

## Acceptance tests (synthetic sequences, generate them in the test file)
1. stable carry (5 s, 20 Hz, small noise 0.3 mm / 1 deg on the ring estimate): all PASS, no false alarm.
2. normal pendulum swing of the fob (+-20 deg, 1.5 Hz) with the ring fixed in the TCP frame: no FAIL.
3. missed grasp (jaw closes to 0 mm, fob stays on the desk): grasp_missed within 0.3 s of the check.
4. progressive slip (ring drifts 6 mm/s outward from t = 2 s): slip_predicted before the drift reaches 3 mm.
5. sudden drop (jaw gap -> 0 and fob falls): dropped within 100 ms.
6. occlusion 0.5 s mid-carry: UNKNOWN then back to PASS, no FAIL.
7. wrong hook index reported during S5: wrong_hook.
8. intentional release: no held-constraint FAIL after release().
9. three failures -> abort.
10. replay determinism: same sequence twice -> identical verdict lists.
Report at the end: the test results and anything you changed from the rules (and why).
