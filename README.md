# Real2Sim2Real: My Desk

휴대폰으로 찍은 내 책상을 MuJoCo 장면으로 옮기고, 그 안에서 만든 "열쇠를 집어 고리걸이에 거는" 기술을 실제 PiPER 로봇팔에서 실행한 프로젝트입니다. 실물에서 드러난 문제는 다시 시뮬레이션으로 가져와 고쳤습니다.

*A phone video of my desk becomes a MuJoCo scene; a key pick-and-hang skill built there runs on a real AgileX PiPER arm, and real failures go back into the simulator.*

| 실제: 집기 (2배속) | 실제: 걸기 (2배속, 일부 구간 편집) |
|:--:|:--:|
| ![real pick](docs/media/real_pick.gif) | ![real hang](docs/media/real_hang.gif) |

| 사진과 시뮬레이션 | 시뮬레이션에서 집어 걸기 (3배속) |
|:--:|:--:|
| ![photo vs sim](docs/media/photo_vs_sim.gif) | ![sim hang](docs/media/sim_key_4view.gif) |

## 결과 요약

### 실제 로봇 (2026-12-21 ~ 12-22)

시도 수가 적으므로 성공률보다는 동작 확인으로 읽어 주세요.

| 집기 방법 | 잡음 / 계획이 나온 시도 |
|:--|:--:|
| 손끝 집기 (tip pinch) | 1 / 4 |
| 가운데 집기, 첫 설계 | 1 / 3 |
| **가운데 집기, 손끝 모서리를 링에 맞춘 설계** | **8 / 10** |
| 서 있는 링을 양면에서 집기 (across, 12-22 저녁) | 6 / 6 |

12-22 저녁 실행 6회에서는 링을 찾은 29번 중 10번에서 집기 계획이 나오지 않았고, 위 표의 분모에는 들어 있지 않습니다.

| 고리 위치를 정한 방법 | 걸림 / 놓은 횟수 |
|:--|:--:|
| 끼우기 직전에 사람이 훅 끝을 클릭 | 3 / 3 |
| 미리 만든 훅 지도만 사용 | 2 / 4 |
| **사진에서 훅 끝을 찾아 자동 보정** | **3 / 3** (놓기 전 중단 2회 별도) |

12-21에 얕게 집기와 클릭 확인을 넣기 전의 첫 걸기 4회(1회 걸림)는 표에 넣지 않았습니다.

12-22 저녁의 시도별 기록: [summary.md](data/centre_grasp/real_runs/summary.md)

### 시뮬레이션

| 실험 | 비교 | 결과 |
|:--|:--|:--|
| 떨어뜨린 열쇠 집기, 146장면 | 고정 순서 → 학습한 후보 선택 | 52 → 72 |
| 집은 뒤 걸기, 학습에 쓴 물체 68회 | 기본 경로 → 학습한 삽입 선택 | 27 → 39 |
| 집은 뒤 걸기, **처음 보는 물체** 23회 | 기본 경로 → 학습한 삽입 선택 | 3 → 6 |
| 12종 물체 전체 과정, 유효 323장면 | 집기 → 걸기 | 89 → 33 |

학습한 삽입 선택은 새로운 고리 모양으로 잘 옮겨 가지 않았습니다. 훅 앞에서 위 카메라로 손 안의 고리를 다시 재는 방법도 이득이 없었습니다 (33/89로 같음).

## 진행 과정

### 1. Real2Sim: 영상에서 장면으로

![reconstruction](docs/media/reconstruction_orbit.gif)

1. iPhone 영상 2개에서 선명한 프레임을 골라 COLMAP으로 카메라 위치를 구합니다 (최종 650장 등록).
2. ChArUco 보드로 실제 크기와 책상 좌표계를 맞춥니다 (모서리 RMS 0.45 mm).
3. Dense MVS 점군 268만 개에서 물체 크기와 위치를 재어 MJCF로 씁니다.
4. 사진과 렌더를 겹쳐 보고 모양을 고칩니다. GPT Astra가 제안한 모양과 지적은 점군과 사진으로 확인한 뒤 반영했습니다.
5. 떨어뜨리기, 밀기, 정지 시험으로 물리를 점검합니다. 물체가 책상에 파고드는 최대 깊이가 33.5 mm에서 약 5 mm로 줄었습니다.

![render compare](docs/media/render_compare.jpg)

검은 마우스는 사진만으로 모양이 맞지 않아 depth에 맞춘 돔으로 바꿨습니다.

![mouse](docs/media/strip_mouse.jpg)

### 2. 시뮬레이션에서 기술 만들기

- **인식**: SAM3 마스크와 손목 카메라 두 시점으로 고리의 3D 곡선을 맞춥니다. 실행할 때 시뮬레이터 정답을 쓰지 않습니다.
- **집기 선택**: 고리의 어디를 어느 방향에서 집을지 후보를 만들고, 시뮬레이션 결과로 학습한 모델이 순서를 정합니다.
- **걸기 선택**: 손 안의 고리 모양에 따라 끼우는 경로를 고릅니다.

| 집기 후보 | 끼우는 경로 |
|:--:|:--:|
| ![grasp candidates](docs/media/grasp_candidates_fig.png) | ![insertion](docs/media/insert_path_fig.png) |

열쇠 외에 고리 달린 물체 12종으로 일반화를 시험했습니다.

![loop objects](docs/media/loop_variants.jpg)

### 3. Sim2Real: 실제 PiPER로

- 손목 카메라(D455)를 hand-eye 보정하고, 로봇 베이스와 훅 6개를 시뮬레이션의 책상 좌표계에 등록했습니다.
- 첫 실행에서 손가락이 책상에 닿았습니다. 집는 자세에서 팔이 모델보다 약 10 mm 낮게 가는 것을 확인하고 그만큼 높여 계획합니다.

![registration](docs/media/register_top.jpg)

### 4. 다시 Real2Sim: 실물의 실패를 고치기

**기운 링을 놓치는 문제.** 손끝 모서리가 링과 22도 어긋나 한쪽 모서리가 먼저 닿고 링을 밀어냈습니다. 모서리를 링 와이어 방향에 맞추도록 다시 설계했습니다.

![edge](docs/media/edge_fig.png)

**훅 사이 빈 곳에 거는 문제.** 고리걸이가 지도보다 약 12 mm 옮겨져 있었습니다. 이제 끼우기 직전 사진에서 훅 끝을 찾아 경로를 자동으로 옮깁니다.

| 자동으로 찾은 훅 끝 | 걸린 모습 |
|:--:|:--:|
| ![auto hook](docs/media/r2316_hook_auto.jpg) | ![hung](docs/media/r2241_hung.jpg) |

**누운 링과 훅 모양.** 2 N으로 살짝 집어 들면 누운 링이 서는 것을 시뮬레이션에서 확인했고, 훅 모양은 점군에 다시 맞췄습니다.

| 누운 링 세우기 | 훅 단면 맞춤 |
|:--:|:--:|
| ![flat pinch](docs/media/flat_pinch.gif) | ![hook profile](docs/media/hook_profile.jpg) |

## 실행해 보기

Ubuntu, Python 3.10에서 썼습니다.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/fetch_menagerie.sh      # PiPER, D435i 모델
cd scripts
```

```bash
python view_scene.py                 # 책상 장면 보기
python view_scene.py --cameras       # 손목, 위 카메라 영상 함께 보기
python settle_test.py ../sim/desk_v1.xml
MUJOCO_GL=egl python piper_hang_demo.py --hook 4
```

`piper_hang_demo.py`는 초기의 고정 경로 데모입니다. 이후 열쇠와 링의 물리를 바꾼 현재 장면에서는 훅 4는 성공하지만 훅 5는 실패합니다.

로봇 없이 실제 기록으로 걸기 계획만 다시 세울 수도 있습니다.

```bash
python real_pick.py --hook 5 --dry-hang ../real/pick/1222_2241:11
```

### 실제 로봇

> **주의:** 이 코드는 실제 팔을 움직입니다. `real/`의 보정값은 이 책상과 로봇에만 맞습니다. 다른 환경에서는 hand-eye, 베이스, 훅, 책상 높이를 다시 재야 합니다. 장애물 인식이 없으므로 열쇠 주변을 비우고 비상 정지를 준비하세요.

SAM3는 GPU 컴퓨터에서 돌리고 SSH 터널로 연결합니다. 두 컴퓨터에 같은 `REAL2SIM_SAM_KEY`를 넣어야 합니다.

```bash
export REAL2SIM_SAM_KEY="직접 정한 긴 문자열"
python sam3_server.py                                          # GPU 컴퓨터
ssh -N -L 47123:127.0.0.1:47123 <gpu-host>                     # 로봇 컴퓨터
python real_pick.py --obj keychain --tip 3 --grasp auto --hook 5,4 --no-prethread
```

팔이 움직이는 단계마다 `y`와 Enter를 기다립니다. 자세한 옵션은 [real_pick.py](scripts/real_pick.py) 맨 위에 있습니다.

## 폴더

| 경로 | 내용 |
|:--|:--|
| `scripts/` | 재구성, 장면 생성, 인식, 학습, 평가, 실제 로봇 코드 |
| `sim/` | 장면 JSON과 MJCF, `astra/`는 Astra에 보낸 질문과 답 |
| `data/` | 학습된 선택 모델과 주요 평가 결과 |
| `real/` | 보정값, 실제 실행의 자세, 계획, 결과 기록 |
| `charuco/` | 인쇄용 보정 보드 |

주요 코드:

| 단계 | 파일 |
|:--|:--|
| 재구성 | `extract_frames.py`, `run_colmap.py`, `align_charuco.py`, `dense_mvs.py` |
| 장면 | `make_scene_v1.py`, `build_mjcf.py`, `drop_test.py` |
| 인식 | `perception.py`, `loop_fit.py`, `hook_row.py` |
| 집기와 걸기 | `key_pick_eval.py`, `grasp_score.py`, `loop_hang.py`, `loop_insert_score.py` |
| 실물용 집기 | `flat_pinch_bench.py`, `key_pinch_bench.py`, `centre_grasp_bench.py` |
| 실제 로봇 | `handeye_solve.py`, `scene_register.py`, `real_pick.py` |

### 올리지 않은 것

원본 영상과 프레임, COLMAP 결과, 학습 데이터, 키포인트 네트워크 가중치, 로봇 카메라 원본 사진은 용량과 사생활 때문에 뺐습니다. 그래서 재구성을 처음부터 되풀이하거나, 가중치와 SAM3가 필요한 평가를 그대로 돌릴 수는 없습니다. `.pkl` 모델은 pickle 파일이므로 믿을 수 있는 출처에서 받은 것만 여세요.

## 한계

- 기운 링은 열쇠 몸통이 접근 방향을 막으면 집기 계획이 나오지 않습니다.
- 훅 위치 오차는 자세마다 조금씩 남습니다. 자동 보정도 걸이 전체의 이동만 맞춥니다.
- 손 안의 고리 위치는 직접 재지 않고 모델로 추정합니다.
- 실제 시험은 열쇠 두 종류, 훅 4와 5에서만 했습니다.

## 커밋 기록에 대해

작업 당시에는 git을 쓰지 않았습니다. 2026-12-23에 편집 기록에 남은 실제 중간 버전과 파일 수정 시각으로 커밋을 다시 구성했습니다. 작성 날짜(author date)는 원래 작업 시각이고, 커밋 날짜는 재구성한 날입니다. 모든 중간 상태가 남아 있지는 않아 일부 과거 커밋은 그대로 실행되지 않을 수 있습니다. 공개하면서 개인 경로와 SAM3 접속 키는 전체 기록에서 바꿨습니다.

## 참고한 것

- [RoboShadow](https://github.com/CSCG-FIT/roboshadow): 카메라 배치와 real-to-sim 절차
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): PiPER, RealSense D435i 모델 (각 폴더의 라이선스 적용)
- COLMAP / pycolmap, SAM3, MuJoCo
- 코드 작성과 실험에는 Claude Code를, 모양 제안과 설계 검토에는 GPT Astra를 함께 썼습니다.
