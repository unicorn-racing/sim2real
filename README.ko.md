<!-- ur-header:start -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-light.png" alt="UNICORN Racing" width="150">
  </picture>
</p>

<h1 align="center">sim2real</h1>

<p align="center"><b>Fitting the simulator to the real car: system identification, validation, and the hall twin pipeline</b></p>

<p align="center">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-2ED47A?style=flat-square">
  <img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch: fit" src="https://img.shields.io/badge/PyTorch-fit-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="status: research tools" src="https://img.shields.io/badge/status-research%20tools-FFD166?style=flat-square">
</p>

<p align="center"><a href="README.md">English</a> · <b>한국어</b></p>

<p align="center"><sub><a href="https://github.com/unicorn-racing/racestack">racestack</a> · <a href="https://github.com/unicorn-racing/pitwall">pitwall</a> · <a href="https://github.com/unicorn-racing/lidar2d-slam">lidar2d-slam</a> · <a href="https://github.com/unicorn-racing/ur-isaac">ur-isaac</a> · <a href="https://github.com/unicorn-racing/sim-assets">sim-assets</a> · <b>sim2real</b> · <a href="https://github.com/unicorn-racing/docs">docs</a></sub></p>

<p align="center">
  <img src="docs/img/sysid.gif" alt="real car vs simulator models" width="100%">
</p>

<p align="center"><sub>black: the real car. Coloured: simulator models restarted from the measured state every 2 s. The fitted Pacejka models follow it; the old model does not.</sub></p>

<table>
<tr>
<td width="33%" valign="top">

**📈 System identification**<br>
Tire, drivetrain and steering models fitted to real driving (command → motion).

</td>
<td width="33%" valign="top">

**🎯 Same ruler**<br>
Every simulator backend is scored against the real car with the same commands and initial state.

</td>
<td width="33%" valign="top">

**🎥 Video → twin**<br>
Lidar map + phone video → the hall's geometry and textures (Blender, COLMAP).

</td>
</tr>
</table>

<!-- ur-header:end -->


시뮬레이터(`sim`)를 실차에 맞추는 데 쓴 도구 모음이다. 시뮬레이터를 돌리는 데는 필요 없다. 데이터는 들어 있지 않다.
버전 0.1.1-beta (0.1.0-beta 때 연구실 원래 저장소에서 나눔, 옛 이력은 그 저장소에 있다; `CHANGELOG.md`).

| 폴더 | 내용 |
|---|---|
| `sysid/` | 실차 기록(명령 → 움직임)으로 차량 모델을 맞추는 코드와 결과(`sysid/out/`). 결과 `vehicle_params*.yaml`은 `python sysid/publish_params.py <sim>`으로 `sim`의 `ur_isaac/params/`에 낸다(`--check`로 같은지 확인) |
| `scripts/validate/` | 검증 하니스: 같은 명령·같은 초기 상태로 시뮬레이터 백엔드(numpy 모델, PhysX, O3)를 실차와 같은 자로 채점 |
| `scripts/closedloop/` | 홀에서 스택과 닫힌 고리로 돌린 결과를 실차와 비교 |
| `scripts/sensors/` | 실차 bag에서 센서 높이·장착 각·바닥 반사를 뽑는 도구 |
| `scripts/scene/`, `scripts/video/`, `blender/` | 라이다 지도와 폰 영상으로 홀 트윈을 만드는 파이프라인 (Blender, COLMAP) |
| `scripts/slip/`, `compare_scan_real.py`, `fit_floor_returns.py`, `check_steer_zero.py`, `check_sensor_frames.py` | 미끄럼·스캔·조향 0점·센서 좌표계 점검 |
| `docs/validation.md`, `docs/video_pipeline.md` | 방법과 결과 기록 |

## 결과 폴더 (`SIM2REAL_RESULTS`)

git에 없는 파일(이전 실행의 결과 폴더, 맞춘 모델, 준비한 데이터)은 두 폴더에서 찾는다. 환경 변수가 먼저, 없으면 설정 파일
(`$SIM2REAL_CONFIG`, 없으면 `~/.config/sim2real/paths.env`), 없으면 기본값이다. 설정 파일 형식은 `paths.env.example`
(`KEY=VALUE`, 셸에서 `source`해도 된다). 코드는 `s2r_paths.py`.

| 변수 | 내용 | 기본값 |
|---|---|---|
| `SIM2REAL_RESULTS` | 이 프로젝트의 날짜별 결과 폴더(`<YYYY-MM-DD>-<이름>/`) | `~/sim2real_results` |
| `SIM2REAL_LOC_RESULTS` | 2D 위치 추정 작업의 결과 폴더(실내 지도 `2026-11-14-real-room-map/numbers.json`) | `~/localization_results` |
| `SIM2REAL_PREP` | 다른 작업 사본의 `sysid/out/prep` (검증 하니스) | 없음 |

```bash
mkdir -p ~/.config/sim2real && cp paths.env.example ~/.config/sim2real/paths.env   # 고쳐 쓴다
export SIM2REAL_RESULTS=/data/sim2real_results                                      # 또는 한 번만 바꿀 때
```

문서의 명령 예(`R=$SIM2REAL_RESULTS/...`)는 이 변수가 셸에 있다고 본다(`source ~/.config/sim2real/paths.env`). yaml 파일
(`sysid/out/vehicle_params_v2.yaml`의 출처 칸, `scripts/validate/sessions/*.yaml`의 `prep`)은 `${SIM2REAL_RESULTS}/<폴더>`로 적는다.

## 설치와 실행

UR-Isaac(저장소 `ur-isaac`, 옛 `sim`) **0.2.0 이상**이 필요하다: 스크립트가 `ur_isaac`을 불러온다. 옛 설치의 conda 환경(`racing-sim`)은 그대로 쓴다.

### 에이전트로

코딩 에이전트(Claude Code, Codex, Gemini CLI 등)에 아래를 붙여 넣는다.

```text
https://github.com/unicorn-racing/sim2real 을 받아 README.ko.md를 읽고, "설치와 실행 → 직접"대로 이 컴퓨터에 준비해 줘.
"결과 폴더 (SIM2REAL_RESULTS)"대로 ~/.config/sim2real/paths.env도 만들어 줘.
끝나면 python sysid/publish_params.py <sim 작업 사본> --check 로 확인해 줘. sudo가 필요하면 먼저 물어봐.
```

에이전트는 `sim`과 `sim-assets`를 받고 `sim`의 `install.sh`로 환경을 만든 뒤, 결과 폴더 설정 파일을 만들고 확인 명령을 돌린다.
확인 명령은 `vehicle_params*.yaml` 두 파일마다 `same` 또는 `DIFFERENT`를 찍는다. 모두 `same`이면 된다.
실차 데이터는 연구실 서버에만 있어서 에이전트가 받아 오지 못한다.

### 직접

- `sim` (패키지 `ur_isaac`: RacingSim, 차·센서 설정, 단일 트랙 모델, O3 타이어 모듈, 홀·덕트 월드)과 그 에셋 묶음(`sim-assets`). `sim`의 `install.sh`로 만든 환경에서 돌린다
- 맞춤 코드는 PyTorch 환경, 영상 파이프라인은 Blender 5.2와 COLMAP 환경을 따로 쓴다
- 실차 데이터(ROS 1 bag, 변환한 npz)는 연구실 서버에만 있다

## 주의 (공개 전에 정리할 것)

- 스크립트의 기본 데이터 위치는 사용자 폴더 기준(`~`, `os.path.expanduser`)이다. 실차 데이터(`~/Dataset/...`, `~/imu_odometry/...`)는 들어 있지 않으니 자기 위치에 맞게 옵션으로 준다. 비공개 저장소로만 둔다.
- 단일 트랙 모델은 `sim`의 `ur_isaac/sim/single_track_model.py` 하나뿐이다. `sysid/single_track_model.py`는 그것을 다시 내보낸다.
