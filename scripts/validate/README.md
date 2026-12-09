# scripts/validate/ — 검증 하니스 (실차 대 sim, 공통 자)

실차 주행(2026-11-11 `Learning_based_io`, sysid의 held-out 19주행)을 **같은 명령, 같은 초기 상태**로 어떤 sim 설정에든 넣고,
sysid와 똑같은 방식으로 점수를 낸다. 방법, 정의, 첫 점수표, 한계는 [docs/validation.md](../../docs/validation.md).

## 파일

| 파일 | 하는 일 |
|---|---|
| `windows.py` | 준비된 주행(`sysid/out/prep`) 읽기, held-out 나누기, 창 프로토콜(`PROTOCOLS`), 창마다 초기 상태·이력·명령(`InitBatch`), 참값 |
| `backends.py` | 백엔드 하나의 인터페이스 `reset(state)` → `step(cmd_erpm, servo, dt)` → 상태. `NumpyBackend`(맞춘 모델), `SingleTrackBackend`(`RacingSim` `single_track`), `PhysxBackend`(`RacingSim` physx, 차 여러 대) |
| `scores.py` | 창마다 오차(vx, vy, 요레이트, 바퀴 속도 RMSE, 위치·방향 어긋남, 요레이트 치우침), 그룹 요약(주행 사이 평균 ± 표준편차, 창 전체 평균·p90), 표, 그림, 센서 점수 자리(`sensor_scores`, 아직 없음) |
| `run_validate.py` | 설정 하나를 모든 프로토콜로 돌려 `scores.json`, `table.md`, `windows.npz`, 그림을 쓴다 |
| `diff.py` | 두 결과 폴더의 차이 표: 그룹 요약 나란히, 같은 창끼리 짝지은 차(주행 단위 부트스트랩 95 % 구간), 창마다 최대 차(0이면 비트까지 같음) |
| `session.py`, `sessions/` | 다른 날의 기록을 두 번째 held-out 세션으로(`--session`): 주행 목록, 등급, 타이어 키, 그날의 서보 0점, ERPM per m/s, IMU 장착(`imu:`). `ifac_0807.yaml`: 2026-08-07, 7주행(docs/validation.md 8절) |
| `fit_day_zero.py` | 다른 날의 조향 0점을 맞춘 모델(numpy)의 요레이트 치우침 = 0으로, 채점하지 않는 주행에서 |
| `repeatability.py` | E0: 실차끼리의 반복성(같은 명령·같은 상태 구간 짝의 1초 어긋남), 모든 통과선의 바닥 |

## 돌리기

```bash
cd <repo>
# 맞춘 numpy 모델 (Isaac 없음, 수 초)
~/miniforge3/envs/racing-sim/bin/python -B scripts/validate/run_validate.py --backend numpy --out OUT/numpy
# RacingSim single_track, physx (Isaac; 한 번에 Isaac 하나, 시작 전에 GPU 남은 메모리 6 GB 이상을 스스로 확인)
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=<repo>:$PYTHONPATH     # worktree에서는 PYTHONPATH로 자기 사본을 먼저
systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
  ~/miniforge3/envs/racing-sim/bin/python -B scripts/validate/run_validate.py --backend physx --suspension real \
  --device cuda:0 --num-envs 256 --out OUT/physx_real_gpu
# 두 결과의 차
python -B scripts/validate/diff.py OUT/physx_stock_gpu OUT/physx_real_gpu
# 실차의 반복성
python -B scripts/validate/repeatability.py --out OUT/e0
```

주요 옵션: `--protocols w2,w5,reset2,reset5,h1115`(기본은 앞의 넷), `--runs`(주행 몇 개만), `--subset n`(n번째 창마다),
`--device cpu|cuda:0`(physx는 CPU와 GPU가 다른 차다: docs 참고), `--num-envs`(한 장면의 차 수 = 한 번에 도는 창 수; 256 권장,
512부터 GPU broadphase 용량 경고가 난다), `--settle-s`(physx 안정 구간, 기본 0.1 s), `--no-resync`, `--no-set-steer`,
`--session FILE`(다른 세션), `--heading-fix`(IMU 축 틀어짐을 방향에 −eps로; docs/validation.md 9절), `--replay-1115`(2026-11-15 재생 그대로: 안정 1 s, 다시 맞춤, 조향 관절 안 씀), `--spacing`(차 사이 거리, 기본 20 m). physx 차의 조향 구동기: `--steer-actuator fitted`(맞춘 servo: 죽은 시간 54.5 ms + 1차 지연 10.4 ms + 속도 제한, `--steer-options k=v`; docs/o3_slip.md).

## 프로토콜

| 이름 | 창 | 점수 | 출처 |
|---|---|---|---|
| `w2` | 2 s, 0.25 s마다, 지평 0.5/1/2 s, 100 Hz | 주행 사이 평균 ± 표준편차 | sysid README 6절 표(11-12), `out/metrics.json` |
| `w5` | 5 s, 0.4 s마다, 지평 1/2/5 s | 주행 사이 | 계획 3절 |
| `reset2`, `reset5` | 주행 전체, 2 / 5 s마다 참값으로 되돌림, t = 1 s부터 | 창 전체 평균(p90) | 2026-11-14 `replay_real_commands.py` |
| `h1115` | held-out normal 6주행, 2 s 창 1 s마다 t = 2 s부터, 200 Hz | 창 전체 평균(p90) | 2026-11-15 handling `prep_windows.py` |

모든 그룹에 grip, slip, 스핀을 뺀 slip(`slip_nospin`), 스핀 창(`spin`: 창 안에서 |옆미끄럼각| > 45°(1 m/s 넘을 때)
또는 |요레이트| > 4 rad/s; GLIM 정확도를 모르는 구간)을 따로 낸다. 타이어별(taped/normal/slick) 표와 상자 그림도 낸다.

## 새 백엔드 넣기

`backends.Backend`를 상속해 `reset(batch) -> StepOut`, `step(cmd_erpm, servo, dt) -> StepOut`을 만든다. `batch`는
`windows.InitBatch`: 창 시작의 실측 상태(뒷바퀴 축 중심의 자세, 차체 속도, 요레이트, 바퀴 속도, 조향각)와 그 앞 1 s의
명령·실측 이력. `StepOut`은 뒷바퀴 축 중심 기준(ROS `base_link`)이고, 점수는 실차 IMU 점·축으로 옮겨 GLIM과 견준다.
`run_validate.py`의 `--backend` 선택지에 이어 붙이면 된다. 센서 점수는 `StepOut.sensors`와 `scores.sensor_scores()`에 자리만 있다.
