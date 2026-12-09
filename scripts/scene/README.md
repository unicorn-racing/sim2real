# scripts/scene/

실차 라이다 지도에서 홀의 기하를 뽑아 "장면 설명서" `scene_spec.json`을 만들고(B1), Blender → USD 결과를 Isaac에서 확인한다(B0, B4).
계획: `plan-sim-realism.md` 5.2, 5.4. 결과(2026-11-23): `$SIM2REAL_RESULTS/2026-11-23-scene/`.

## 도구 (B0, 2026-11-23 설치, 사용자 디렉터리와 새 conda 환경만)

| 도구 | 판 | 위치 | 확인 |
|---|---|---|---|
| Blender | 5.2.4 LTS (공식 tarball, SHA256 `2fd14c50…1d2d86` 게시값과 일치) | `~/opt/blender-5.2.4/` | `blender -b --version`, B0 정육면체 굽기와 USD 내보내기 |
| COLMAP | 4.2.1, conda-forge `cuda_129gpl` 빌드 (CUDA 12.9 런타임, 드라이버 580 = CUDA 13.0까지) | conda 환경 `rsim-scene` (python 3.11) | GPU SIFT로 특징 추출 |
| gsplat | 1.5.3 (`+pt24cu124` 미리 빌드한 wheel), torch 2.4.1+cu124 | conda 환경 `rsim-scene-gs` (python 3.10) | `smoke_gsplat.py`: 1000개 가우시안 래스터화와 역전파 |

COLMAP 4.2.1과 미리 빌드한 gsplat wheel은 한 환경에 함께 들지 않는다(COLMAP의 poselib이 python 3.10 빌드가 없고, gsplat wheel은 cp310과 torch 2.4까지만 있다). 그래서 환경이 둘이다. nvcc, 시스템 CUDA, sudo는 쓰지 않았다.

## 스크립트

| 스크립트 | 환경 | 하는 일 |
|---|---|---|
| `pcd_to_scene_spec.py` | `rsim` (open3d, CPU) | pcd → `scene_spec.json`. 바닥 평면(RANSAC 뒤 0.5 m 칸 중앙값에 robust 평면을 반복해 맞춤) → 바닥 좌표계 F(바닥 z = 0, GLIM yaw 유지) → 평면(3 cm RANSAC + 평면 안 영역 키움, 2 m 아래 점에 무게) → 거친 수직면(10 cm, 커튼 등) → 남은 점 묶음(DBSCAN 12 cm, 상자 또는 원기둥) → 문 후보 → 모든 점에서 가장 가까운 프리미티브 면까지의 거리. 약 45~80 s, 최대 RSS 0.83 GB |
| `scene_geom.py` | | 평면 맞춤, 평면 안 래스터와 다각형, 최소 넓이 사각형, 원 맞춤, 점-프리미티브 거리 |
| `plot_scene_spec.py` | `rsim` | 위에서 본 그림(2 m 아래, 위), 거리 지도와 히스토그램, 바닥 평탄도, 벽 정면도(문 후보), 투시도 셋 |
| `report_scene_spec.py` | `rsim` | `scene_spec.json`에서 표(markdown) |
| `check_usd_isaac.py` | `racing-sim` (Isaac Sim 6.2, GPU) | Blender가 낸 USD를 창 없이 열어 metersPerUnit, upAxis, 크기, 텍스처 상대 경로와 풀림, 재질 연결, MaterialX 없음, RTX 렌더에서 텍스처가 보이는지 |
| `smoke_gsplat.py` | `rsim-scene-gs` (GPU) | gsplat 설치 확인 |
| `hall_v1_layout.py` | `rsim` | `scene_spec.json` + pcd → `hall_v1_layout.json`(홀 v1을 만드는 수: 직각 외곽의 벽선, 벽 기울기, 커튼 단면·기울기·아래 끝, 커튼 뒤 기둥, 패널, 바닥·천장 높이장, 남길 물체). 외곽의 모양(변의 순서)은 손으로 적고 변의 위치는 점에서 잼. 약 4 s, 최대 RSS 0.43 GB |
| `render_hall_views.py` | `racing-sim` (GPU) | 홀 USD 여럿을 같은 차 높이 시점에서 RTX 렌더, 한 장으로 모음(조명 없는 USD는 첫 v1의 조명을 빌림) |
| `make_side_by_side_gif.py` | `rsim` | `drive_hall_demo.py` 프레임 폴더 둘을 나란히 한 GIF로 |
| `drive_hall_demo.py` | `racing-sim` (GPU) | `RacingSim`(physx, 지도 없음) + `unicorn_sim.worlds.hall.spawn_hall`로 홀에서 11-11 GT 경로를 pure pursuit로 따라가며 따라가는 카메라 프레임. `racing_sim.py`는 고치지 않음. 이 설정에서 관절 차의 메시가 RTX 카메라에 그려지지 않아(2026-11-23) 물리 없는 차 USD 사본을 링크마다 시뮬레이션 자세에 놓아 그림. `--straight`는 벽 충돌 확인 |
| `scan_vs_hall.py` | `rsim` (+ `scripts/compare_scan_real.py`) | 실차 Hokuyo 스캔과 같은 자세(GLIM GT, 빔마다 시각)에서 홀 메시에 쏜 광선(open3d)의 빔별 비교, 표와 위에서 본 GIF |
| `hall_cloud_distance.py` | `rsim` | pcd 점 → 홀 메시 거리(높이 띠별) |

```bash
R=$SIM2REAL_RESULTS/2026-11-23-scene
~/miniforge3/envs/rsim/bin/python scripts/scene/pcd_to_scene_spec.py --out $R/scene_spec.json --labels /tmp/rsim_scene_scratch/point_labels.npz
~/miniforge3/envs/rsim/bin/python scripts/scene/plot_scene_spec.py --spec $R/scene_spec.json --labels /tmp/rsim_scene_scratch/point_labels.npz --outdir $R/figs
~/miniforge3/envs/rsim/bin/python scripts/scene/report_scene_spec.py --spec $R/scene_spec.json > $R/b1_tables.md
OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/racing-sim/bin/python scripts/scene/check_usd_isaac.py \
    --usd $R/b0_cube/cube_1m.usda --size 1 1 1 --render $R/b0_cube/isaac_render.png --json $R/b0_isaac_check.json
```

`--labels` npz에는 점 사본(바닥 좌표계)이 들어 있어 결과 폴더가 아닌 곳에 둔다.

## `scene_spec.json` (schema `racing-isaac-sim/scene_spec v0.1`)

- `frames.T_floor_from_map`, `T_map_from_floor` (4×4): p_F = R p_map + t. R은 바닥 법선을 +z로 보내는 가장 작은 회전, t = (0, 0, d). GLIM yaw를 그대로 두어 F의 xy는 2D 지도의 xy와 기울기만큼만 다르다(이 방에서 높이 1 m당 약 2.8 cm).
- `floor_fit`: 기울기, 기울기 방향, 0.5 m 칸 중앙값의 평면 오차, 이차면으로 본 휨, 반복 기록.
- `wall_vertical_check`: 큰 벽마다 기울기(위가 방 밖으로 기운 각), 마주 보는 벽 쌍의 대칭 부분(휨)과 남는 기울기.
- `floor`, `surfaces[]`: `plane` (a, b, c, d; 단위 법선, n·p + d = 0), `frame` (origin, u, v; 수직면은 origin이 z = 0이라 v ≈ 바닥 위 높이), `uv_range`, `polygon`(F의 3D 꼭짓점, 0.05 m 래스터의 바깥 경계를 RDP 5 cm로 줄임), `polygon_uv`, `area_m2`, `coverage`, `n_points`, `residual` (`all`, `below_focus`, `above_focus`: 중앙값, p95, RMS, 최대; 자기 점의 평면까지 거리), `class`, `material.suggested`(사진 없이 정한 이름, "unverified"), `lidar_intensity: null`(흐름 C가 채움), 수직 벽은 `normal_into_room`, `lean_top_away_from_room_deg`.
- `door_candidates[]`: 벽 id, 벽의 u 구간, 폭, 근거(0.4~1.9 m의 벽 칸 비율, 2.3~2.8 m 문틀 위 벽 칸, 뒤/앞에 점이 있는 칸), `confidence`.
- `objects[]`: `primitive` box(`center`, `size`, `yaw_deg`, z축 정렬) 또는 cylinder(`center_xy`, `radius`, `z_range`, 옆면만), `class`, `residual`(점에서 프리미티브 면까지), `visible_below_focus`.
- `summary.cloud_to_primitives`: 모든 점에서 가장 가까운 유한 프리미티브 면까지의 거리(높이 구간별).

**id(`S…`, `O…`, `D…`)는 실행마다 바뀐다**(RANSAC 순서). 바닥 기울기와 거리 통계는 실행 사이에 0.001°, 0.5 mm 안에서 같고, 문 후보 수와 커튼 쪽 벽의 기울기는 실행마다 조금 다르다.
