# 홀 영상 → 카메라 자세 → 지도 맞춤 → 텍스처 굽기 (B6 준비, 2026-11-23)

사용자가 실제 홀(`kd_1111_v1`)을 폰으로 찍어 오면(계획 `plan-sim-realism.md` 7.2, 5.2 B6~B8) 이 순서로 돌린다.
영상 → 프레임 고르기 → COLMAP 자세와 점구름 → 라이다 지도(pcd, m)와 바닥 좌표계 F에 맞춤 → 깨끗한 홀 메시(hall v1)에 굽기 → USD.
코드는 `scripts/video/`와 `blender/`(`bake_from_photos.py`, `uv_atlas.py`, `render_synthetic_video.py`).
시험 결과(합성 영상과 실제 iPhone 프레임): `$SIM2REAL_RESULTS/2026-11-23-video-pipeline/`.

## 0. 찍을 때 (사용자에게 전할 것)

- 1x 렌즈(광각 0.5x 말고), 4K 30 fps, **노출·초점 잠금**(카메라 앱에서 길게 눌러 AE/AF 잠금). 가능하면 "HDR 비디오" 끔
  (켜도 됨: 파이프라인이 HLG를 SDR로 톤매핑한다. 다만 톤 곡선이 바뀌어 색이 달라진다, 아래 3).
- 영상 둘: 차 높이(바닥 위 20~30 cm, 앞을 보며 천천히)와 서 있는 높이(벽을 2~4 m 거리에서 옆으로 보며 걷기). 각 3~5분.
- 천천히(걷는 속도의 반, 0.5 m/s 아래), 빠른 회전 없이, **처음 자리로 돌아와 끝내기**(고리 닫힘). 사람이 화면에서 움직이지 않게.
- 홀의 큰 면(광택 바닥, 흰 벽, 커튼)은 무늬가 적어 SfM이 약하다. 문, 기둥, 패널, 가구가 늘 화면에 조금씩 들어오게.

## 1. 넣을 곳

```
RAW=~/Dataset/hall_video/<YYYY-MM-DD>/        # 폰에서 옮긴 원본(.MOV), 이후 읽기만
    car.MOV  stand.MOV  [notes.txt: 찍은 시각, 렌즈, HDR 켬/끔]
WORK=~/rsim_video_work/<YYYY-MM-DD>/          # 중간 산물(프레임, COLMAP DB, 깊이맵); 결과 폴더에 넣지 않음
R=$SIM2REAL_RESULTS/<YYYY-MM-DD>-hall-video/   # 작은 결과(json, 그림, USD+텍스처)
```

파일 이름(확장자 뺀 것)이 영상 이름이 되고, 프레임 하위 폴더와 COLMAP 카메라(영상마다 내부 변수 하나)가 된다.

## 2. 명령

환경: `PY=~/miniforge3/envs/rsim/bin/python`, `BL=~/opt/blender-5.2.4/blender`,
`H=$SIM2REAL_RESULTS/2026-11-23-hall-v1/usd`. 작업 사본 폴더에서 돌린다.
GPU를 쓰는 단계(COLMAP 특징·매칭·dense, Blender의 합성 렌더)는 `nvidia-smi`로 6 GB 이상 빈 것을 보고 한 번에 하나만.

```bash
# 1) 프레임: 흐림 거르기 + 움직임에 고른 간격, 영상마다 최대 300장, 긴 변 1920
$PY scripts/video/extract_frames.py --input $RAW/car.MOV $RAW/stand.MOV --out $WORK/frames --fps-out 1 --max-frames 300
#    HDR(HLG)이면 자동 톤매핑. 굽기에 선형 빛을 쓰려면 --hdr linear (16-bit PNG를 <name>_linear/에 더 씀)

# 2) COLMAP (GPU SIFT, 순차 + 고리 닫힘 쌍, incremental mapper, 왜곡 펴기)
$PY scripts/video/run_colmap.py --frames $WORK/frames --work $WORK/colmap --camera-model RADIAL
#    선택: --dense (patch_match, 640 px, 광도만; 아래 시간 참고), --mapper global

# 3) 지도에 맞춤: 먼저 라이다 pcd에 (지도 좌표계의 기준), 그 결과에서 시작해 홀 메시에 (굽기에 씀)
$PY scripts/video/align_to_map.py --model $WORK/colmap/undist/sparse_txt --out $WORK/align_pcd --target pcd \
    --cam-height car=0.25 stand=1.5
$PY scripts/video/align_to_map.py --model $WORK/colmap/undist/sparse_txt --out $WORK/align_mesh --target mesh \
    --init $WORK/align_pcd/alignment.json

# 4) 굽기: 아틀라스 → 투영(최적 시점, 노출 맞춤) → USD
$BL -b --factory-startup -P blender/bake_from_photos.py -- prepare $H/hall_v1_flat.blend $WORK/bake
$PY scripts/video/project_texels.py --bake $WORK/bake --cameras $WORK/align_mesh/cameras_F.json
$BL -b --factory-startup -P blender/bake_from_photos.py -- apply $WORK/bake --name hall_v1_flat_baked
OMNI_KIT_ACCEPT_EULA=YES ~/miniforge3/envs/racing-sim/bin/python scripts/scene/check_usd_isaac.py \
    --usd $WORK/bake/usd/hall_v1_flat_baked.usda --json $R/isaac_check.json --render $R/isaac_render.png \
    --eye 9.256 3.786 1.0 --target 18.93 1.26 1.5 --focal 14 --dome 0 --sun 0 \
    --sphere-light 11 3 5 45000 15 2 5 45000 13 6 5 45000 --patches 320 200 150 200 320 420 500 420
#    (2026-11-23: 정적 검사 모두 OK, 텍스처 렌더도 나옴. 그 뒤 검사기의 두 번째 렌더(텍스처 입력을 실시간으로 끊음)에서
#     RTX GPU crash가 두 번 났다. hall_v1_flat.usda로는 안 남. json이 안 써지면 로그의 [OK] 줄과 PNG로 판단)

# 5) 결과 폴더로: json들, 그림, USD + textures/ (수십 MB)
cp $WORK/frames/frames.json $WORK/colmap/colmap_report.json $R/; cp $WORK/align_pcd/alignment.json $R/alignment_pcd.json
cp $WORK/align_mesh/alignment.json $R/alignment_mesh.json; cp $WORK/bake/baked/project_report.json $R/
cp -r $WORK/bake/usd $R/usd
```

`--cam-height`는 영상 이름=카메라 높이(m) 사전값이다. 주면 축척 찾기가 그 주변 ±25 %만 보고, 안 주면 지도와 구름의 크기 비로 넓게 찾는다
(합성 시험은 사전값 없이 맞았다). 영상 둘이 한 모델로 묶이지 않으면(2단계 출력의 `models` > 1) `colmap_report.json`의 모델마다
`--model $WORK/colmap/sparse_txt/<k>`로 따로 맞추고(왜곡 펴기는 가장 큰 모델만 함: 다른 모델은 `colmap image_undistorter`를 직접),
`cameras_F.json`을 합쳐 4)에 넣는다.

## 3. 무엇을 확인하나 (넘으면 멈추고 연구노트에 적기)

| 단계 | 볼 곳 | 기대 | 아니면 |
|---|---|---|---|
| 프레임 | `frames.json`: `n_selected`, `n_rejected_blur`, `info.hdr`, `info.rotation_deg` | 영상마다 거의 목표 수, 흐림으로 버린 칸 < 10 % | 흐림이 많으면 `--min-sharp-rel 0.4`; 세로 영상이면 회전이 적용됐는지 프레임을 눈으로 |
| COLMAP | `colmap_report.json` `best.per_video`, `mean_reproj_error_px`, `cameras` | 영상마다 등록 ≥ 90 %, 재투영 < 1 px, 모델 1개, RADIAL의 f가 영상끼리 비슷 | 등록이 낮으면 `--overlap 20 --loop-every 3`, 또는 `--matching exhaustive`(300장까지 몇 분) |
| 맞춤(pcd) | `alignment.json` `floor.angle_to_camera_up_deg`, `coarse.second_peak_ratio`, `result.cloud_to_target_m`, `camera_height_m` | 바닥 각 < 10°, 둘째 봉우리 비 < 0.8, 구름→pcd 중앙값 < 5 cm, 10 cm 안 > 60 %, 카메라 높이가 실제(차 ~0.25, 서서 1.3~1.7 m) | 높이가 틀리면 축척이 틀린 것: `--cam-height`를 주고 다시; 둘째 봉우리가 높으면 yaw 모호(대칭 홀): 결과 그림으로 확인 |
| 맞춤(mesh) | 같은 표, `--target mesh` | 구름→메시 중앙값이 pcd와 비슷하거나 작음; 두 맞춤의 카메라 위치 차가 몇 cm | 차가 10 cm를 넘으면 hall v1 메시와 실제가 다른 곳(커튼, 물체): 그 면의 굽기를 믿지 말 것 |
| 굽기 | `project_report.json` 묶음마다 `seen_frac`, `seen_below_2m_frac`, `exposure.gain_min/max` | 2 m 아래 바닥·벽·커튼 대부분이 보임; 이득이 0.5~2 안(노출 잠금이면 거의 1) | 안 보인 텍셀은 회색 대신 이웃 색으로 채워져 있다(`*_coverage.png`로 확인) |
| USD | `check_usd_isaac.py` json | metersPerUnit 1, Z-up, 텍스처 상대 경로와 풀림, MaterialX 없음 | B0/B2와 같음 |

## 4. 이 기계에서 걸린 시간 (2026-11-23, GPU는 다른 작업과 나눠 씀)

| 단계 | 합성 시험 (영상 2개 × 200 프레임 → 198장, 1280×720) | iPhone 프레임 150장 (1280×720) | 4K 영상 2개 × 3~5분 (추정) |
|---|---|---|---|
| 프레임 고르기 | 2 s | 6 s | 첫 패스가 영상 전체를 640 px로 풂: 영상마다 몇 분(추정) |
| 특징 + 매칭 | 2 + 3 s (GPU 한가함) | 57 + 10 s (GPU 100 % 공유) | 600장, 1920 px: 수 분(추정) |
| mapper (CPU) | 184 s | 34 s | 600장: 10~30분(추정) |
| dense (선택) | 가벼운 설정(640 px, 원본 8장, 3회, 광도만): 415 + 8 s. COLMAP 기본(1000 px, 20장, 5회, 두 패스)은 약 6 s/장·패스 → 약 40분이라 중간에 멈춤 | | 600장이면 가벼운 설정으로 약 20분(추정). 메시 맞춤에서 0.3 → 0.7 cm로 오히려 나빴고, pcd 맞춤은 4.5 → 2.8 cm로 나아짐 |
| 맞춤 pcd / mesh | 31 s / 10 s (dense 구름으로 47 / 43 s) | | 비슷 |
| 굽기 prepare / 투영 / apply | 4 s / 61~70 s / 1 s (텍셀 450만, 2 cm) | | 투영은 프레임 수에 비례: 600장 약 3~4분(추정) |
| Isaac USD 검사 | 78 s | | |

최대 메모리(`/usr/bin/time -v`): 투영 2.2 GB, 맞춤 0.45~1.1 GB, COLMAP 래퍼 1.1 GB(COLMAP 포함), dense 1.6 GB, Blender 렌더 1.1 GB,
Isaac 검사 6.1 GB. 24 GB 한도 안.

## 5. 정해 둔 것과 이유

- **프레임.** 흐림은 640 px 회색의 라플라시안 분산, 가까운 이웃(±0.2 s)의 중앙값 대비 0.5 아래면 버림(합성: 흐린 53장 중 고른 것에
  든 것 0). 간격은 움직임(이웃 프레임 차의 누적)에 고르게 해서 멈춰 선 구간은 덜 뽑는다. 영상마다 COLMAP 카메라 하나.
- **HDR.** iPhone "HDR 비디오"는 HEVC Main10, BT.2020, HLG. 기본은 zscale로 선형 → BT.709 원색 → hable 톤매핑 → 8-bit JPEG.
  합성 HLG 사본에서 톤매핑한 프레임은 SDR 원본과 PSNR 23~26 dB, 평균 밝기 약 12 % 어둡다(톤 곡선이 다름; 자세에는 영향 없음,
  굽기의 노출 맞춤이 전체 밝기는 잡지만 곡선 모양은 못 잡음). 색을 맞춰야 하면 `--hdr linear`의 16-bit 선형 PNG를 굽기에 쓴다
  (`cameras_F.json`의 `image`를 그 폴더로 바꾸면 `project_texels.py`가 16-bit를 선형으로 읽는다). PIL은 16-bit RGB PNG를 8-bit로 잘라 읽으니 open3d나 ffmpeg로 읽을 것.
- **메타데이터.** mp4에는 프레임마다 노출이 없다(사진 EXIF에만). 그래서 굽기에서 프레임마다 이득을 푼다(합성: 넣은 ±0.3 EV 노출 변화와
  상관 0.999, 로그 오차 RMS 0.005). QuickTime 태그(제조사, 기종, 35 mm 환산 초점거리)는 `frames.json`에 남기고, 35 mm 환산값이 있으면
  초점거리 사전값(대각 규칙)으로 COLMAP에 준다(사전값일 뿐; 합성에서 882 px 사전값 → 931 px로 맞춤, 참값 931.2).
- **카메라 모델.** 기본 RADIAL(f 하나, k1, k2). OPENCV는 합성에서는 맞았지만(f 931.1/931.4) 실제 iPhone 150장에서 fx 855, fy 821로 갈라졌다
  (ARKit 851; 폰 화소는 정사각형). SIMPLE_RADIAL은 같은 프레임에서 자세가 나빴다(아래 결과).
- **고리 닫힘.** 어휘 트리가 이 기계에 없어서(내려받기 필요) 직접 만든 쌍: 같은 영상의 다음 10장 + 모든 영상의 5장마다 하나끼리 전부.
  두 영상이 한 모델로 묶인 것도 이 쌍 덕분이다. 어휘 트리가 생기면 `--matching sequential --vocab-tree <파일>`.
- **맞춤.** 특징 없이 기하만: 카메라 위 방향 평균으로 바닥 평면을 고르고, 위에서 본 수직면 그림의 교차상관으로 축척·yaw·xy를 찾고,
  축척 있는 점-평면 ICP(7자유도)로 다듬는다. FPFH+RANSAC은 축척을 먼저 알아야 해서 쓰지 않았다.
- **pcd와 메시 둘 다에 맞추는 이유.** pcd는 실제 홀(지도 기준), hall v1 메시는 그 근사다(벽 3 cm, 물체 상자 수십 cm 차, `2026-11-23-hall-v1`).
  사진을 메시에 칠하므로 굽기에는 메시에 맞춘 자세를 쓴다. 합성 시험에서 메시가 세계일 때 pcd에 맞춘 자세는 4.5 cm 어긋났고 그만큼 굽기가 나빠졌다
  (PSNR 30.1 → 23.9 dB). 실제 영상에서는 반대로 pcd가 세계라, 두 맞춤의 차가 곧 "메시가 실제와 다른 정도"다.
- **굽기는 알베도가 아니라 그 조명에서 본 색(radiance)이다.** 그림자, 천장 조명의 반사, 광택 바닥의 비침이 그대로 들어간다.
  알베도로 나누는 일(조명 빼기)은 B7(HDRI, 조명 모델)의 몫이다. 그래서 굽기 USD에는 조명을 넣지 않았다.
  Isaac에서 이 텍스처를 조명과 함께 쓰면 빛을 두 번 받는다(그대로 두거나, emissive로 보이거나, B7 뒤에 다시 굽기).
- **텍셀.** 2 m 아래도 위도 2 cm(천장 5 cm). 홀 v1의 거칠기·법선은 1 m 반복 타일(가짜) 그대로 두고 기본색만 바꾼다. 아틀라스는 재질 묶음마다 하나.

## 6. 합성 시험으로 확인한 것과 못 한 것

확인(합성, 참값 있음): 영상 2개(차 높이 0.25 m, 서서 1.5 m, 한 바퀴 42 m, 노출 흔들림 ±0.3 EV, 흐린 프레임 15 %, 잡음, HEVC)
→ 198장 모두 한 모델에 등록, 재투영 0.46 px, SfM만의 자세 오차 0.3 cm·0.02°, 메시에 맞춘 자세 0.3 cm, pcd에 맞춘 자세 4.5 cm·0.24°(메시와 지도의
차, 거의 다 높이 −4.2 cm), 축척 오차 +0.2 %(pcd)·0.0 %(메시), 굽기 PSNR 30.1 dB(참 자세로 구워도 30.3 dB: 영상 압축·잡음·재표본이 한계).
실제 iPhone 프레임 150장(1280×720, 61 m): ARKit과 중심 차 중앙값 2.0 cm, 회전 0.5°(RADIAL). 숫자는 결과 README.

못 한 것: 실제 홀은 무늬가 훨씬 적다(합성 텍스처는 SIFT에 너무 좋음). 광택 바닥의 반사와 움직이는 사람은 SfM과 굽기를 모두 흐린다.
롤링 셔터, 손떨림 보정(전자식, 프레임마다 내부 변수가 조금 바뀜), 실제 iPhone 동영상의 렌즈 보정은 합성에 없다.
실제 프레임(iPhone 150장)으로는 COLMAP과 ARKit의 일치만 봤다(장소가 달라 지도 맞춤 불가).
