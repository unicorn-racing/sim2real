# blender/

홀(정적 환경) 모델링용 bpy 스크립트. 계획: `plan-sim-realism.md` 5.2(B0, B2~B4)와 5.4.

## 판 고정

`VERSION`에 적은 Blender 5.2.4 LTS 하나만 쓴다(공식 tarball, 게시된 SHA256과 맞춤, sudo 없이 `~/opt/blender-5.2.4/`에 풂).
창 없이 `blender -b --factory-startup -P <script.py> -- <인자>`로만 돌린다. `--factory-startup`으로 사용자 설정과 애드온을 빼서 결과가 판에만 달리게 한다.

## 내보내기 규칙 (B0에서 Isaac Sim 6.2로 확인함, 2026-11-23)

- 재질은 모두 Blender에서 이미지로 굽는다: albedo(DIFFUSE, 색만), roughness, normal(tangent), AO.
- 구운 이미지로 만든 Principled BSDF 재질을 `wm.usd_export`로 내보낸다:
  `generate_preview_surface=True`, `generate_materialx_network=False`(MaterialX 쓰지 않음),
  `convert_orientation=False`(Blender가 이미 Z-up), `convert_scene_units="METERS"`,
  `export_textures_mode="KEEP"`(텍스처는 USD 옆 `textures/`에 미리 저장), `relative_paths=True`.
- Principled BSDF에는 AO 입력이 없어서 내보낸 뒤 Blender에 딸린 `pxr`로 `UsdPreviewSurface.inputs:occlusion`에 AO 텍스처를 잇는다.
  Isaac RTX가 occlusion을 렌더에 쓰는지는 확인하지 않았다(값이 붙고 경로가 풀리는 것까지만 확인).
- 확인: `scripts/scene/check_usd_isaac.py`(metersPerUnit, upAxis, 크기, 텍스처 상대 경로와 풀림, 재질 연결, MaterialX 없음, RTX 한 장 렌더에서 텍스처가 보이는지 — 텍스처 입력을 끊은 같은 장면과 비교).

## 스크립트

| 스크립트 | 하는 일 |
|---|---|
| `b0_cube_test.py` | B0 첫 시험: 1 m 정육면체 + 구운 텍스처 4장 → `cube_1m.usda` + `textures/`. `blender -b --factory-startup -P blender/b0_cube_test.py -- <out_dir>` |
| `b2_hall_from_spec.py` | B2 시작판(prototype): `scene_spec.json` → `room_v0.usda` + `.blend`. 바닥 다각형(삼각형으로 나눔), 벽마다 깨끗한 4각형 하나(맞춘 평면 위, 2 m 아래 발은 z = 0까지), 천장 다각형, 물체 상자·원기둥, UV는 실제 m. 충돌용은 따로 `/root/collision`(바닥 판 0.2 m, 벽 뒤 0.1 m 상자, 2 m 아래 물체 상자, USD purpose `guide`). 재질은 이름별 단색 임시값. `blender -b --factory-startup -P blender/b2_hall_from_spec.py -- <scene_spec.json> <out_dir>` |
| `b2_hall_v1.py` | B2 홀 v1: `hall_v1_layout.json`(`scripts/scene/hall_v1_layout.py`) → `hall_v1_<flat|mapped>.usda` + `.blend` + `textures/` + `_raycast.npz`(CPU 레이캐스팅용 삼각형, 부분 이름). `flat`(기본): 바닥 z = 0(외곽 직사각형들), 바닥 띠에서 잰 벽선에 수직 벽(닫힌 외곽, 모서리 이어짐), 커튼은 벽 앞의 따로 된 면(1.0-2.5 m에서 잰 주름 단면, 아래 틈), 커튼 뒤 기둥, 북쪽 벽 패널 하나, 천장 두 높이(격자, 우물), 바닥에 선 물체만(1 m 위에서 시작하는 것, 천장 등, 커튼 조각은 뺌; 0.2-1 m에서 뜬 상자는 다리 넷을 가정). `mapped`(as-mapped): 같은 부분이 지도의 휨을 따름(바닥 높이장, 벽 기울기, 커튼 기울기, 칸마다 천장 높이). 충돌용은 `/root/collision`(purpose guide, UsdPhysics 삼각형 메시: 바닥, 벽 뒤 0.2 m 상자 2 m까지, 기둥, 바닥에 선 물체), 임시 조명 `/root/lights`(구 조명 20개). 재질은 numpy로 만든 1 m 주기 텍스처(albedo, roughness, normal; 사진 아님, Cycles 굽기 아님), UV는 m. `blender -b --factory-startup -P blender/b2_hall_v1.py -- <hall_v1_layout.json> <out_dir> --variant flat|mapped [--light-intensity 45000]` |
| `uv_atlas.py` | (모듈) 재질 묶음마다 겹치지 않는 UV 아틀라스(Smart UV Project, 층 이름 지정)와 텍셀 중심 → F 위치·법선(numpy 래스터화), 빈 텍셀 채우기. 아래 둘이 씀 |
| `render_synthetic_video.py` | 영상 파이프라인 시험용 합성 폰 영상: 홀 v1에 절차적 참값 색(`scripts/video/synth_texture.py`)을 아틀라스로 칠하고(방출만, "Standard" 보기 변환) 참값 경로(`scripts/video/make_synthetic_paths.py`)를 따라 Cycles GPU로 렌더. 400장 약 43 s. `blender -b --factory-startup -P blender/render_synthetic_video.py -- <hall.blend> <gt_paths.json> <out_dir>` |
| `bake_from_photos.py` | B6: 사진·영상 프레임을 깨끗한 홀 메시에 굽기. `prepare`(UV 층 `bake` 아틀라스와 텍셀 위치, 광선용 삼각형) → `scripts/video/project_texels.py`(open3d, 최적 시점·노출 맞춤) → `apply`(구운 기본색 + hall v1 거칠기·법선 타일, B2 규칙으로 USD). 절차는 `docs/video_pipeline.md` |

B2 시작판의 한계(2026-11-23): 같은 벽의 고운 면과 거친 면(커튼)이 겹친 채로 둘 다 들어가고, 천장 우물 테두리가 큰 상자로 들어가며, 벽 사이 모서리를 잇지 않았고, pcd와의 Chamfer(B5)는 아직 재지 않았다.

v1(2026-11-23)에서 고친 것과 남은 것: 겹침, 떠 있는 천장 상자, 벽 모서리는 고침. 문은 닫힘. 볼록 껍질(convexHull) 충돌 바닥 판으로는 차가 바닥을 뚫고 떨어져서 충돌은 모두 삼각형 메시(정적)로 둠.

B2(홀 메시)는 `scene_spec.json`(`scripts/scene/pcd_to_scene_spec.py`의 결과)만 읽는다.
