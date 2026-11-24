# 라이선스와 제3자 고지

이 저장소의 코드와 문서는 MIT 라이선스다(`LICENSE`, Copyright (c) 2026 UNICORN Racing (HMCLab, UNIST)).
데이터와 에셋은 들어 있지 않다(실차 기록, 홀 영상, 지도는 연구실 서버에만 있다).

| 무엇 | 어디에 | 출처 | 라이선스·주의 |
|---|---|---|---|
| `sim`(`unicorn_sim`)과 그 에셋 묶음 | 설치해서 씀 (이 저장소에 없음) | `sim`, `sim-assets` | `sim`은 MIT. 에셋 묶음의 제3자 메시(카메라, Mid-360, NUC)와 Livox 스캔 패턴은 `sim-assets/NOTICE.md` |
| Isaac Sim 6.2.0 / Isaac Lab 3.0.0 | 설치해서 씀 | NVIDIA | Isaac Sim EULA / Isaac Lab BSD-3-Clause. Isaac Lab 코드를 옮긴 곳은 없다(줄 단위 비교, 2026-11-24) |
| `blender/*.py` | Blender 5.2.4의 Python API(`bpy`)를 쓰는 스크립트 | 연구실이 씀 | 우리 코드는 MIT로 둔다. Blender 자체는 GPL이고, Blender는 `bpy`를 쓰는 애드온을 배포하면 GPL로 본다(Blender FAQ). 이 스크립트는 애드온이 아니라 `blender -b -P`로 돌리는 독립 스크립트이고 출력물(USD, 텍스처)은 영향을 받지 않는다. 밖으로 낼 때 연구실이 한 번 더 확인할 것 |
| COLMAP, open3d, PyTorch, numpy 등 | 각자의 conda 환경에 설치 | 각 프로젝트 | 각자의 라이선스(BSD, MIT, Apache-2.0 등). 이 저장소에 코드를 옮기지 않았다 |
| 실차 데이터 형식(ROS 1 bag 토픽), Livox·Hokuyo·VESC 메시지 | 읽기만 | 각 드라이버 | 이 저장소에 드라이버 코드는 없다 |
