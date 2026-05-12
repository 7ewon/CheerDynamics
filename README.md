# CheerDynamics AI

치어리딩 동작 데이터셋 구축을 위한 모듈형 파이프라인. 다중 카메라 영상에서 33개 신체 랜드마크를 추출 → 보간 → 3D 복원 → 라벨링 → 검증까지 한 줄로 실행.

## 구조

```
cheerdynamics_ai/
├── main.py                            # End-to-End 오케스트레이터 (실행 진입점)
└── cheerdynamics_ai/
    ├── __init__.py
    ├── config.py                      # 모든 단계의 설정 dataclass
    ├── pipelines/
    │   ├── __init__.py
    │   ├── base.py                    # PipelineModule 추상 베이스
    │   ├── video_loader.py            # ① 영상 로딩
    │   ├── pose_estimator.py          # ② MediaPipe + OpenPose 멀티 스테이지
    │   ├── frame_interpolator.py      # ③ 모션 블러/누락 프레임 보간
    │   ├── triangulator.py            # ④ 다각도 3D 삼각측량
    │   ├── data_converter.py          # ⑤ V2L (Video-to-Label) 변환
    │   ├── labeler.py                 # ⑥ 라벨링 체계 & 라벨 부착
    │   └── validator.py               # ⑦ 데이터 품질 검증
    └── utils/
        ├── __init__.py
        ├── logger.py                  # 공용 로거
        └── camera.py                  # 카메라 캘리브레이션 & 동기화
```

각 단계는 `PipelineModule`을 상속한 **객체**이며, 인스턴스를 `module(data)` 처럼 호출하면 자동으로 로깅과 함께 `process()`가 실행된다.

## 데이터 흐름

```
Dict[cam_id, Path]
        │
        ▼  VideoLoader.process()
List[VideoFrames]                       # (T, H, W, 3) per camera
        │
        ▼  MultiStagePoseEstimator.process()
List[PoseSequence]                      # (T, 33, 2) + confidence per camera
        │
        ▼  FrameInterpolator.process()
List[PoseSequence]                      # NaN/저신뢰 셀 보간 완료
        │
        ▼  Triangulator.process()
Pose3DSequence                          # (T, 33, 3) + reprojection_errors
        │
        ▼  V2LConverter.process()
CheerDataSample                         # 골반 중심, 어깨 너비 정규화된 JSON-ready
        │
        ▼  Labeler.process()
CheerDataSample (with label)
        │
        ▼  DatasetValidator.process()
QualityReport
```

## 의존성

```bash
pip install opencv-python mediapipe numpy scipy
# OpenPose는 별도 설치 (BODY_25 → 33 매핑 코드는 OpenPosePoseExtractor.extract_frame에 구현)
```

## 사용 예시

```python
from pathlib import Path
from cheerdynamics_ai.config import PipelineConfig, CameraConfig
from main import CheerDynamicsPipeline

config = PipelineConfig(
    cameras=[CameraConfig(camera_id=i) for i in range(3)],
    output_dir=Path("./data/processed"),
)
pipeline = CheerDynamicsPipeline(config)

sample = pipeline.run(
    clip_id="clip_001_high_v",
    video_paths={
        0: Path("./cam0.mp4"),
        1: Path("./cam1.mp4"),
        2: Path("./cam2.mp4"),
    },
    label="motions.high_v",
    metadata={"outfit": "tight_sportswear", "prop": None},
)
```

개별 단계만 쓰고 싶다면 `pipeline.pose_estimator(video_frames)` 처럼 멤버에 직접 접근하면 된다.

## 라벨 스키마

`Labeler`는 `"category.action"` 형식만 허용한다. 기본 카테고리:

- `motions`: high_v, low_v, t_motion, broken_t, punch, clasp ...
- `jumps`: herkie, toe_touch, pike, tuck ...
- `stunts`: liberty, extension, cradle, basket_toss ...
- `tumbling`: cartwheel, round_off, back_handspring ...
- `props`: pom_routine, flag_routine, megaphone ...
- `transitions`: step_kick, spin, ripple, level_change ...

확장하려면 `LabelSchema.add_action("motions", "new_move")` 또는 JSON으로 저장/로드.

## 캘리브레이션 주의사항

`Triangulator`는 각 카메라의 **내·외부 파라미터**가 채워져 있어야 동작한다. 촬영 전 OpenCV의 `cv2.calibrateCamera()` (체커보드)로 내부행렬·왜곡계수를, `cv2.stereoCalibrate()` 또는 ArUco 보드로 외부행렬을 추정해 `CameraConfig`에 넣어야 한다. 캘리브레이션이 비어 있으면 `np.eye()`로 동작하지만, 3D 좌표는 의미가 없어진다.
