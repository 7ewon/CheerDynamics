"""CheerDynamics AI - 실행 예시 (단일 카메라 디버깅 모드)

촬영 전 단계라 삼각측량 없이 2D 좌표만 추출해 파이프라인 전체가 동작하는지
확인하는 용도. 7월 다각도 촬영 이후에는 enable_triangulation=True + 카메라 3대로
바꿔서 실제 3D 데이터셋을 구축하면 된다.
"""
from pathlib import Path

from cheerdynamics_ai import (
    CameraConfig,
    CheerDynamicsPipeline,
    InterpolationConfig,
    PipelineConfig,
    PoseEstimationConfig,
    TriangulationConfig,
)


def main() -> None:
    config = PipelineConfig(
        input_dir=Path("./data/raw"),
        output_dir=Path("./data/processed"),
        cameras=[
            CameraConfig(camera_id=0),  # 디버깅용: 1대만
        ],
        pose=PoseEstimationConfig(
            use_mediapipe=True,
            use_openpose=False,
            model_complexity=0,         # 0=lite, 1=full, 2=heavy. M1 Air면 0 권장
        ),
        interpolation=InterpolationConfig(max_gap_frames=10),
        triangulation=TriangulationConfig(min_cameras=3),
        enable_triangulation=False,     # ← 단일 카메라 모드. 2D 좌표 + z=0으로 진행
        log_level="INFO",
    )

    pipeline = CheerDynamicsPipeline(config)

    pipeline.run(
        clip_id="clip_001_high_v",
        video_paths={
            0: Path("./data/raw/v1.mp4"),
        },
        label="motions.high_v",
        metadata={
            "outfit": "tight_sportswear",
            "prop": None,
            "performer_id": "P01",
            "mode": "single_camera_2d_only",
        },
    )


if __name__ == "__main__":
    main()