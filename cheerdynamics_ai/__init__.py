"""CheerDynamics AI - 치어리딩 동작 데이터셋 구축 파이프라인

이 패키지의 공개 API. 외부 코드는 보통 아래 형태로 사용한다:

    from cheerdynamics_ai import (
        CheerDynamicsPipeline,
        PipelineConfig,
        CameraConfig,
    )

    pipeline = CheerDynamicsPipeline(PipelineConfig(...))
    pipeline.run(clip_id="clip_001", video_paths={...}, label="motions.high_v")
"""

__version__ = "0.1.0"
__author__ = "CheerDynamics AI Team"

# 설정 클래스 (사용자가 가장 먼저 만지는 것)
from .config import (
    CameraConfig,
    InterpolationConfig,
    PipelineConfig,
    PoseEstimationConfig,
    TriangulationConfig,
)

# 메인 오케스트레이터
from .pipeline import CheerDynamicsPipeline

__all__ = [
    # 메타정보
    "__version__",
    "__author__",
    # 핵심 클래스
    "CheerDynamicsPipeline",
    # 설정
    "PipelineConfig",
    "CameraConfig",
    "PoseEstimationConfig",
    "InterpolationConfig",
    "TriangulationConfig",
]