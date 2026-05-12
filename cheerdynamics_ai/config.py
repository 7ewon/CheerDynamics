"""
CheerDynamics AI - 파이프라인 설정 모듈
모든 단계의 하이퍼파라미터를 dataclass로 관리한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class CameraConfig:
    """단일 카메라 캘리브레이션 및 사양 정보"""
    camera_id: int
    intrinsic_matrix: List[List[float]] = field(default_factory=list)  # 3x3 K matrix
    distortion_coeffs: List[float] = field(default_factory=list)        # k1, k2, p1, p2, k3
    extrinsic_matrix: List[List[float]] = field(default_factory=list)   # 4x4 [R|t]
    fps: int = 60
    resolution: Tuple[int, int] = (1920, 1080)


@dataclass
class PoseEstimationConfig:
    """포즈 추정 (MediaPipe + OpenPose) 설정"""
    use_mediapipe: bool = True
    use_openpose: bool = False  # OpenPose는 별도 설치 필요
    num_landmarks: int = 33     # MediaPipe Pose 표준 33개
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_complexity: int = 2   # MediaPipe: 0(lite), 1(full), 2(heavy)


@dataclass
class InterpolationConfig:
    """프레임 보간 설정 - 모션 블러 및 누락 프레임 처리"""
    blur_threshold: float = 100.0        # Laplacian variance threshold
    interpolation_method: str = "cubic"  # linear, cubic, quadratic
    max_gap_frames: int = 10             # 보간 허용 최대 연속 누락 프레임
    confidence_threshold: float = 0.3    # 이 값 미만은 NaN 처리 후 재보간


@dataclass
class TriangulationConfig:
    """다중 시점 3D 삼각측량 설정"""
    min_cameras: int = 3                  # 최소 카메라 대수
    min_views_per_point: int = 2          # 삼각측량 시 점 당 최소 시점
    reprojection_threshold: float = 5.0   # 픽셀 단위 outlier 기준
    use_weighted: bool = True             # confidence 가중 삼각측량 여부


@dataclass
class PipelineConfig:
    """전체 파이프라인 통합 설정"""
    input_dir: Path = Path("./data/raw")
    output_dir: Path = Path("./data/processed")
    cameras: List[CameraConfig] = field(default_factory=list)
    pose: PoseEstimationConfig = field(default_factory=PoseEstimationConfig)
    interpolation: InterpolationConfig = field(default_factory=InterpolationConfig)
    triangulation: TriangulationConfig = field(default_factory=TriangulationConfig)
    enable_triangulation: bool = True   # False면 2D만 추출 (단일 카메라 디버깅용)
    log_level: str = "INFO"