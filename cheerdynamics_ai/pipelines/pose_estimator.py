"""포즈 추정 모듈 - MediaPipe + OpenPose 멀티 스테이지 추정기

기획서의 ①번 파이프라인:
"MediaPipe와 OpenPose를 결합한 멀티 스테이지 방식을 채택하여
 신체의 33개 주요 랜드마크를 정밀 추적한다."
"""
from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ..config import PoseEstimationConfig
from .base import PipelineModule
from .video_loader import VideoFrames


@dataclass
class PoseSequence:
    """단일 카메라 시점의 포즈 시퀀스

    Attributes:
        camera_id: 카메라 식별자
        landmarks: shape (T, N, 2) - 픽셀 좌표 (x, y)
        timestamps: shape (T,) 단위 초
        confidences: shape (T, N) - 0~1
    """

    camera_id: int
    landmarks: np.ndarray
    timestamps: np.ndarray
    confidences: np.ndarray


class BasePoseExtractor(PipelineModule):
    """단일 포즈 추정 엔진의 추상 클래스"""

    def __init__(self, config: PoseEstimationConfig, log_level: str = "INFO"):
        super().__init__(config, log_level)

    @abstractmethod
    def extract_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """단일 프레임에서 랜드마크 추출.

        Returns:
            shape (N, 3) array: 각 행은 (x, y, confidence). 검출 실패 시 None.
        """
        raise NotImplementedError

    def process(self, video_frames: VideoFrames) -> PoseSequence:
        N = self.config.num_landmarks
        T = len(video_frames.frames)
        landmarks = np.full((T, N, 2), np.nan, dtype=np.float64)
        confidences = np.zeros((T, N), dtype=np.float64)

        for i, frame in enumerate(video_frames.frames):
            result = self.extract_frame(frame)
            if result is not None:
                landmarks[i] = result[:, :2]
                confidences[i] = result[:, 2]

        detection_rate = (confidences > 0).any(axis=1).mean()
        self.logger.info(
            f"카메라 {video_frames.camera_id} | 검출 성공 프레임 비율: {detection_rate:.2%}"
        )

        return PoseSequence(
            camera_id=video_frames.camera_id,
            landmarks=landmarks,
            timestamps=video_frames.timestamps,
            confidences=confidences,
        )


class MediaPipePoseExtractor(BasePoseExtractor):
    """MediaPipe Pose 기반 33-랜드마크 추출기"""

    def __init__(self, config: PoseEstimationConfig, log_level: str = "INFO"):
        super().__init__(config, log_level)
        try:
            import mediapipe as mp
        except ImportError as e:
            raise ImportError("mediapipe 패키지가 필요합니다: pip install mediapipe") from e
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            model_complexity=config.model_complexity,
            static_image_mode=False,
        )

    def extract_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        import cv2

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb)
        if not results.pose_landmarks:
            return None

        h, w = frame.shape[:2]
        lm = results.pose_landmarks.landmark
        return np.array(
            [[p.x * w, p.y * h, p.visibility] for p in lm], dtype=np.float64
        )


class OpenPosePoseExtractor(BasePoseExtractor):
    """OpenPose 기반 추출기 (외부 OpenPose 바이너리 또는 pytorch-openpose 래퍼)

    실제 사용 시에는 OpenPose 설치 후 self._model 부분을 자신의 환경에 맞게 구현.
    """

    def __init__(self, config: PoseEstimationConfig, log_level: str = "INFO"):
        super().__init__(config, log_level)
        self._model = None
        self.logger.warning("OpenPose는 환경별 설치가 필요합니다. extract_frame 구현 필요.")

    def extract_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        # TODO: OpenPose 설치 후 실제 추론 코드로 교체
        # OpenPose는 보통 25 BODY_25 또는 18 COCO 키포인트를 반환하므로
        # MediaPipe 33-landmark 포맷에 매핑하는 로직 필요.
        raise NotImplementedError("OpenPose 환경 설정 후 구현하세요.")


class MultiStagePoseEstimator(PipelineModule):
    """여러 추출기 결과를 confidence 가중 평균으로 융합하는 멀티 스테이지 추정기

    카메라별 영상마다 등록된 모든 BasePoseExtractor를 실행 후 결과를 융합한다.
    한 추출기가 놓친 프레임을 다른 추출기가 메우는 효과를 노린다.
    """

    def __init__(self, config: PoseEstimationConfig, log_level: str = "INFO"):
        super().__init__(config, log_level)
        self.extractors: List[BasePoseExtractor] = []

        if config.use_mediapipe:
            self.extractors.append(MediaPipePoseExtractor(config, log_level))
        if config.use_openpose:
            try:
                self.extractors.append(OpenPosePoseExtractor(config, log_level))
            except (ImportError, NotImplementedError) as e:
                self.logger.warning(f"OpenPose 비활성화: {e}")

        if not self.extractors:
            raise RuntimeError("사용 가능한 포즈 추출기가 없습니다.")

    def process(self, video_frames_list: List[VideoFrames]) -> List[PoseSequence]:
        results: List[PoseSequence] = []
        for vf in video_frames_list:
            sequences = [extractor(vf) for extractor in self.extractors]
            merged = self._merge_sequences(sequences)
            results.append(merged)
        return results

    def _merge_sequences(self, sequences: List[PoseSequence]) -> PoseSequence:
        """confidence 가중 평균으로 여러 시퀀스 융합"""
        if len(sequences) == 1:
            return sequences[0]

        stacked_lm = np.stack([s.landmarks for s in sequences])          # (E, T, N, 2)
        stacked_conf = np.stack([s.confidences for s in sequences])     # (E, T, N)

        weights = stacked_conf[..., None]                                # (E, T, N, 1)
        weighted_sum = np.nansum(stacked_lm * weights, axis=0)           # (T, N, 2)
        weight_sum = np.nansum(weights, axis=0)                          # (T, N, 1)

        merged_lm = np.where(
            weight_sum > 1e-6,
            weighted_sum / np.maximum(weight_sum, 1e-6),
            np.nan,
        )
        merged_conf = stacked_conf.max(axis=0)  # 최대 confidence 채택

        return PoseSequence(
            camera_id=sequences[0].camera_id,
            landmarks=merged_lm,
            timestamps=sequences[0].timestamps,
            confidences=merged_conf,
        )
