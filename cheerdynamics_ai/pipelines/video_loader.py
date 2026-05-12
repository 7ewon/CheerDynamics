"""영상 로딩 모듈 - 다중 카메라 .mp4 입력을 프레임 배열로 변환"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .base import PipelineModule


@dataclass
class VideoFrames:
    """단일 카메라 영상의 프레임 컨테이너

    Attributes:
        camera_id: 카메라 식별자
        frames: shape (T, H, W, 3), dtype uint8, BGR (OpenCV 기본)
        fps: 초당 프레임 수
        timestamps: shape (T,), 단위 초
    """

    camera_id: int
    frames: np.ndarray
    fps: float
    timestamps: np.ndarray


class VideoLoader(PipelineModule):
    """카메라 ID → 영상 경로 매핑을 받아 VideoFrames 리스트로 변환"""

    def __init__(self, config=None, log_level: str = "INFO"):
        super().__init__(config, log_level)

    def process(self, video_paths: Dict[int, Path]) -> List[VideoFrames]:
        """
        Args:
            video_paths: {camera_id: Path(영상 파일)} 매핑

        Returns:
            카메라 ID 오름차순으로 정렬된 VideoFrames 리스트
        """
        results: List[VideoFrames] = []
        for cam_id in sorted(video_paths.keys()):
            path = Path(video_paths[cam_id])
            self.logger.info(f"카메라 {cam_id} 영상 로드: {path}")
            results.append(self._load_video(cam_id, path))
        return results

    def _load_video(self, camera_id: int, path: Path) -> VideoFrames:
        try:
            import cv2
        except ImportError as e:
            raise ImportError("opencv-python 패키지가 필요합니다: pip install opencv-python") from e

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise IOError(f"영상 파일을 열 수 없습니다: {path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frames: List[np.ndarray] = []
        timestamps: List[float] = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            timestamps.append(idx / fps)
            idx += 1
        cap.release()

        if not frames:
            raise ValueError(f"영상에서 프레임을 읽지 못했습니다: {path}")

        self.logger.info(f"  → {len(frames)} 프레임, {fps:.2f} FPS")
        return VideoFrames(
            camera_id=camera_id,
            frames=np.stack(frames, axis=0),
            fps=fps,
            timestamps=np.array(timestamps, dtype=np.float64),
        )
