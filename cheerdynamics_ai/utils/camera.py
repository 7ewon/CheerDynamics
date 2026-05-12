"""다중 카메라 캘리브레이션 및 동기화 유틸리티"""
from __future__ import annotations

from typing import List

import numpy as np

from ..config import CameraConfig


class CameraCalibration:
    """단일 카메라의 내·외부 파라미터 캡슐화"""

    def __init__(self, config: CameraConfig):
        self.config = config
        self.K = (
            np.array(config.intrinsic_matrix, dtype=np.float64)
            if config.intrinsic_matrix
            else np.eye(3)
        )
        self.dist = (
            np.array(config.distortion_coeffs, dtype=np.float64)
            if config.distortion_coeffs
            else np.zeros(5)
        )
        self.RT = (
            np.array(config.extrinsic_matrix, dtype=np.float64)
            if config.extrinsic_matrix
            else np.eye(4)
        )

    @property
    def projection_matrix(self) -> np.ndarray:
        """투영 행렬 P = K [R|t] (3x4)"""
        return self.K @ self.RT[:3, :]

    @property
    def camera_id(self) -> int:
        return self.config.camera_id


class MultiCameraSynchronizer:
    """다중 카메라 영상 프레임 시각 동기화"""

    def __init__(self, cameras: List[CameraConfig]):
        self.cameras = cameras
        self.calibrations = [CameraCalibration(c) for c in cameras]

    def get_calibration(self, camera_id: int) -> CameraCalibration:
        for c in self.calibrations:
            if c.camera_id == camera_id:
                return c
        raise KeyError(f"카메라 ID {camera_id}의 캘리브레이션 없음")

    def align_by_length(self, frames_per_cam: List[np.ndarray]) -> List[np.ndarray]:
        """가장 짧은 시퀀스 길이에 맞춰 정렬 (간이 동기화)"""
        min_len = min(len(f) for f in frames_per_cam)
        return [f[:min_len] for f in frames_per_cam]

    def align_by_timestamp(
        self,
        frames_per_cam: List[np.ndarray],
        timestamps_per_cam: List[np.ndarray],
        tolerance: float = 1.0 / 60.0,
    ) -> tuple:
        """타임스탬프 기반 정밀 동기화. 가장 카메라 0의 타임스탬프를 기준으로 nearest 매칭."""
        ref_ts = timestamps_per_cam[0]
        aligned_frames = [frames_per_cam[0]]
        aligned_ts = [ref_ts]

        for cam_idx in range(1, len(frames_per_cam)):
            ts = timestamps_per_cam[cam_idx]
            indices = []
            for t_ref in ref_ts:
                diffs = np.abs(ts - t_ref)
                best = int(np.argmin(diffs))
                if diffs[best] <= tolerance:
                    indices.append(best)
                else:
                    indices.append(-1)
            valid = np.array(indices) >= 0
            sel = np.array(indices)[valid]
            aligned_frames.append(frames_per_cam[cam_idx][sel])
            aligned_ts.append(ts[sel])

        return aligned_frames, aligned_ts
