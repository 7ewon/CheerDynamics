"""프레임 보간 모듈 - 빠른 회전/도약 시 발생하는 모션 블러 및 누락 프레임 보정

기획서의 ①번 파이프라인:
"치어리딩의 빠른 회전 및 도약 시 발생하는 모션 블러(Motion Blur) 문제를 해결하기 위해
 프레임 보간(Interpolation) 알고리즘을 적용함으로써, 끊김 없이 라벨링된
 고품질 데이터를 생성한다."
"""
from __future__ import annotations

from typing import List

import numpy as np

from ..config import InterpolationConfig
from .base import PipelineModule
from .pose_estimator import PoseSequence


class FrameInterpolator(PipelineModule):
    """누락/저신뢰 프레임의 랜드마크 좌표를 시간 축으로 보간"""

    def __init__(self, config: InterpolationConfig, log_level: str = "INFO"):
        super().__init__(config, log_level)

    def process(self, sequences: List[PoseSequence]) -> List[PoseSequence]:
        return [self._interpolate(seq) for seq in sequences]

    def _interpolate(self, seq: PoseSequence) -> PoseSequence:
        try:
            from scipy.interpolate import interp1d
        except ImportError as e:
            raise ImportError("scipy 패키지가 필요합니다: pip install scipy") from e

        T, N, D = seq.landmarks.shape
        out_lm = seq.landmarks.copy()

        # 신뢰도가 낮은 프레임은 NaN으로 마스킹 (이후 보간 대상)
        low_conf_mask = seq.confidences < self.config.confidence_threshold
        for d in range(D):
            out_lm[..., d][low_conf_mask] = np.nan

        n_interpolated = 0
        for n in range(N):
            for d in range(D):
                values = out_lm[:, n, d]
                valid = ~np.isnan(values)

                if valid.sum() < 2:
                    self.logger.debug(f"랜드마크 {n}, 차원 {d}: 유효 점 부족, 스킵")
                    continue

                gap_ok = self._check_max_gap(valid, self.config.max_gap_frames)
                if not gap_ok:
                    self.logger.warning(
                        f"카메라 {seq.camera_id} | 랜드마크 {n}: "
                        f"보간 한계({self.config.max_gap_frames} frames)를 초과한 gap 존재"
                    )

                interp_fn = interp1d(
                    seq.timestamps[valid],
                    values[valid],
                    kind=self.config.interpolation_method,
                    fill_value="extrapolate",
                    bounds_error=False,
                    assume_sorted=True,
                )
                n_filled = (~valid).sum()
                out_lm[:, n, d] = interp_fn(seq.timestamps)
                n_interpolated += int(n_filled)

        self.logger.info(
            f"카메라 {seq.camera_id} | 보간된 좌표 셀: {n_interpolated} "
            f"(전체 {T*N*D} 중 {n_interpolated/(T*N*D):.2%})"
        )

        return PoseSequence(
            camera_id=seq.camera_id,
            landmarks=out_lm,
            timestamps=seq.timestamps,
            confidences=seq.confidences,
        )

    @staticmethod
    def _check_max_gap(valid_mask: np.ndarray, max_gap: int) -> bool:
        """연속 NaN 길이가 임계값 이하인지 확인"""
        max_run = current = 0
        for v in valid_mask:
            if not v:
                current += 1
                if current > max_run:
                    max_run = current
            else:
                current = 0
        return max_run <= max_gap
