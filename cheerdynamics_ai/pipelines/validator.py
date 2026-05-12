"""데이터셋 품질 검증 모듈

기획서의 8월 일정 "Human-in-the-loop: 추출 데이터 전수 조사 및 수동 보정"
및 9월 "인식 오차 분석" 단계를 자동화한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .base import PipelineModule
from .data_converter import CheerDataSample


@dataclass
class QualityReport:
    """단일 샘플에 대한 품질 평가 결과"""

    clip_id: str
    is_valid: bool
    num_frames: int
    nan_ratio: float
    mean_reprojection_error: float
    max_reprojection_error: float
    issues: List[str] = field(default_factory=list)


class DatasetValidator(PipelineModule):
    """데이터셋 전체의 품질을 검증하고 리포트 생성"""

    def __init__(
        self,
        max_nan_ratio: float = 0.10,
        max_mean_reproj_error: float = 5.0,
        min_frames: int = 30,
        coord_abs_limit: float = 100.0,
        log_level: str = "INFO",
    ):
        super().__init__(config=None, log_level=log_level)
        self.max_nan_ratio = max_nan_ratio
        self.max_mean_reproj_error = max_mean_reproj_error
        self.min_frames = min_frames
        self.coord_abs_limit = coord_abs_limit

    def process(self, samples: List[CheerDataSample]) -> List[QualityReport]:
        return [self._validate(s) for s in samples]

    def _validate(self, sample: CheerDataSample) -> QualityReport:
        issues: List[str] = []
        landmarks = np.array(sample.landmarks_3d, dtype=np.float64)
        reproj = np.array(sample.reprojection_errors, dtype=np.float64) if sample.reprojection_errors else np.array([])

        # 1) NaN 비율
        nan_ratio = float(np.isnan(landmarks).mean()) if landmarks.size else 1.0
        if nan_ratio > self.max_nan_ratio:
            issues.append(f"NaN 비율 초과: {nan_ratio:.3f} > {self.max_nan_ratio}")

        # 2) 라벨 존재
        if not sample.label:
            issues.append("라벨 누락")

        # 3) 최소 프레임 수
        if sample.num_frames < self.min_frames:
            issues.append(f"프레임 부족: {sample.num_frames} < {self.min_frames}")

        # 4) 좌표 이상치 (정규화 후 절대값 한계)
        valid_pts = landmarks[~np.isnan(landmarks)]
        if valid_pts.size and np.max(np.abs(valid_pts)) > self.coord_abs_limit:
            issues.append(
                f"좌표 이상치: max(|x|)={np.max(np.abs(valid_pts)):.2f} > {self.coord_abs_limit}"
            )

        # 5) 재투영 오차
        mean_err = float(np.nanmean(reproj)) if reproj.size else float("nan")
        max_err = float(np.nanmax(reproj)) if reproj.size else float("nan")
        if not np.isnan(mean_err) and mean_err > self.max_mean_reproj_error:
            issues.append(
                f"재투영 오차 평균 초과: {mean_err:.2f} > {self.max_mean_reproj_error}"
            )

        return QualityReport(
            clip_id=sample.clip_id,
            is_valid=len(issues) == 0,
            num_frames=sample.num_frames,
            nan_ratio=nan_ratio,
            mean_reprojection_error=mean_err,
            max_reprojection_error=max_err,
            issues=issues,
        )

    def summary(self, reports: List[QualityReport]) -> Dict:
        if not reports:
            return {"total_samples": 0}
        total = len(reports)
        valid = sum(1 for r in reports if r.is_valid)
        nan_ratios = [r.nan_ratio for r in reports]
        mean_errs = [r.mean_reprojection_error for r in reports if not np.isnan(r.mean_reprojection_error)]

        summary = {
            "total_samples": total,
            "valid_samples": valid,
            "invalid_samples": total - valid,
            "validity_ratio": valid / total,
            "mean_nan_ratio": float(np.mean(nan_ratios)),
            "mean_reprojection_error": float(np.mean(mean_errs)) if mean_errs else None,
            "invalid_clip_ids": [r.clip_id for r in reports if not r.is_valid],
        }
        self.logger.info(
            f"검증 완료: {valid}/{total} 통과 ({summary['validity_ratio']:.2%})"
        )
        return summary
