"""3D 삼각측량 모듈 - 다각도 영상의 2D 키포인트를 3D 좌표로 복원

기획서의 ①번 파이프라인:
"최소 3대 이상의 카메라를 동기화한 다각도 기하학적 삼각측량 기법을 도입한다.
 이를 통해 신체 일부가 소품이나 팔다리에 가려지는 자기 가림(Self-occlusion) 현상을
 다른 각도의 영상으로 상호 보정하여 좌표 정밀도를 극대화할 계획이다."
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ..config import TriangulationConfig
from ..utils.camera import CameraCalibration
from .base import PipelineModule
from .pose_estimator import PoseSequence


@dataclass
class Pose3DSequence:
    """3D 좌표로 복원된 포즈 시퀀스

    Attributes:
        landmarks_3d: shape (T, N, 3) - (X, Y, Z) in world coordinates
        timestamps: shape (T,)
        reprojection_errors: shape (T, N) - 평균 재투영 오차 (픽셀)
    """

    landmarks_3d: np.ndarray
    timestamps: np.ndarray
    reprojection_errors: np.ndarray


class Triangulator(PipelineModule):
    """다중 카메라 PoseSequence들로부터 3D 좌표 복원"""

    def __init__(
        self,
        config: TriangulationConfig,
        calibrations: List[CameraCalibration],
        log_level: str = "INFO",
    ):
        super().__init__(config, log_level)
        self._calib_by_id = {c.camera_id: c for c in calibrations}

    def process(self, sequences: List[PoseSequence]) -> Pose3DSequence:
        if len(sequences) < self.config.min_cameras:
            raise ValueError(
                f"삼각측량을 위해 최소 {self.config.min_cameras}대 카메라가 필요합니다. "
                f"현재 {len(sequences)}대"
            )

        # 카메라별 투영 행렬 미리 캐싱
        proj_matrices = []
        for s in sequences:
            calib = self._calib_by_id.get(s.camera_id)
            if calib is None:
                raise KeyError(f"카메라 ID {s.camera_id}의 캘리브레이션을 찾을 수 없습니다.")
            proj_matrices.append(calib.projection_matrix)

        # 모든 카메라가 동일한 타임라인을 갖는다고 가정 (선행 단계에서 동기화 완료)
        T_min = min(s.landmarks.shape[0] for s in sequences)
        N = sequences[0].landmarks.shape[1]

        landmarks_3d = np.full((T_min, N, 3), np.nan, dtype=np.float64)
        reproj_errors = np.full((T_min, N), np.nan, dtype=np.float64)

        for t in range(T_min):
            for n in range(N):
                points_2d, P_list, conf_list = self._collect_views(sequences, proj_matrices, t, n)
                if len(points_2d) < self.config.min_views_per_point:
                    continue

                pt_3d, err = self._triangulate_point(points_2d, P_list, conf_list)
                if err > self.config.reprojection_threshold:
                    self.logger.debug(
                        f"t={t}, lm={n}: 재투영 오차 {err:.2f} > "
                        f"임계값 {self.config.reprojection_threshold} - 마킹"
                    )
                landmarks_3d[t, n] = pt_3d
                reproj_errors[t, n] = err

        valid_ratio = (~np.isnan(landmarks_3d[..., 0])).mean()
        self.logger.info(f"3D 복원 성공 비율: {valid_ratio:.2%}")
        self.logger.info(
            f"평균 재투영 오차: {np.nanmean(reproj_errors):.3f} px"
        )

        return Pose3DSequence(
            landmarks_3d=landmarks_3d,
            timestamps=sequences[0].timestamps[:T_min],
            reprojection_errors=reproj_errors,
        )

    def _collect_views(
        self,
        sequences: List[PoseSequence],
        proj_matrices: List[np.ndarray],
        t: int,
        n: int,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
        """유효한(NaN 아님 & 충분한 confidence) 시점들의 (점, P, conf) 수집"""
        points_2d: List[np.ndarray] = []
        P_list: List[np.ndarray] = []
        conf_list: List[float] = []
        for s, P in zip(sequences, proj_matrices):
            pt = s.landmarks[t, n]
            if np.any(np.isnan(pt)):
                continue
            if s.confidences[t, n] <= 0:
                continue
            points_2d.append(pt)
            P_list.append(P)
            conf_list.append(float(s.confidences[t, n]))
        return points_2d, P_list, conf_list

    def _triangulate_point(
        self,
        points_2d: List[np.ndarray],
        proj_matrices: List[np.ndarray],
        confidences: List[float],
    ) -> Tuple[np.ndarray, float]:
        """선형 SVD 삼각측량 (DLT, Direct Linear Transform)

        confidence 가중을 적용해 신뢰도 낮은 시점의 영향을 줄인다.
        """
        A = []
        for (x, y), P, w in zip(points_2d, proj_matrices, confidences):
            weight = w if self.config.use_weighted else 1.0
            A.append(weight * (x * P[2] - P[0]))
            A.append(weight * (y * P[2] - P[1]))
        A = np.array(A, dtype=np.float64)

        # SVD의 마지막 우특이벡터가 동차좌표 해
        _, _, Vt = np.linalg.svd(A)
        X_h = Vt[-1]
        if abs(X_h[3]) < 1e-9:
            return np.full(3, np.nan), np.inf
        X = X_h[:3] / X_h[3]

        # 재투영 오차 계산
        errors = []
        for (x, y), P in zip(points_2d, proj_matrices):
            proj = P @ np.append(X, 1.0)
            if abs(proj[2]) < 1e-9:
                continue
            proj_xy = proj[:2] / proj[2]
            errors.append(np.linalg.norm(proj_xy - np.array([x, y])))

        return X, float(np.mean(errors)) if errors else float("inf")
