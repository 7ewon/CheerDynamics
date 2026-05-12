"""CheerDynamicsPipeline - End-to-End 오케스트레이터

각 파이프라인 단계 모듈을 import해 객체로 묶고 순차 호출하는 진입 클래스.
개별 단계만 따로 쓰고 싶을 때는 멤버 속성에 직접 접근하면 된다.
    pipeline.pose_estimator(video_frames)
    pipeline.triangulator(pose_sequences)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import PipelineConfig
from .pipelines import (
    CheerDataSample,
    DatasetValidator,
    FrameInterpolator,
    Labeler,
    MultiStagePoseEstimator,
    Pose3DSequence,
    PoseSequence,
    Triangulator,
    V2LConverter,
    VideoLoader,
)
from .utils import MultiCameraSynchronizer, get_logger


class CheerDynamicsPipeline:
    """전체 파이프라인을 하나의 객체로 묶은 오케스트레이터"""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = get_logger("CheerDynamicsPipeline", config.log_level)

        # 단계별 모듈 인스턴스화 (모두 __call__ 가능)
        self.synchronizer = MultiCameraSynchronizer(config.cameras)
        self.video_loader = VideoLoader(log_level=config.log_level)
        self.pose_estimator = MultiStagePoseEstimator(config.pose, log_level=config.log_level)
        self.interpolator = FrameInterpolator(config.interpolation, log_level=config.log_level)
        self.triangulator = Triangulator(
            config.triangulation,
            self.synchronizer.calibrations,
            log_level=config.log_level,
        )
        self.converter = V2LConverter(log_level=config.log_level)
        self.labeler = Labeler(log_level=config.log_level)
        self.validator = DatasetValidator(log_level=config.log_level)

    def run(
        self,
        clip_id: str,
        video_paths: Dict[int, Path],
        label: Optional[str] = None,
        metadata: Optional[dict] = None,
        save: bool = True,
    ) -> CheerDataSample:
        """단일 클립에 대한 전체 파이프라인 실행

        Args:
            clip_id: 클립의 고유 ID (출력 파일명에도 사용)
            video_paths: {camera_id: 영상 파일 Path}
            label: "category.action" 형식의 라벨 (예: "motions.high_v")
            metadata: 의상/소품 등 부가 정보
            save: True면 output_dir/{clip_id}.json 으로 저장

        Returns:
            라벨링·검증 완료된 CheerDataSample
        """
        self.logger.info(f"=== 파이프라인 시작: {clip_id} ===")

        # 1. 영상 로딩
        video_frames_list = self.video_loader(video_paths)

        # 2. 포즈 추정 (MediaPipe + OpenPose 멀티 스테이지)
        pose_sequences = self.pose_estimator(video_frames_list)

        # 3. 프레임 보간
        pose_sequences = self.interpolator(pose_sequences)

        # 4. 다각도 3D 삼각측량 (또는 스킵 후 2D만 사용)
        if self.config.enable_triangulation and len(pose_sequences) >= self.config.triangulation.min_cameras:
            pose_3d = self.triangulator(pose_sequences)
        else:
            self.logger.warning(
                f"삼각측량 스킵 (enable={self.config.enable_triangulation}, "
                f"카메라 {len(pose_sequences)}대 < 최소 {self.config.triangulation.min_cameras}대). "
                f"첫 번째 카메라의 2D 좌표를 z=0으로 채워서 진행합니다."
            )
            pose_3d = self._fake_3d_from_2d(pose_sequences[0])

        # 5. V2L 변환 (정규화 + 직렬화)
        sample = self.converter.process(
            pose_3d, clip_id=clip_id, metadata=metadata
        )

        # 6. 라벨링
        if label is not None:
            sample = self.labeler.process(sample, label=label)

        # 7. 검증
        reports = self.validator([sample])
        for r in reports:
            if not r.is_valid:
                self.logger.warning(f"[QC FAIL] {r.clip_id}: {r.issues}")

        # 8. 저장
        if save:
            self.converter.save(sample, self.config.output_dir)

        self.logger.info(f"=== 파이프라인 완료: {clip_id} ===\n")
        return sample

    @staticmethod
    def _fake_3d_from_2d(seq: PoseSequence) -> Pose3DSequence:
        """단일 카메라의 2D 좌표를 z=0으로 채워 Pose3DSequence 형태로 변환.

        실제 3D 데이터는 아니지만, 다운스트림(V2LConverter, Validator)이
        Pose3DSequence를 기대하므로 인터페이스 호환용으로 사용한다.
        """
        T, N, _ = seq.landmarks.shape
        landmarks_3d = np.zeros((T, N, 3), dtype=np.float64)
        landmarks_3d[..., :2] = seq.landmarks  # x, y만 채우고 z=0
        return Pose3DSequence(
            landmarks_3d=landmarks_3d,
            timestamps=seq.timestamps,
            reprojection_errors=np.zeros((T, N), dtype=np.float64),
        )

    def run_batch(self, batch: List[dict]) -> List[CheerDataSample]:
        """여러 클립을 일괄 처리

        batch 항목 형식: {
            "clip_id": str,
            "video_paths": {cam_id: Path},
            "label": Optional[str],
            "metadata": Optional[dict],
        }
        """
        results = []
        for item in batch:
            sample = self.run(
                clip_id=item["clip_id"],
                video_paths=item["video_paths"],
                label=item.get("label"),
                metadata=item.get("metadata"),
            )
            results.append(sample)

        # 전체 데이터셋 요약 통계
        reports = self.validator(results)
        summary = self.validator.summary(reports)
        self.logger.info(f"배치 검증 요약: {summary}")
        return results