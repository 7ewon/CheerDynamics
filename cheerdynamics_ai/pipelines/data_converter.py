"""V2L (Video-to-Label) 변환 모듈 - 3D 좌표를 표준 데이터셋 포맷으로 직렬화

기획서의 V2L 엔진 역할. 정규화 + JSON 직렬화 + 메타데이터 부착.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from .base import PipelineModule
from .triangulator import Pose3DSequence


# MediaPipe Pose 33 표준 랜드마크 이름
LANDMARK_NAMES: List[str] = [
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

# 정규화에 사용할 인덱스
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12


@dataclass
class CheerDataSample:
    """데이터셋의 단일 샘플(클립)"""

    clip_id: str
    fps: float
    duration: float
    num_frames: int
    landmarks_3d: list                # 직렬화 가능 형태 (list of list)
    landmark_names: List[str]
    reprojection_errors: list = field(default_factory=list)
    label: Optional[str] = None
    sub_labels: Optional[List[str]] = None
    metadata: dict = field(default_factory=dict)


class V2LConverter(PipelineModule):
    """3D 시퀀스 → 표준화된 CheerDataSample 변환기"""

    def __init__(self, config=None, log_level: str = "INFO", normalize: bool = True):
        super().__init__(config, log_level)
        self.normalize = normalize

    def process(
        self,
        pose_3d: Pose3DSequence,
        clip_id: str,
        label: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> CheerDataSample:
        landmarks = pose_3d.landmarks_3d
        if self.normalize:
            landmarks = self._normalize(landmarks)

        if len(pose_3d.timestamps) > 1:
            fps = 1.0 / float(np.mean(np.diff(pose_3d.timestamps)))
        else:
            fps = 0.0

        duration = (
            float(pose_3d.timestamps[-1] - pose_3d.timestamps[0])
            if len(pose_3d.timestamps) > 1
            else 0.0
        )

        sample = CheerDataSample(
            clip_id=clip_id,
            fps=fps,
            duration=duration,
            num_frames=int(landmarks.shape[0]),
            landmarks_3d=landmarks.tolist(),
            landmark_names=LANDMARK_NAMES,
            reprojection_errors=pose_3d.reprojection_errors.tolist(),
            label=label,
            sub_labels=None,
            metadata=metadata or {},
        )
        self.logger.info(
            f"clip_id={clip_id} | frames={sample.num_frames} | fps={fps:.2f}"
        )
        return sample

    def _normalize(self, landmarks: np.ndarray) -> np.ndarray:
        """골반 중심을 원점으로 두고 어깨 너비로 스케일 정규화.

        이렇게 하면 키나 카메라 위치에 무관하게 동작 패턴만 비교/학습할 수 있다.
        """
        center = (landmarks[:, LEFT_HIP] + landmarks[:, RIGHT_HIP]) / 2.0  # (T, 3)
        shoulder_vec = landmarks[:, LEFT_SHOULDER] - landmarks[:, RIGHT_SHOULDER]
        shoulder_width = np.linalg.norm(shoulder_vec, axis=-1)            # (T,)

        # 어깨 너비가 0이거나 NaN이면 1로 (스케일 보정 스킵)
        shoulder_width = np.where(
            (shoulder_width > 1e-6) & ~np.isnan(shoulder_width),
            shoulder_width,
            1.0,
        )

        normalized = (landmarks - center[:, None, :]) / shoulder_width[:, None, None]
        return normalized

    def save(self, sample: CheerDataSample, output_dir: Path) -> Path:
        """단일 샘플을 JSON으로 저장"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{sample.clip_id}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(asdict(sample), f, ensure_ascii=False, indent=2)
        self.logger.info(f"저장: {out_path}")
        return out_path

    def save_batch(self, samples: List[CheerDataSample], output_dir: Path) -> List[Path]:
        return [self.save(s, output_dir) for s in samples]
