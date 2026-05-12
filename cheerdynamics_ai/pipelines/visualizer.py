"""포즈 시각화 모듈 - 원본 영상에 33-keypoint 스켈레톤을 오버레이

새 mp4 파일을 생성한다. 추출 품질을 눈으로 검증하는 가장 직관적인 방법.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from ..config import PoseEstimationConfig
from .base import PipelineModule


# 33-랜드마크 MediaPipe Pose 연결 (뼈대 pair)
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    # 얼굴
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # 어깨 + 팔
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # 몸통
    (11, 23), (12, 24), (23, 24),
    # 다리
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

# 부위별 색 (BGR)
COLOR_BONE = (0, 255, 0)        # 초록 - 뼈대 라인
COLOR_JOINT = (0, 0, 255)       # 빨강 - 관절 점
COLOR_LEFT = (255, 128, 0)      # 파랑 계열 - 왼쪽 신체
COLOR_RIGHT = (0, 128, 255)     # 주황 계열 - 오른쪽 신체

LEFT_INDICES = {11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}
RIGHT_INDICES = {12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32}


class PoseVisualizer(PipelineModule):
    """영상에 포즈 랜드마크를 그려 새 영상으로 저장"""

    def __init__(
        self,
        config: PoseEstimationConfig = None,
        log_level: str = "INFO",
        visibility_threshold: float = 0.3,
        line_thickness: int = 2,
        point_radius: int = 4,
    ):
        super().__init__(config or PoseEstimationConfig(model_complexity=0), log_level)
        self.visibility_threshold = visibility_threshold
        self.line_thickness = line_thickness
        self.point_radius = point_radius

        try:
            import mediapipe as mp
        except ImportError as e:
            raise ImportError("mediapipe 패키지 필요: pip install mediapipe") from e

        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            model_complexity=self.config.model_complexity,
            static_image_mode=False,
        )

    def process(self, args: tuple) -> Path:
        """튜플 (input_path, output_path)를 받아 처리"""
        video_path, output_path = args
        return self.overlay(video_path, output_path)

    def overlay(self, video_path: Path, output_path: Path) -> Path:
        """영상 한 개에 스켈레톤을 그려 새 파일로 저장"""
        try:
            import cv2
        except ImportError as e:
            raise ImportError("opencv-python 필요: pip install opencv-python") from e

        video_path = Path(video_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"영상을 열 수 없습니다: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # mp4v로 저장 (대부분 macOS QuickTime에서 재생됨)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

        self.logger.info(
            f"오버레이 시작: {video_path.name} → {output_path.name} "
            f"({n_frames} frames, {w}x{h}, {fps:.1f}fps)"
        )

        processed = 0
        detected = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._pose.process(rgb)

            if results.pose_landmarks:
                self._draw_skeleton(frame, results.pose_landmarks.landmark, w, h)
                detected += 1

            self._draw_overlay_text(frame, processed, n_frames, detected)
            writer.write(frame)
            processed += 1

        cap.release()
        writer.release()

        self.logger.info(
            f"완료: 검출 성공 {detected}/{processed} 프레임 "
            f"({detected/max(processed,1):.1%})"
        )
        return output_path

    def _draw_skeleton(self, frame, landmarks, w: int, h: int) -> None:
        """frame을 in-place로 수정"""
        import cv2

        # 뼈대
        for a, b in POSE_CONNECTIONS:
            la, lb = landmarks[a], landmarks[b]
            if la.visibility < self.visibility_threshold:
                continue
            if lb.visibility < self.visibility_threshold:
                continue
            pa = (int(la.x * w), int(la.y * h))
            pb = (int(lb.x * w), int(lb.y * h))
            color = self._bone_color(a, b)
            cv2.line(frame, pa, pb, color, self.line_thickness, cv2.LINE_AA)

        # 관절 점
        for i, lm in enumerate(landmarks):
            if lm.visibility < self.visibility_threshold:
                continue
            color = self._joint_color(i)
            cv2.circle(
                frame,
                (int(lm.x * w), int(lm.y * h)),
                self.point_radius,
                color,
                -1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _bone_color(a: int, b: int) -> Tuple[int, int, int]:
        if a in LEFT_INDICES and b in LEFT_INDICES:
            return COLOR_LEFT
        if a in RIGHT_INDICES and b in RIGHT_INDICES:
            return COLOR_RIGHT
        return COLOR_BONE

    @staticmethod
    def _joint_color(idx: int) -> Tuple[int, int, int]:
        if idx in LEFT_INDICES:
            return COLOR_LEFT
        if idx in RIGHT_INDICES:
            return COLOR_RIGHT
        return COLOR_JOINT

    def _draw_overlay_text(self, frame, frame_idx: int, total: int, detected: int) -> None:
        """좌상단에 진행 정보 표시"""
        import cv2

        text = f"frame {frame_idx+1}/{total} | detected {detected}"
        cv2.putText(
            frame, text, (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )