"""포즈 시각화 - 원본 영상에 33-keypoint 스켈레톤 오버레이

사용:
    python tools/visualize.py --input data/raw/cam0_clip_001.mp4
    python tools/visualize.py --input data/raw/cam0_clip_001.mp4 \\
                              --output data/processed/overlay.mp4 \\
                              --complexity 1
"""
import argparse
from pathlib import Path

from cheerdynamics_ai.config import PoseEstimationConfig
from cheerdynamics_ai.pipelines import PoseVisualizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, required=True,
        help="원본 영상 경로 (mp4)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="출력 영상 경로. 미지정 시 입력파일명 옆에 _overlay 붙여 저장",
    )
    parser.add_argument(
        "--complexity", type=int, default=0, choices=[0, 1, 2],
        help="MediaPipe 모델 복잡도. 0=lite(빠름), 2=heavy(정확)",
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = args.input.with_name(args.input.stem + "_overlay.mp4")

    config = PoseEstimationConfig(model_complexity=args.complexity)
    visualizer = PoseVisualizer(config)
    output = visualizer.overlay(args.input, args.output)

    print(f"\n저장됨: {output}")
    print(f"   QuickTime이나 VLC로 열어보세요.")


if __name__ == "__main__":
    main()