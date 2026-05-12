"""라벨링 모듈 - 치어리딩 동작 라벨 체계 및 Human-in-the-loop 라벨링

기획서의 ③번 세부 목표:
"치어리딩 동작 라벨링 체계 구축"
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .base import PipelineModule
from .data_converter import CheerDataSample


# 치어리딩 표준 동작 카테고리 (확장 가능)
DEFAULT_CHEER_ACTIONS: Dict[str, List[str]] = {
    "motions": [
        "high_v", "low_v", "high_touchdown", "low_touchdown",
        "t_motion", "broken_t", "diagonal", "punch", "clasp", "clap",
    ],
    "jumps": [
        "herkie", "toe_touch", "pike", "tuck", "hurdler", "around_the_world",
    ],
    "stunts": [
        "liberty", "extension", "cradle", "basket_toss", "elevator", "shoulder_sit",
    ],
    "tumbling": [
        "cartwheel", "round_off", "back_handspring", "back_tuck", "front_walkover",
    ],
    "props": [
        "pom_routine", "flag_routine", "megaphone", "ribbon_routine",
    ],
    "transitions": [
        "step_kick", "spin", "ripple", "level_change",
    ],
}


@dataclass
class LabelSchema:
    """라벨 분류 체계 스키마

    label 문자열은 "category.action" 형태를 강제한다. 예: "motions.high_v"
    """

    actions: Dict[str, List[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_CHEER_ACTIONS.items()}
    )

    def all_labels(self) -> List[str]:
        return [f"{cat}.{name}" for cat, names in self.actions.items() for name in names]

    def validate(self, label: str) -> bool:
        return label in self.all_labels()

    def add_action(self, category: str, action: str) -> None:
        self.actions.setdefault(category, []).append(action)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.actions, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> "LabelSchema":
        with open(path, "r", encoding="utf-8") as f:
            return cls(actions=json.load(f))


class Labeler(PipelineModule):
    """데이터 샘플에 라벨을 부착하고 스키마 준수 여부를 검증"""

    def __init__(self, schema: Optional[LabelSchema] = None, log_level: str = "INFO"):
        super().__init__(config=None, log_level=log_level)
        self.schema = schema or LabelSchema()

    def process(
        self,
        sample: CheerDataSample,
        label: str,
        sub_labels: Optional[List[str]] = None,
    ) -> CheerDataSample:
        if not self.schema.validate(label):
            raise ValueError(
                f"유효하지 않은 라벨: '{label}'.\n"
                f"가능한 라벨 일부: {self.schema.all_labels()[:5]} ..."
            )
        sample.label = label
        sample.sub_labels = sub_labels
        self.logger.info(f"라벨 부착: {sample.clip_id} → {label}")
        return sample

    def bulk_label(
        self,
        labels_file: Path,
        samples: Dict[str, CheerDataSample],
    ) -> Dict[str, CheerDataSample]:
        """{clip_id: {label, sub_labels}} JSON 파일로 일괄 라벨링"""
        with open(labels_file, "r", encoding="utf-8") as f:
            label_map = json.load(f)

        for clip_id, info in label_map.items():
            if clip_id not in samples:
                self.logger.warning(f"클립을 찾을 수 없음: {clip_id}")
                continue
            self.process(samples[clip_id], info["label"], info.get("sub_labels"))
        return samples
