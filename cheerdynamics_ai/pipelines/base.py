"""모든 파이프라인 단계가 상속받는 추상 베이스 클래스"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..utils.logger import get_logger


class PipelineModule(ABC):
    """파이프라인 단계의 공통 인터페이스

    하위 클래스는 process(data) 메서드를 구현해야 한다.
    인스턴스를 함수처럼 호출하면(__call__) 자동으로 로그와 함께 process가 실행된다.
    """

    def __init__(self, config: Any = None, log_level: str = "INFO"):
        self.config = config
        self.logger = get_logger(self.__class__.__name__, log_level)

    @abstractmethod
    def process(self, data: Any) -> Any:
        """입력 데이터를 받아 처리 결과를 반환"""
        raise NotImplementedError

    def __call__(self, data: Any) -> Any:
        self.logger.info(f"{self.__class__.__name__} 처리 시작")
        result = self.process(data)
        self.logger.info(f"{self.__class__.__name__} 처리 완료")
        return result
