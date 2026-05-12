"""공용 로거 유틸리티"""
import logging
import sys


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """모듈 단위 로거 생성 (중복 핸들러 방지)"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, level.upper()))
    return logger
