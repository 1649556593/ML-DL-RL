"""日志工具：同时输出到控制台和 log 目录下的文件。"""
import logging
from datetime import datetime

from 机器学习.load_predict_project.utils.common import LOG_DIR


def get_logger(name: str = "run", level: int = logging.INFO) -> logging.Logger:
    """创建（或复用）一个日志对象，日志文件保存在项目根目录的 log 下。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")

    file_handler = logging.FileHandler(
        LOG_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log",
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger
