# utils/logger.py
"""日志管理模块"""
import logging
from pathlib import Path
from typing import Optional
import os
from dotenv import load_dotenv

try:
    import colorlog
    _colorlog_available = True
except ImportError:
    _colorlog_available = False

# 加载 .env
load_dotenv()

# ========== 日志配置==========
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.getenv("LOG_FILE", "logs/app.log")


class LoggerManager:
    """日志管理器"""

    _instance: Optional['LoggerManager'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "_initialized"):
            self._initialized = True
            self._setup_log_directory()
            self._loggers = {}

    def _setup_log_directory(self):
        """创建日志目录"""
        log_path = Path(LOG_FILE)
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def get_logger(self, name: str) -> logging.Logger:
        """获取日志器"""
        if name in self._loggers:
            return self._loggers[name]

        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

        if logger.handlers:
            return logger

        # 控制台输出（带颜色，colorlog 不可用时降级为普通格式）
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.DEBUG)
        if _colorlog_available:
            console_formatter = colorlog.ColoredFormatter(
                '%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S',
                log_colors={
                    'DEBUG': 'cyan',
                    'INFO': 'green',
                    'WARNING': 'yellow',
                    'ERROR': 'red',
                    'CRITICAL': 'red,bg_white',
                }
            )
        else:
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S',
            )
        console_handler.setFormatter(console_formatter)

        # 文件输出
        file_handler = logging.FileHandler(
            LOG_FILE,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
        )
        file_handler.setFormatter(file_formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

        self._loggers[name] = logger
        return logger


# 全局日志管理器实例
_logger_manager = LoggerManager()


def get_logger(name: str = "mineru") -> logging.Logger:
    """获取日志对象"""
    return _logger_manager.get_logger(name)


# 创建默认 logger 实例（方便 from utils.logger import logger）
logger = get_logger("mineru")