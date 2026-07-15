#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
共享 LLM 调用工具
提供指数退避重试逻辑，避免 ai_extraction.py 和 vectorize.py 重复实现
"""

import time
import logging

logger = logging.getLogger("mineru")


def compute_backoff(attempt: int, base: float = 3.0, max_wait: float = 60.0) -> float:
    """计算指数退避等待时间

    Args:
        attempt: 当前重试次数（0-based）
        base: 基础等待秒数
        max_wait: 最大等待秒数上限

    Returns:
        等待秒数
    """
    return min(base * (2 ** attempt), max_wait)


def llm_retry_sleep(attempt: int, max_retries: int, error_type: str = "请求") -> bool:
    """LLM 重试等待，返回是否应继续重试

    Args:
        attempt: 当前重试次数（0-based）
        max_retries: 最大重试次数
        error_type: 错误描述（用于日志）

    Returns:
        True=应继续重试, False=已达上限
    """
    if attempt >= max_retries - 1:
        return False

    wait = compute_backoff(attempt)
    logger.warning("  %s失败 (尝试 %d/%d)，等待 %.0fs 后重试...", error_type, attempt + 1, max_retries, wait)
    time.sleep(wait)
    return True