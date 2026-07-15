#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Redis 短期会话记忆模块
功能：
1. 存储多轮对话历史（session_id → List of messages）
2. 自动 TTL 过期 + 轮数裁剪
3. Redis 不可用时自动降级为进程内存
"""

import json
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.logger import logger

try:
    import redis
    _redis_available = True
except ImportError:
    _redis_available = False
    logger.warning("redis-py 未安装，将使用进程内存作为对话历史存储。安装: pip install redis")


class RedisMemory:
    """Redis 短期会话记忆管理器

    存储结构：
        Key:    chat:session:{session_id}
        Value:  Redis List，每元素为 JSON: {"role": "user"|"assistant", "content": "..."}
        TTL:    每次读写自动续期
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        ttl: int = 1800,
        max_turns: int = 10,
    ) -> None:
        """
        Args:
            redis_url: Redis 连接地址
            ttl: 会话过期时间（秒），默认 30 分钟
            max_turns: 最大保留轮数（一轮 = 1 user + 1 assistant），默认 10 轮
        """
        self.redis_url = redis_url
        self.ttl = ttl
        self.max_turns = max_turns
        self._client: Optional["redis.Redis"] = None
        self._redis_connected = False

        # 降级存储：Redis 不可用时使用进程内内存
        self._fallback_store: dict[str, deque[dict]] = defaultdict(
            lambda: deque(maxlen=max_turns * 2)
        )

        # 初始化连接
        if _redis_available:
            self._try_connect()
        else:
            logger.warning("redis-py 不可用，对话历史将存储在进程内存中（重启丢失）")

    # ========================== 连接管理 ================================

    def _try_connect(self) -> bool:
        """尝试连接 Redis，失败不抛异常"""
        try:
            self._client = redis.Redis.from_url(
                self.redis_url,
                socket_connect_timeout=2,
                socket_timeout=2,
                decode_responses=True,
            )
            self._client.ping()
            self._redis_connected = True
            logger.info(f"Redis 连接成功: {self.redis_url}")
            return True
        except Exception as e:
            self._redis_connected = False
            self._client = None
            logger.warning(f"Redis 连接失败 ({e})，降级为进程内存存储")
            return False

    def _ensure_connection(self) -> bool:
        """确保 Redis 连接可用，不可用时尝试重连（不 ping，实际操作时才检测）"""
        if self._redis_connected and self._client:
            return True

        # 尝试重连
        if _redis_available:
            return self._try_connect()
        return False

    def health_check(self) -> bool:
        """返回 Redis 是否当前可用"""
        return self._ensure_connection()

    # ========================== 核心操作 ================================

    def _key(self, session_id: str) -> str:
        """构建 Redis key"""
        return f"chat:session:{session_id}"

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """追加一条消息到会话历史

        Args:
            session_id: 会话 ID
            role: "user" 或 "assistant"
            content: 消息内容
        """
        if not session_id:
            return

        msg_json = json.dumps({"role": role, "content": content}, ensure_ascii=False)

        if self._ensure_connection() and self._client:
            try:
                key = self._key(session_id)
                pipe = self._client.pipeline()
                pipe.rpush(key, msg_json)
                # 裁剪：保留最近 max_turns * 2 条消息
                pipe.ltrim(key, -self.max_turns * 2, -1)
                # 续期 TTL
                pipe.expire(key, self.ttl)
                pipe.execute()
                return
            except Exception as e:
                logger.warning(f"Redis 写入失败: {e}，降级到内存")
                self._redis_connected = False

        # 降级到内存
        self._fallback_store[session_id].append({"role": role, "content": content})

    def get_history(self, session_id: str) -> list[dict]:
        """获取会话的完整消息历史

        Returns:
            [{"role": "user", "content": "..."}, ...]
        """
        if not session_id:
            return []

        if self._ensure_connection() and self._client:
            try:
                key = self._key(session_id)
                raw_list = self._client.lrange(key, 0, -1)
                # 续期
                if raw_list:
                    self._client.expire(key, self.ttl)
                return [json.loads(msg) for msg in raw_list]
            except Exception as e:
                logger.warning(f"Redis 读取失败: {e}，降级到内存")
                self._redis_connected = False

        # 降级到内存
        return list(self._fallback_store.get(session_id, []))

    def get_messages_for_llm(self, session_id: str) -> list[dict]:
        """获取可直接喂给 Ollama /api/chat 的 messages 列表

        历史消息原样返回（role + content），不包含检索上下文。
        当前问题的检索上下文由 vectorize.py 单独构建。

        Returns:
            [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
        """
        history = self.get_history(session_id)
        # 确保返回的是 role + content 格式
        return [{"role": m["role"], "content": m["content"]} for m in history]

    def clear_session(self, session_id: str) -> bool:
        """删除指定会话"""
        if not session_id:
            return False

        success = False

        if self._ensure_connection() and self._client:
            try:
                self._client.delete(self._key(session_id))
                success = True
            except Exception:
                pass

        # 同时清理内存
        self._fallback_store.pop(session_id, None)
        return success

    def get_session_info(self, session_id: str) -> dict:
        """获取会话统计信息"""
        history = self.get_history(session_id)
        turns = len(history) // 2
        return {
            "session_id": session_id,
            "turns": turns,
            "messages": len(history),
            "storage": "redis" if self._redis_connected else "memory",
        }


# ========================== 独立测试入口 ==========================

def main() -> None:
    """简单自测"""
    mem = RedisMemory(ttl=60, max_turns=3)
    sid = "test-session-001"

    print(f"Redis 状态: {'连接' if mem.health_check() else '内存模式'}")

    # 模拟对话
    mem.add_message(sid, "user", "有哪些关于港集团的合同？")
    mem.add_message(sid, "assistant", "共找到 3 份港集团相关合同：港集团176861、港集团177419 等。")
    mem.add_message(sid, "user", "第二个合同的金额是多少？")

    history = mem.get_messages_for_llm(sid)
    print(f"\n会话 {sid} 的对话历史 ({len(history)} 条):")
    for i, msg in enumerate(history, 1):
        print(f"  [{i}] {msg['role']}: {msg['content'][:60]}...")

    info = mem.get_session_info(sid)
    print(f"\n会话信息: {info}")

    # 清理
    mem.clear_session(sid)
    print("会话已清理")


if __name__ == "__main__":
    main()
