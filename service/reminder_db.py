#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
提醒数据访问层 (SQLite)
- 创建表结构
- CRUD 操作
- 查询到期提醒
"""

import sqlite3
import uuid
from datetime import datetime
from typing import Optional


class ReminderDB:
    """SQLite 提醒数据库管理"""

    def __init__(self, db_path: str = "./reminders.db"):
        self.db_path = str(db_path)
        self._init_db()

    # ========================== 连接管理 ==========================

    def _get_conn(self) -> sqlite3.Connection:
        """每次获取新连接，线程安全"""
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    # ========================== 建表 ==========================

    def _init_db(self) -> None:
        """创建表和索引"""
        conn = self._get_conn()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS reminders (
                    id             TEXT PRIMARY KEY,
                    title          TEXT NOT NULL,
                    content        TEXT NOT NULL DEFAULT '',
                    remind_time    TEXT NOT NULL,
                    wechat_contact TEXT NOT NULL DEFAULT '',
                    status         TEXT NOT NULL DEFAULT 'active',
                    triggered_24h  INTEGER NOT NULL DEFAULT 0,
                    triggered_1h   INTEGER NOT NULL DEFAULT 0,
                    triggered_now  INTEGER NOT NULL DEFAULT 0,
                    created_at     TEXT NOT NULL,
                    updated_at     TEXT NOT NULL
                )
            """)
            # 兼容旧表：如果缺少 triggered_now 列则自动补齐
            try:
                conn.execute("ALTER TABLE reminders ADD COLUMN triggered_now INTEGER NOT NULL DEFAULT 0")
            except sqlite3.OperationalError:
                pass  # 列已存在，忽略
            # 兼容旧表：如果缺少 wechat_contact 列则自动补齐
            try:
                conn.execute("ALTER TABLE reminders ADD COLUMN wechat_contact TEXT NOT NULL DEFAULT ''")
            except sqlite3.OperationalError:
                pass  # 列已存在，忽略
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_remind_time
                ON reminders(remind_time)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_status
                ON reminders(status)
            """)
            conn.commit()
        finally:
            conn.close()

    # ========================== 创建 ==========================

    def create(self, title: str, content: str, remind_time: str, wechat_contact: str = "") -> dict:
        """创建提醒

        Args:
            title: 提醒标题
            content: 提醒内容
            remind_time: 提醒时间，格式 "2026-07-10 14:00:00"
            wechat_contact: 微信联系人名称（可选）

        Returns:
            创建的提醒记录
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        reminder_id = str(uuid.uuid4())

        conn = self._get_conn()
        try:
            conn.execute(
                """
                INSERT INTO reminders (id, title, content, remind_time, wechat_contact, status,
                                       triggered_24h, triggered_1h, triggered_now, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'active', 0, 0, 0, ?, ?)
                """,
                [reminder_id, title, content, remind_time, wechat_contact, now, now]
            )
            conn.commit()
        finally:
            conn.close()

        return self.get_by_id(reminder_id)

    # ========================== 查询 ==========================

    def get_all(self, status: Optional[str] = None) -> list[dict]:
        """获取所有提醒，可按状态过滤

        Args:
            status: None=全部, 'active'=活跃, 'expired'=过期, 'dismissed'=已关闭
        """
        conn = self._get_conn()
        try:
            if status:
                rows = conn.execute(
                    "SELECT * FROM reminders WHERE status = ? ORDER BY remind_time ASC",
                    [status]
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM reminders ORDER BY remind_time ASC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_by_id(self, reminder_id: str) -> Optional[dict]:
        """根据 ID 获取单条提醒"""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM reminders WHERE id = ?", [reminder_id]
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_due_reminders(self) -> list[dict]:
        """查询所有需要触发提醒的记录

        条件：
        - 状态为 active
        - 24h 通知未触发 且 距离 remind_time ≤ 24h 且 remind_time 尚未过期
        - 或 1h 通知未触发 且 距离 remind_time ≤ 1h 且 remind_time 尚未过期
        - 或 准时通知未触发 且 remind_time 已到（≤ now）
        """
        conn = self._get_conn()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            rows = conn.execute(
                """
                SELECT * FROM reminders
                WHERE status = 'active'
                  AND (
                    (triggered_24h = 0
                     AND remind_time <= datetime(?, '+24 hours')
                     AND remind_time > datetime(?, '+1 hours'))
                    OR
                    (triggered_1h = 0
                     AND remind_time <= datetime(?, '+1 hours')
                     AND remind_time > ?)
                    OR
                    (triggered_now = 0
                     AND remind_time <= ?)
                  )
                ORDER BY remind_time ASC
                """,
                [now, now, now, now, now]
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ========================== 更新 ==========================

    def update(self, reminder_id: str, **kwargs) -> Optional[dict]:
        """更新提醒字段

        可更新字段: title, content, remind_time
        （status 由系统内部管理，不可通过 API 直接修改）

        Args:
            reminder_id: 提醒 ID
            **kwargs: 要更新的字段键值对

        Returns:
            更新后的记录，不存在则返回 None
        """
        allowed_fields = {"title", "content", "remind_time", "wechat_contact"}
        updates = {k: v for k, v in kwargs.items() if k in allowed_fields}

        if not updates:
            return self.get_by_id(reminder_id)

        updates["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 如果修改了提醒时间，重置所有触发标志，确保新时间能正常触发通知
        if "remind_time" in updates:
            updates["triggered_24h"] = 0
            updates["triggered_1h"] = 0
            updates["triggered_now"] = 0

        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        values = list(updates.values()) + [reminder_id]

        conn = self._get_conn()
        try:
            conn.execute(
                f"UPDATE reminders SET {set_clause} WHERE id = ?", values
            )
            conn.commit()
        finally:
            conn.close()

        return self.get_by_id(reminder_id)

    def mark_triggered(self, reminder_id: str, level: str) -> None:
        """标记提醒已触发

        Args:
            reminder_id: 提醒 ID
            level: '24h'、'1h' 或 'now'
        """
        field_map = {"24h": "triggered_24h", "1h": "triggered_1h", "now": "triggered_now"}
        field = field_map.get(level, "triggered_now")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = self._get_conn()
        try:
            conn.execute(
                f"UPDATE reminders SET {field} = 1, updated_at = ? WHERE id = ?",
                [now, reminder_id]
            )
            conn.commit()
        finally:
            conn.close()

    def dismiss(self, reminder_id: str) -> None:
        """关闭提醒（用户手动关闭弹窗）"""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE reminders SET status = 'dismissed', updated_at = ? WHERE id = ?",
                [now, reminder_id]
            )
            conn.commit()
        finally:
            conn.close()

    def expire_old(self) -> int:
        """将已过期超过 1 小时的提醒标记为 expired

        Returns:
            标记为过期的记录数
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = self._get_conn()
        try:
            cursor = conn.execute(
                """
                UPDATE reminders
                SET status = 'expired', updated_at = ?
                WHERE status = 'active'
                  AND remind_time <= datetime(?, '-1 hours')
                """,
                [now, now]
            )
            conn.commit()
            return cursor.rowcount
        finally:
            conn.close()

    def cleanup_expired(self) -> int:
        """删除已过期超过 24 小时的提醒

        Returns:
            删除的记录数
        """
        conn = self._get_conn()
        try:
            cursor = conn.execute(
                """
                DELETE FROM reminders
                WHERE status = 'expired'
                  AND remind_time <= datetime(?, '-24 hours')
                """,
                [datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
            )
            conn.commit()
            return cursor.rowcount
        finally:
            conn.close()

    # ========================== 删除 ==========================

    def delete(self, reminder_id: str) -> bool:
        """删除提醒

        Returns:
            True=删除成功, False=记录不存在
        """
        conn = self._get_conn()
        try:
            cursor = conn.execute(
                "DELETE FROM reminders WHERE id = ?", [reminder_id]
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    # ========================== 统计 ==========================

    def count_by_status(self) -> dict:
        """按状态统计数量"""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM reminders GROUP BY status"
            ).fetchall()
            return {r["status"]: r["cnt"] for r in rows}
        finally:
            conn.close()
