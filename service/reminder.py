#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
提醒核心服务
- CRUD 封装
- 定时检查（asyncio 后台任务）
- PowerShell Windows 原生通知
"""

import asyncio
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

from service.reminder_db import ReminderDB


class ReminderService:
    """提醒服务：管理提醒生命周期 + 定时检查 + 多渠道通知"""

    def __init__(self, db_path: str = "./reminders.db", check_interval: int = 30):
        """
        Args:
            db_path: SQLite 数据库路径
            check_interval: 检查间隔（秒），默认 30 秒
        """
        self.db = ReminderDB(db_path)
        self.check_interval = check_interval

        # 后台任务引用
        self._checker_task: Optional[asyncio.Task] = None

    # ========================== CRUD ==========================

    def create_reminder(self, title: str, content: str, remind_time: str, wechat_contact: str = "") -> dict:
        """创建提醒"""
        return self.db.create(title, content, remind_time, wechat_contact)

    def list_reminders(self, status: Optional[str] = None) -> dict:
        """获取提醒列表"""
        items = self.db.get_all(status)
        return {"total": len(items), "items": items}

    def get_reminder(self, reminder_id: str) -> Optional[dict]:
        """获取单条提醒"""
        return self.db.get_by_id(reminder_id)

    def update_reminder(self, reminder_id: str, **kwargs) -> Optional[dict]:
        """更新提醒"""
        return self.db.update(reminder_id, **kwargs)

    def delete_reminder(self, reminder_id: str) -> bool:
        """删除提醒"""
        return self.db.delete(reminder_id)

    def send_wechat_message(self, contact: str, message: str) -> bool:
        """即时发送微信消息（公开接口，供 API 调用）

        Args:
            contact: 微信联系人名称
            message: 消息内容

        Returns:
            True=发送成功, False=发送失败
        """
        return self._send_wechat_message(contact, message)

    # ========================== 通知渠道 ==========================

    def _send_windows_toast(self, title: str, message: str) -> bool:
        """通过 PowerShell NotifyIcon 气球提示发送 Windows 通知

        Returns:
            True=发送成功, False=发送失败
        """
        # 对 PowerShell 字符串中的特殊字符做转义
        safe_title = title.replace("'", "''").replace("\n", " ")[:100]
        safe_msg = message.replace("'", "''").replace("\n", " ")[:200]

        ps_script = (
            f"Add-Type -AssemblyName System.Windows.Forms; "
            f"$n = New-Object System.Windows.Forms.NotifyIcon; "
            f"$n.Icon = [System.Drawing.SystemIcons]::Information; "
            f"$n.BalloonTipTitle = '{safe_title}'; "
            f"$n.BalloonTipText = '{safe_msg}'; "
            f"$n.Visible = $true; "
            f"$n.ShowBalloonTip(5000); "
            f"Start-Sleep -Seconds 6"
        )
        try:
            result = subprocess.run(
                ["powershell.exe", "-Command", ps_script],
                capture_output=True, text=True, timeout=12
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def _send_wechat_message(self, contact: str, message: str) -> bool:
        """通过 Windows 侧 Python 调用 wechat_sender.py 操控微信发消息

        从 WSL / Windows 中调用 python.exe，执行 wechat_sender.py 脚本。
        自动适配 WSL 和原生 Windows 两种环境。

        Args:
            contact: 微信联系人名称
            message: 消息内容

        Returns:
            True=发送成功, False=发送失败
        """
        import logging
        logger = logging.getLogger("mineru")

        try:
            script_path = Path(__file__).parent.parent / "wechat_sender.py"

            # === 1. 确定 Windows 可用的脚本路径 ===
            windows_script = None

            # 方法 A: wslpath（WSL 环境）
            try:
                result = subprocess.run(
                    ["wslpath", "-w", str(script_path)],
                    capture_output=True, text=True, timeout=5
                )
                if result.returncode == 0 and result.stdout.strip():
                    windows_script = result.stdout.strip()
                    logger.info(f"wslpath 转换成功: {windows_script}")
            except FileNotFoundError:
                logger.debug("wslpath 不可用（非 WSL 环境），尝试其他方式")
            except Exception:
                logger.debug("wslpath 调用异常，尝试其他方式")

            # 方法 B: 直接把 WSL 路径传给 Windows Python（Windows Python 能识别 \\wsl.localhost\... 路径）
            if not windows_script:
                windows_script = str(script_path.resolve())
                logger.info(f"使用 WSL 路径: {windows_script}")

            # === 2. 确定 Python 可执行文件 ===
            python_exe = None
            for candidate in ["python.exe", "python3.exe", "python"]:
                try:
                    check = subprocess.run(
                        [candidate, "--version"],
                        capture_output=True, text=True, timeout=5
                    )
                    if check.returncode == 0:
                        python_exe = candidate
                        logger.info(f"找到 Python: {candidate} -> {check.stdout.strip()}")
                        break
                except FileNotFoundError:
                    continue

            if not python_exe:
                logger.error("未找到可用的 Python 解释器，请确保 Windows 已安装 Python 并添加到 PATH")
                return False

            # === 3. 执行脚本 ===
            cmd = [python_exe, windows_script, "--contact", contact, "--message", message]
            logger.info(f"微信发送: contact={contact}, message={message[:50]}...")
            logger.info(f"执行命令: {python_exe} {windows_script} --contact \"{contact}\" --message \"{message[:50]}...\"")

            proc = subprocess.run(
                cmd,
                capture_output=True, timeout=30
            )

            # 输出日志（Windows Python 输出 GBK，需手动解码）
            def _safe_decode(data: bytes) -> str:
                for enc in ["gbk", "utf-8", "latin-1"]:
                    try:
                        return data.decode(enc)
                    except (UnicodeDecodeError, LookupError):
                        continue
                return data.decode("utf-8", errors="replace")

            if proc.stdout:
                for line in _safe_decode(proc.stdout).strip().splitlines():
                    logger.info(f"[wechat_sender] {line}")
            if proc.stderr:
                for line in _safe_decode(proc.stderr).strip().splitlines():
                    logger.warning(f"[wechat_sender] {line}")

            if proc.returncode == 0:
                logger.info(f"微信消息发送成功: {contact}")
                return True
            else:
                logger.warning(f"微信发送失败 (exit={proc.returncode}): {contact}")
                return False

        except FileNotFoundError:
            logger.warning(
                "python.exe 未找到，请确保 Windows 已安装 Python 并添加到 PATH"
            )
            return False
        except subprocess.TimeoutExpired:
            logger.warning(f"微信发送超时: {contact}")
            return False
        except Exception:
            logger.exception(f"微信发送异常: {contact}")
            return False

    # ========================== 定时检查 ==========================

    async def start_checker(self) -> None:
        """启动后台定时检查任务"""
        if self._checker_task is not None:
            return

        self._checker_task = asyncio.create_task(self._check_loop())

    async def stop_checker(self) -> None:
        """停止后台定时检查任务"""
        if self._checker_task:
            self._checker_task.cancel()
            try:
                await self._checker_task
            except asyncio.CancelledError:
                pass
            self._checker_task = None

    async def _check_loop(self) -> None:
        """定时循环：检查到期提醒 → 发通知 → 标记已触发"""
        # 启动时先跑一次，处理重启期间可能错过的提醒
        await self._check_once()

        while True:
            try:
                await asyncio.sleep(self.check_interval)
                await self._check_once()
            except asyncio.CancelledError:
                break
            except Exception:
                import logging
                logging.getLogger("mineru").exception("提醒检查循环异常，将在下一轮重试")

    async def _check_once(self) -> None:
        """执行一次完整检查"""
        try:
            # 1. 查出所有该通知的提醒
            due = self.db.get_due_reminders()

            # 2. 逐个处理（单条损坏不影响其他提醒）
            now = datetime.now()
            import logging
            _logger = logging.getLogger("mineru")
            for r in due:
                try:
                    remind_dt = datetime.strptime(r["remind_time"], "%Y-%m-%d %H:%M:%S")
                    delta = remind_dt - now

                    # 准时提醒（时间已到）
                    if not r["triggered_now"] and delta.total_seconds() <= 0:
                        await self._trigger_notification(r, "now")

                    # 1h 提前提醒（优先于 24h 判断，因为更紧迫）
                    elif not r["triggered_1h"] and delta.total_seconds() <= 3600:
                        await self._trigger_notification(r, "1h")

                    # 24h 提前提醒
                    elif not r["triggered_24h"] and delta.total_seconds() <= 86400:
                        await self._trigger_notification(r, "24h")

                except ValueError:
                    _logger.error("提醒 %s (%s) 时间格式异常，跳过", r["id"], r.get("title", ""))
                except Exception:
                    _logger.exception("提醒 %s (%s) 处理异常，跳过", r["id"], r.get("title", ""))

            # 3. 清理过期提醒
            self.db.expire_old()
            self.db.cleanup_expired()

        except Exception:
            import logging
            logging.getLogger("mineru").exception("提醒检查异常")

    async def _trigger_notification(self, reminder: dict, level: str) -> None:
        """触发一条提醒通知

        Args:
            reminder: 提醒记录
            level: '24h' 或 '1h'
        """
        remind_dt = datetime.strptime(reminder["remind_time"], "%Y-%m-%d %H:%M:%S")
        time_str = remind_dt.strftime("%m月%d日 %H:%M")

        if level == "now":
            toast_title = f"🔔 准时提醒：「{reminder['title']}」时间已到！"
            toast_msg = f"时间：{time_str}\n{reminder['content'][:100]}"
        elif level == "24h":
            toast_title = f"⏰ 提醒：距离「{reminder['title']}」还有 24 小时"
            toast_msg = f"时间：{time_str}\n{reminder['content'][:100]}"
        else:
            toast_title = f"🚨 紧急：距离「{reminder['title']}」仅剩 1 小时！"
            toast_msg = f"时间：{time_str}\n{reminder['content'][:100]}"

        # 1. Windows 桌面通知（线程池执行避免阻塞事件循环）
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._send_windows_toast, toast_title, toast_msg)

        # 2. 准时提醒时：如果设置了微信联系人，自动发送微信消息
        if level == "now" and reminder.get("wechat_contact", "").strip():
            wechat_msg = f"🔔 提醒：{reminder['title']}\n\n{reminder['content']}"
            await loop.run_in_executor(
                None, self._send_wechat_message, reminder["wechat_contact"], wechat_msg
            )

        # 3. 标记已触发（防止重复通知）
        self.db.mark_triggered(reminder["id"], level)
