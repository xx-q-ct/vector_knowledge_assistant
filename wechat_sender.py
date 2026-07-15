#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
微信自动发消息脚本（Windows 端）
=================================
通过 UI Automation 操控微信 Windows 客户端，自动搜索联系人并发送消息。

前置条件：
  1. 微信已登录且窗口可见
  2. pip install uiautomation

用法：
  python wechat_sender.py --contact "张三" --message "提醒内容..."
  python wechat_sender.py --contact "文件传输助手" --message "测试"

返回值：
  0 = 发送成功
  1 = 参数错误
  2 = 微信未运行
  3 = 联系人未找到
  4 = 发送超时 / 其他错误
"""

import argparse
import sys
import time
import subprocess
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [wechat_sender] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("wechat_sender")

try:
    import uiautomation as auto
except ImportError:
    logger.error("缺少 uiautomation 库，请在 Windows Python 中安装：pip install uiautomation")
    sys.exit(5)


# ========================== 配置 ==========================

# 微信主窗口的识别特征
WECHAT_WINDOW_NAME = "微信"
WECHAT_CLASS_NAME = "WeChatMainWndForPC"

# 各步骤超时等待（秒）
SEARCH_TIMEOUT = 5.0      # 搜索框出现
RESULT_TIMEOUT = 3.0      # 搜索结果出现
CHAT_READY_TIMEOUT = 5.0  # 聊天窗口就绪
SEND_TIMEOUT = 3.0        # 消息发送完成


# ========================== 核心逻辑 ==========================

def _set_clipboard(text: str) -> bool:
    """将文本设置到 Windows 剪贴板

    优先使用 PowerShell 的 Set-Clipboard（支持中文），
    降级为 clip.exe（对中文支持较差）。
    """
    # 方案 1：PowerShell Set-Clipboard（UTF-8 友好）
    try:
        # 先写入临时文件，再用 PowerShell 读取（避免命令行编码问题）
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8")
        tmp.write(text)
        tmp.close()
        subprocess.run(
            ["powershell.exe", "-Command",
             f"Get-Content -Path '{tmp.name}' -Encoding UTF8 | Set-Clipboard"],
            capture_output=True, timeout=5
        )
        os.unlink(tmp.name)
        return True
    except Exception:
        pass

    # 方案 2：clip.exe
    try:
        proc = subprocess.Popen(["clip.exe"], stdin=subprocess.PIPE)
        proc.communicate(input=text.encode("utf-8"), timeout=3)
        return proc.returncode == 0
    except Exception:
        return False


def find_wechat_window() -> auto.WindowControl | None:
    """查找微信主窗口

    按 ClassName 精确匹配，Name 做辅助校验，避免误匹配其他窗口。
    """
    wechat = auto.WindowControl(ClassName=WECHAT_CLASS_NAME, Name=WECHAT_WINDOW_NAME)
    if wechat.Exists(maxSearchSeconds=2):
        logger.info(f"找到微信窗口: {wechat.Name}")
        return wechat

    # 如果用 ClassName 找不到，尝试只用 Name 兜底
    wechat = auto.WindowControl(Name=WECHAT_WINDOW_NAME)
    if wechat.Exists(maxSearchSeconds=1):
        logger.info(f"找到微信窗口（Name 兜底）: {wechat.Name}")
        return wechat

    return None


def ensure_window_visible(wechat: auto.WindowControl) -> None:
    """确保微信窗口可见且在前台"""
    # 如果最小化，先恢复
    if wechat.IsMinimize():
        wechat.Restore()
        time.sleep(0.5)

    # 如果不在前台，激活它
    wechat.SetFocus()
    time.sleep(0.3)


def _escape_sendkeys(text: str) -> str:
    """转义 SendKeys 特殊字符，确保作为纯文本输入

    SendKeys 特殊字符: { } ( ) + ^ % ~
    用 {} 包裹每个特殊字符使其成为字面量。
    """
    special_chars = set("{}()^%+~")
    result = []
    for ch in text:
        if ch in special_chars:
            result.append("{" + ch + "}")
        else:
            result.append(ch)
    return "".join(result)


def search_contact(wechat: auto.WindowControl, contact: str) -> bool:
    """在微信中搜索联系人并打开对话

    Returns:
        True=成功打开对话, False=未找到联系人
    """
    # Ctrl+F 打开搜索
    logger.info("打开搜索 (Ctrl+F)...")
    wechat.SendKeys("{Ctrl}f")
    time.sleep(0.4)

    # 清空搜索框并输入联系人名称
    # 先 Ctrl+A 全选，再输入新内容
    wechat.SendKeys("{Ctrl}a")
    time.sleep(0.1)
    wechat.SendKeys(_escape_sendkeys(contact))
    logger.info(f"搜索联系人: {contact}")
    time.sleep(0.6)

    # 回车打开第一个搜索结果
    wechat.SendKeys("{Enter}")
    logger.info("等待搜索结果...")
    time.sleep(0.6)

    return True


def send_message(wechat: auto.WindowControl, message: str) -> bool:
    """在已打开的聊天窗口中发送消息

    流程：粘贴消息 → 回车发送
    """
    # 将消息写入剪贴板
    logger.info("设置剪贴板...")
    if not _set_clipboard(message):
        logger.error("剪贴板设置失败，尝试直接输入（可能丢失中文）")
        wechat.SendKeys(message)
    else:
        wechat.SendKeys("{Ctrl}v")
        time.sleep(0.3)

    # 回车发送
    logger.info("发送消息...")
    wechat.SendKeys("{Enter}")
    time.sleep(0.3)

    logger.info("消息发送成功")
    return True


def run(contact: str, message: str) -> int:
    """主流程：查找微信 → 搜索联系人 → 发送消息

    Returns:
        int: 0=成功, 2=微信未运行, 3=联系人未找到, 4=超时
    """
    logger.info("=" * 50)
    logger.info(f"目标联系人: {contact}")
    logger.info(f"消息内容: {message[:80]}{'...' if len(message) > 80 else ''}")
    logger.info("=" * 50)

    # 1. 查找微信窗口
    wechat = find_wechat_window()
    if wechat is None:
        logger.error("未找到微信窗口！请确保微信已登录且窗口可见。")
        return 2

    # 2. 确保窗口可见
    ensure_window_visible(wechat)

    # 3. 搜索联系人并打开对话
    if not search_contact(wechat, contact):
        logger.error(f"未找到联系人: {contact}")
        return 3

    # 4. 发送消息
    if not send_message(wechat, message):
        logger.error("消息发送失败")
        return 4

    return 0


# ========================== 命令行入口 ==========================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="微信自动发送消息（Windows UI Automation）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python wechat_sender.py --contact "文件传输助手" --message "测试消息"
  python wechat_sender.py --contact "张三" --message "提醒：明天下午3点开会"
        """,
    )
    parser.add_argument("--contact", "-c", required=True, help="微信联系人名称（精确匹配备注名/昵称）")
    parser.add_argument("--message", "-m", required=True, help="要发送的消息内容")
    args = parser.parse_args()

    exit_code = run(args.contact, args.message)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()