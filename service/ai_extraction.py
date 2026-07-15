#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
AI 提取模块
读取 Markdown 文件，让 AI 自动判断文档类型并提取元数据
输出: ai_text_output/*.txt + metadata_output/*.json
"""
import os
import sys
import re
import time
import json
import random
import hashlib
from pathlib import Path
from datetime import datetime
from threading import Lock
from typing import Optional
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.logger import logger


class AIExtraction:
    """AI 提取器 —— 智能识别文档类型，提取元数据，生成自然语言描述"""

    def __init__(
        self,
        input_folder: str = "./markdown_output",
        output_folder: str = "./ai_text_output",
        metadata_folder: str = "./metadata_output",
        api_url: Optional[str] = None,
        model_name: Optional[str] = None,
        max_workers: int = 3,
        request_interval: float = 1.0,
        max_content_length: int = 12000,
        request_timeout: int = 300,
    ) -> None:
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.metadata_folder = metadata_folder
        self.max_workers = max_workers
        self.request_interval = request_interval
        self.max_content_length = max_content_length
        self.request_timeout = request_timeout

        load_dotenv()
        self.api_url = (api_url or os.getenv("BASE_URL", "")).rstrip("/") + "/api/chat"
        self.model_name = model_name or os.getenv("MODEL_NAME")

        # Ollama 本地服务无需 API_KEY，但保留校验以防 BASE_URL 未配置
        if not self.api_url or self.api_url.rstrip("/").endswith("/api/chat") and not self.api_url.startswith("http"):
            raise ValueError("未设置 BASE_URL，请在 .env 中配置或传入参数")

        # 请求间隔锁
        self._request_lock = Lock()
        self._last_request_time = 0

    # ============================ 智能内容截断 ================================

    def _smart_truncate(self, content: str, max_length: int = 12000) -> str:
        """
        智能截断：保留开头、结尾和关键段落
        确保不丢失设备名称、金额、买卖双方等关键信息
        因为LLM上下文窗口有限,文档过长会导致迷失,所以既要保证截断,又要保证关键信息的提取
        """
        if len(content) <= max_length:
            return content

        logger.info(f"  内容过长 ({len(content)} 字符)，进行智能截断...")

        # 1. 关键段落的标记词
        key_markers = [
            "设备", "型号", "单价", "数量", "金额", "总价",
            "供应商", "采购方", "购买方", "中标", "报价",
            "付款", "合同", "技术", "规格", "参数",
            "质量标准", "运输", "验收", "违约责任"
        ]

        lines = content.split('\n')
        total_lines = len(lines)

        # 2. 预先计算所有段落边界
        head_end = min(int(total_lines * 0.3), 150)
        tail_start = max(0, total_lines - 80)

        # 3. 标记包含关键词的行索引
        important_indices = []
        for idx, line in enumerate(lines):
            if any(marker in line for marker in key_markers):
                important_indices.append(idx)

        preserved_parts = []

        # 4.1 开头部分
        preserved_parts.append('\n'.join(lines[:head_end]))

        # 4.2 关键行及其上下文
        if important_indices:
            important_lines: set[int] = set()
            for idx in important_indices[:50]:
                start = max(0, idx - 2)
                end = min(total_lines, idx + 3)
                important_lines.update(range(start, end))

            important_sorted = sorted(important_lines)
            key_content = '\n'.join(lines[i] for i in important_sorted[:150])
            preserved_parts.append(key_content)

        # 4.3 中间采样
        mid_sample_start = head_end
        mid_sample_end = min(mid_sample_start + 80, tail_start)
        if mid_sample_end > mid_sample_start:
            middle = '\n'.join(lines[mid_sample_start:mid_sample_end])
            if middle.strip():
                preserved_parts.append(middle)

        # 4.4 结尾部分
        preserved_parts.append('\n'.join(lines[tail_start:]))

        # 5. 合并并控制总长度
        final_content = '\n\n...\n\n'.join(preserved_parts)

        if len(final_content) > max_length:
            final_content = (
                final_content[:2000] +
                "\n\n... [中间部分已省略] ...\n\n" +
                final_content[-1500:]
            )
            if len(final_content) > max_length:
                final_content = final_content[:max_length]

        logger.info(f"  截断后长度: {len(final_content)} 字符")
        return final_content

    # ============================ 大模型调用 ==================================

    def _call_llm_api(self, prompt: str, max_retries: int = 5) -> str:
        """调用大模型 API，返回文本内容（带真正的请求间隔控制）"""
        
        # 请求间隔控制：先计算等待时长，释放锁后再 sleep，避免阻塞其他线程
        with self._request_lock:
            current_time = time.time()
            time_since_last = current_time - self._last_request_time
            if time_since_last < self.request_interval:
                sleep_time = self.request_interval - time_since_last
            else:
                sleep_time = 0

        if sleep_time > 0:
            time.sleep(sleep_time)

        with self._request_lock:
            self._last_request_time = time.time()

        headers = {
            "Content-Type": "application/json"
        }

        data = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "你是一名专业的数据提取助手，根据要求生成结构化输出。"},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.1,
            "max_tokens": 8192,
            "stream": False
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(self.api_url, headers=headers, json=data, timeout=self.request_timeout)
                response.raise_for_status()
                result = response.json()
                # Ollama /api/chat 响应格式: {"message": {"content": "..."}, ...}
                content = result["message"]["content"]
                return content.strip()

            except requests.exceptions.Timeout:
                logger.warning(f"  请求超时 (尝试 {attempt + 1}/{max_retries})")
                wait = min(5 * (2 ** attempt), 60)
                time.sleep(wait)

            except requests.exceptions.RequestException as e:
                logger.warning(f"  请求失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                wait = min(3 * (2 ** attempt), 30)
                time.sleep(wait)

            except Exception as e:
                logger.error(f"  未知错误: {e}")
                if attempt < max_retries - 1:
                    time.sleep(5 * (attempt + 1))
                    continue
                else:
                    break

        return ""

    # ========================== 构建 Prompt ==================================

    def _build_prompt(self, markdown_content: str, file_name: str) -> str:
        """构建 Prompt:提取采购/销售/中标/使用指南等关键信息"""

        # 智能截断内容
        truncated_content = self._smart_truncate(markdown_content, self.max_content_length)

        return f"""
分析以下文档，提取关键信息，输出 JSON。
文档名：{file_name}
内容：
{truncated_content}

【必须提取的字段】：
- doc_type: 文档类型（中标通知书/报价单/付款通知单/招标公告/技术要求/合同/其他）
- title: 标题或项目名称
- date: 日期(YYYY-MM-DD,没有则 null)
- device_name: 设备/物料名称包括型号（核心字段，必须提取，尽可能完整）
- supplier: 供应商/出售方公司名称（没有则 null)
- buyer: 采购方/购买方公司名称（没有则 null)
- unit_price: 单价（数字，没有则 null)
- quantity: 数量（数字，没有则 null)
- amount: 总金额（数字，没有则 null)
- require: 文本中明确的技术要求或使用方法或者备注(没有则null)
- amount_type: 金额类型（预付款/报价/中标/成交/付款/合同总价）
- related_docs: 关联的其他文档名称（仅当文档中明确引用/提及了其他具体文件时提取文件名；如果没有引用任何文件，必须返回 null，不要编造或推断文档名）
- summary: 150-250字的内容摘要(必须包含以下要素):
  * 设备名称、型号
  * 买卖双方公司
  * 金额、数量
  * 如果是合同，写清该文档中存在的：质量标准、运输标准、付款标准、发票标准、验收标准、违约责任
  * 如果是技术要求，写清技术规格和参数
  * 如果是中标通知，写清中标项目和中标金额

【按文档类型的提取重点】：
- 中标通知书：重点提取中标项目名称、中标金额、中标单位、招标编号、中标日期
- 合同：重点提取合同双方、合同总价、付款方式、质量标准、运输标准、验收标准、违约责任
- 技术要求：重点提取设备技术参数、规格型号、性能指标、验收条件
- 报价单：重点提取报价项目、单价、数量、总价、报价有效期
- 付款通知单：重点提取付款金额、付款事由、收款方、付款日期
- 招标公告：重点提取招标项目、投标截止日期、资格要求

【重要】：
1. device_name 是核心字段，必须从文档中提取，如果确实没有则写 "未明确"
2. summary 要丰富详细，便于后续向量检索。必须根据 doc_type 补充类型特有信息
3. 所有金额字段保持数字格式，不要带单位
4. related_docs 必须是文档中实际出现的文件名，不得推断或编造

【输出格式】：
{{"doc_type":"","title":"","date":"","device_name":"","supplier":"","buyer":"","unit_price":null,"quantity":null,"amount":null,"amount_type":"","require":"","related_docs":"","summary":""}}

只输出 JSON，不要其他内容。
"""

    # ========================== 提取函数 =====================================

    def _extract_from_markdown(self, md_file: Path) -> dict:
        """从 Markdown 文件中提取数据，返回 JSON 结果"""
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()

            if not content.strip():
                logger.warning(f"  文件为空: {md_file.name}")
                return {"success": False, "error": "空文件", "file_name": md_file.name}

            # 计算文件 SHA256（用于追溯和断点续传）
            file_sha256 = hashlib.sha256(content.encode('utf-8')).hexdigest()
            
            logger.info(f"读取: {md_file.name} ({len(content)} 字符)")

            prompt = self._build_prompt(content, md_file.name)
            logger.info(f"调用大模型分析...")
            result_text = self._call_llm_api(prompt)

            if not result_text:
                logger.warning(f"生成结果为空: {md_file.name}")
                return {
                    "success": False, 
                    "error": "API 返回为空", 
                    "file_name": md_file.name,
                    "sha256": file_sha256
                }

            try:
                # 提取 JSON
                if "```json" in result_text:
                    start = result_text.find("```json") + 7
                    end = result_text.find("```", start)
                    if end != -1:
                        result_text = result_text[start:end].strip()
                elif "```" in result_text:
                    start = result_text.find("```") + 3
                    end = result_text.find("```", start)
                    if end != -1:
                        result_text = result_text[start:end].strip()
                
                # 移除BOM和不可见字符
                result_text = result_text.strip().replace('\ufeff', '')

                # \u6b63\u5219 fallback\uff1a\u5982\u679c\u8fd8\u4e0d\u662f JSON\uff0c\u5c1d\u8bd5\u63d0\u53d6\u7b2c\u4e00\u4e2a { \u5230\u6700\u540e\u4e00\u4e2a }
                if not result_text.startswith('{'):
                    match = re.search(r'\{.*\}', result_text, re.DOTALL)
                    if match:
                        result_text = match.group(0).strip()

                result_json = json.loads(result_text)
                
                # 确保所有必需字段都存在
                required_fields = [
                    "doc_type", "title", "date", "device_name", "supplier",
                    "buyer", "unit_price", "quantity", "amount", 
                    "amount_type", "require", "related_docs", "summary"
                ]
                for field in required_fields:
                    if field not in result_json:
                        result_json[field] = None
                
                result_json["success"] = True
                result_json["file_name"] = md_file.name
                result_json["sha256"] = file_sha256
                result_json["source_path"] = str(md_file.absolute())
                result_json["extract_time"] = datetime.now().isoformat()
                
                return result_json

            except json.JSONDecodeError as e:
                logger.warning(f"  JSON 解析失败: {md_file.name} - {e}")
                # success="partial" 表示 API 有返回但 JSON 解析失败，仍需保存原始文本供人工检查
                return {
                    "success": "partial",
                    "parse_failed": True,
                    "file_name": md_file.name,
                    "sha256": file_sha256,
                    "source_path": str(md_file.absolute()),
                    "doc_type": "解析失败_需人工检查",
                    "title": md_file.stem,
                    "date": None,
                    "device_name": "未明确",
                    "supplier": None,
                    "buyer": None,
                    "unit_price": None,
                    "quantity": None,
                    "amount": None,
                    "amount_type": None,
                    "require": None,
                    "related_docs": None,
                    "summary": result_text[:500] if result_text else "无内容",
                    "raw_text": result_text[:1000] if result_text else "",
                    "parse_error": str(e),
                    "extract_time": datetime.now().isoformat()
                }

        except Exception as e:
            logger.error(f"  提取异常 {md_file.name}: {e}")
            return {
                "success": False, 
                "error": str(e), 
                "file_name": md_file.name,
                "extract_time": datetime.now().isoformat()
            }

    def _process_one_file(self, md_file: Path, total: int, index: int) -> tuple:
        """处理单个文件"""
        try:
            logger.info(f"[{index}/{total}] 处理: {md_file.name}")
            result = self._extract_from_markdown(md_file)
            return result, md_file
        except Exception as e:
            logger.error(f"[{index}/{total}] 处理失败 {md_file.name}: {e}")
            return {
                "success": False, 
                "error": str(e), 
                "file_name": md_file.name
            }, md_file

    # ========================== 保存结果 =====================================

    def _save_results(self, result: dict, md_file: Path) -> None:
        """保存提取结果（success=True 完全成功，success="partial" 部分成功也保存）"""
        if result.get("success") is False:
            return

        file_stem = md_file.stem

        # ===== 1. 生成丰富的自然语言描 =====
        # 构建结构化的文本描述
        parts = []
        
        # 文档类型和标题
        doc_type = result.get("doc_type", "未知文档")
        title = result.get("title", "无标题")
        parts.append(f"文档类型：{doc_type}")
        parts.append(f"标题：{title}")
        
        # 核心信息
        device = result.get("device_name")
        if device and device != "未明确":
            parts.append(f"设备/物料：{device}")
        
        supplier = result.get("supplier")
        if supplier:
            parts.append(f"供应商：{supplier}")
        
        buyer = result.get("buyer")
        if buyer:
            parts.append(f"采购方：{buyer}")
        
        # 金额信息
        amount = result.get("amount")
        if amount:
            amount_type = result.get("amount_type", "金额")
            parts.append(f"{amount_type}：{amount}")
        
        quantity = result.get("quantity")
        if quantity:
            parts.append(f"数量：{quantity}")
        
        unit_price = result.get("unit_price")
        if unit_price:
            parts.append(f"单价：{unit_price}")
        
        # 技术要求
        require = result.get("require")
        if require:
            parts.append(f"技术要求/备注：{require}")
        
        # 日期
        date = result.get("date")
        if date:
            parts.append(f"日期：{date}")
        
        # 关联文档
        related = result.get("related_docs")
        if related:
            parts.append(f"关联文档：{related}")
        
        # 摘要
        summary = result.get("summary", "")
        if summary:
            parts.append(f"\n详细摘要：{summary}")
        
        # 组合成完整的检索文本
        rich_text = "\n".join(parts)
        
        # 保存到
        txt_path = Path(self.output_folder) / f"{file_stem}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(rich_text)

        # ===== 2. 保存完整元数据到 =====
        json_path = Path(self.metadata_folder) / f"{file_stem}.json"
        # 排除辅助字段，保留干净的数据
        save_data = {
            k: v for k, v in result.items()
            if k not in ["success", "raw_text", "file_name", "sha256", "source_path", "extract_time", "parse_error", "parse_failed"]
        }
        # 追加元信息
        meta_info = {
            "source_file": result.get("file_name"),
            "source_path": result.get("source_path"),
            "file_sha256": result.get("sha256"),
            "extract_time": result.get("extract_time"),
        }
        save_data["_meta"] = meta_info
        
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        logger.info(f"已保存: {txt_path.name} | {json_path.name}")

    # ========================== 公开方法 =====================================

    def _is_already_processed(self, md_file: Path) -> bool:
        """检查文件是否已成功处理（通过 sha256 匹配）"""
        txt_path = Path(self.output_folder) / f"{md_file.stem}.txt"
        json_path = Path(self.metadata_folder) / f"{md_file.stem}.json"

        if not (txt_path.exists() and json_path.exists()):
            return False

        try:
            current_hash = hashlib.sha256(md_file.read_bytes()).hexdigest()
            with open(json_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            stored_hash = metadata.get("_meta", {}).get("file_sha256")
            return stored_hash == current_hash
        except Exception:
            return False

    def batch_extract(self, skip_existing: bool = True, file_names: list[str] | None = None) -> dict:
        """批量处理所有 Markdown 文件，返回统计信息
        file_names: 可选，仅处理指定文件名的 .md 文件
        """
        os.makedirs(self.output_folder, exist_ok=True)
        os.makedirs(self.metadata_folder, exist_ok=True)

        md_files = list(Path(self.input_folder).rglob("*.md"))
        if file_names is not None:
            md_files = [f for f in md_files if f.name in file_names]
        if not md_files:
            logger.warning(f" 在 {self.input_folder} 中没有找到 Markdown 文件")
            logger.info("请先运行 multi_source_processor.py 生成 Markdown")
            return {"total": 0, "success": 0, "skipped": 0, "failed_files": [], "parse_errors": []}

        # 断点续传：跳过已处理的文件
        skipped_files = []
        if skip_existing:
            pending_files = []
            for md_file in md_files:
                if self._is_already_processed(md_file):
                    skipped_files.append(md_file.name)
                else:
                    pending_files.append(md_file)
            if skipped_files:
                logger.info(f"  跳过已处理的 {len(skipped_files)} 个文件")
            md_files = pending_files

        logger.info("=" * 60)
        logger.info("AI 批量提取开始（智能截断版）")
        logger.info(f" 输入目录: {self.input_folder}")
        logger.info(f" 输出目录: {self.output_folder}")
        logger.info(f" 元数据目录: {self.metadata_folder}")
        logger.info(f" 模型: {self.model_name}")
        logger.info(f" 文件数量: {len(md_files)}")
        logger.info(f" 并发数: {self.max_workers}")
        logger.info(f" 请求间隔: {self.request_interval}s")
        logger.info(f" 内容上限: {self.max_content_length} 字符")
        logger.info("=" * 60)

        success = 0
        parse_errors = []
        failed_files = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._process_one_file, md_file, len(md_files), i): md_file
                for i, md_file in enumerate(md_files, 1)
            }

            for i, future in enumerate(as_completed(futures), 1):
                try:
                    result, md_file = future.result()
                except Exception as e:
                    logger.error(f"  线程执行异常: {e}")
                    failed_files.append(f"线程异常_{i}")
                    continue

                # 判断结果状态：True=完全成功, "partial"=API有返回但JSON解析失败, False=真正失败
                if result.get("success") is True:
                    # 完全成功
                    self._save_results(result, md_file)
                    doc_type = result.get("doc_type", "未知")
                    logger.info(f"{md_file.name} -> {doc_type}")
                    success += 1
                elif result.get("success") == "partial":
                    # JSON 解析失败：保存原始文本但不计入成功
                    parse_errors.append(md_file.name)
                    self._save_results(result, md_file)
                    logger.warning(f"{md_file.name}: JSON解析失败，已保存原始文本供人工检查")
                else:
                    failed_files.append(md_file.name)
                    error = result.get("error", "未知错误")
                    logger.warning(f" {md_file.name}: {error}")

        # 统计报告
        logger.info("\n" + "=" * 60)
        logger.info("提取完成统计")
        logger.info("=" * 60)
        logger.info(f"总文件数: {len(md_files)}")
        logger.info(f"成功提取: {success}")
        logger.info(f"失败/跳过: {len(md_files) - success}")
        
        if parse_errors:
            logger.warning(f"\nJSON解析错误（已保存原始文本）:")
            for f in parse_errors[:10]:
                logger.warning(f"  - {f}")
            if len(parse_errors) > 10:
                logger.warning(f"  ... 还有 {len(parse_errors) - 10} 个")

        if failed_files:
            logger.warning(f"\ 失败的文件列表:")
            for f in failed_files[:20]:
                logger.warning(f"  - {f}")
            if len(failed_files) > 20:
                logger.warning(f"  ... 还有 {len(failed_files) - 20} 个")

        logger.info(f"\n摘要输出: {os.path.abspath(self.output_folder)}")
        logger.info(f"元数据输出: {os.path.abspath(self.metadata_folder)}")
        logger.info("=" * 60)

        return {
            "total": len(md_files) + len(skipped_files),
            "success": success,
            "skipped": len(skipped_files),
            "failed_files": failed_files,
            "parse_errors": parse_errors
        }


# ========================== 独立运行入口 ==========================

def main() -> None:
    """独立运行入口"""
    extractor = AIExtraction(
        max_workers=2,
        request_interval=1.5,
        max_content_length=12000 
    )
    extractor.batch_extract()


if __name__ == "__main__":
    main()