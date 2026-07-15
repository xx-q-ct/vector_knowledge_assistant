#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多源文档统一处理器 - 递归遍历子文件夹版本
将 PDF / DOCX / XLSX / PPTX 统一转换为 Markdown 格式
支持遍历所有子文件夹
"""
import os
import sys
import subprocess
import zipfile
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd
from docx import Document
from pptx import Presentation

# python-magic
try:
    import magic
    _magic_available = True
except ImportError:
    _magic_available = False
    magic = None
try:
    _ = pd.DataFrame({"a": [1]}).to_markdown(index=False)
    _tabulate_available = True
except (ImportError, AttributeError):
    _tabulate_available = False

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.logger import logger

# ==========================配置==========================
DEFAULT_INPUT_FOLDER = "./folder"
DEFAULT_OUTPUT_FOLDER = "./markdown_output"
KEEP_STRUCTURE = True


# ==========================魔数检测==========================

def detect_file_type(file_path: Path) -> str:
    """使用魔数检测文件真实类型（magic 不可用时降级为后缀名检测）"""
    if _magic_available:
        try:
            mime = magic.from_file(str(file_path), mime=True)
            logger.debug(f"  MIME 检测: {file_path.name} → {mime}")

            mime_map = {
                'application/pdf': 'pdf',
                'application/msword': 'doc',
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
                'application/vnd.ms-excel': 'xls',
                'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'xlsx',
                'application/vnd.ms-powerpoint': 'ppt',
                'application/vnd.openxmlformats-officedocument.presentationml.presentation': 'pptx',
                'text/plain': 'txt',
            }

            if mime in mime_map:
                return mime_map[mime]

            if mime == 'application/zip':
                return detect_office_type_from_zip(file_path)

        except Exception as e:
            logger.warning(f"魔数检测失败 {file_path.name}: {e}，使用后缀名")

    # 后缀名 fallback
    suffix = file_path.suffix.lower()
    suffix_map = {
        '.pdf': 'pdf', '.doc': 'doc', '.docx': 'docx',
        '.xls': 'xls', '.xlsx': 'xlsx',
        '.ppt': 'ppt', '.pptx': 'pptx',
        '.txt': 'txt', '.md': 'md',
    }
    return suffix_map.get(suffix, 'unknown')


def detect_office_type_from_zip(file_path: Path) -> str:
    """从 ZIP 文件中解析 Office 文档类型"""
    try:
        with zipfile.ZipFile(file_path, 'r') as zf:
            file_list = zf.namelist()
            
            if 'word/document.xml' in file_list:
                return 'docx'
            if 'xl/workbook.xml' in file_list:
                return 'xlsx'
            if 'ppt/presentation.xml' in file_list:
                return 'pptx'
            
            if '[Content_Types].xml' in file_list:
                with zf.open('[Content_Types].xml') as f:
                    content = f.read().decode('utf-8')
                    if 'word' in content:
                        return 'docx'
                    elif 'xl' in content:
                        return 'xlsx'
                    elif 'ppt' in content:
                        return 'pptx'
            
            return 'zip_unknown'
    except Exception as e:
        logger.warning(f"解析 ZIP 失败 {file_path.name}: {e}")
        return 'unknown'

# ==========================各格式处理器==========================

def process_pdf(file_path: Path, output_folder: str, relative_path: Optional[Path] = None,
                pdf_timeout: int | None = None) -> bool:
    """使用 MinerU 处理 PDF，保留 Markdown 到根目录"""
    if pdf_timeout is None:
        pdf_timeout = int(os.getenv("PDF_TIMEOUT", "600"))
    output_path = Path(output_folder)
    if relative_path:
        target_folder = output_path / relative_path
    else:
        target_folder = output_path

    os.makedirs(target_folder, exist_ok=True)

    # device 从环境变量读取，默认 cpu
    device = os.getenv("MINERU_DEVICE", "cpu")

    cmd = [
        "mineru",
        "-p", str(file_path),
        "-o", str(target_folder),
        "--backend", "pipeline",
        "--device", device
    ]

    try:
        logger.info(f"PDF -> MinerU: {file_path.name} (device={device}, timeout={pdf_timeout}s)")
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=pdf_timeout)

        # 递归搜索所有 .md 文件，移到目标目录
        md_files = list(target_folder.rglob("*.md"))
        for md_file in md_files:
            if md_file.parent != target_folder:
                target = target_folder / md_file.name
                if target.exists():
                    target = target_folder / f"{md_file.parent.name}_{md_file.name}"
                shutil.move(str(md_file), str(target))
                logger.info(f"  已移动到: {target.name}")

        # 清理：先收集再删除，避免迭代中修改目录
        dirs_to_remove = []
        files_to_remove = []

        for item in target_folder.iterdir():
            if item.is_dir():
                md_remaining = list(item.rglob("*.md"))
                if not md_remaining:
                    dirs_to_remove.append(item)
            elif item.suffix == '.json':
                # 只删除 mineru 生成的 JSON
                files_to_remove.append(item)

        for d in dirs_to_remove:
            shutil.rmtree(d)
            logger.info(f"  已删除空文件夹: {d.name}")

        for f in files_to_remove:
            f.unlink()
            logger.info(f"  已删除: {f.name}")

        logger.info(f"PDF 处理完成: {file_path.name}")
        return True

    except subprocess.TimeoutExpired:
        logger.error(f"PDF 处理超时 {file_path.name}（>{pdf_timeout}s），已跳过")
        return False
    except subprocess.CalledProcessError as e:
        logger.error(f"PDF 处理失败 {file_path.name}: {e.stderr}")
        return False
    except Exception as e:
        logger.error(f"PDF 处理异常 {file_path.name}: {e}")
        return False


def process_docx(file_path: Path, output_folder: str, relative_path: Optional[Path] = None) -> bool:
    """处理 DOCX 文件"""
    try:
        logger.info(f"DOCX -> Markdown: {file_path.name}")
        
        output_path = Path(output_folder)
        if relative_path:
            target_folder = output_path / relative_path
        else:
            target_folder = output_path
        os.makedirs(target_folder, exist_ok=True)
        
        doc = Document(file_path)
        content_parts = []
        
        for para in doc.paragraphs:
            if para.text.strip():
                content_parts.append(para.text)
        
        for table in doc.tables:
            if table.rows:
                rows = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    rows.append("| " + " | ".join(cells) + " |")
                if rows:
                    content_parts.append("\n".join(rows))
        
        output_file = target_folder / f"{file_path.stem}.md"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"# {file_path.stem}\n\n")
            f.write("\n\n".join(content_parts))
        
        logger.info(f"DOCX 处理完成: {output_file.name}")
        return True
        
    except Exception as e:
        logger.error(f"DOCX 处理失败 {file_path.name}: {e}")
        return False


def _df_to_markdown(df: "pd.DataFrame") -> str:
    """将 DataFrame 转为 Markdown 表格"""
    if _tabulate_available:
        return df.to_markdown(index=False)

    # 手动构建 Markdown 表格
    df = df.fillna("")
    rows = [list(df.columns)] + df.values.tolist()
    md_rows = []
    for i, row in enumerate(rows):
        md_rows.append("| " + " | ".join(str(c) for c in row) + " |")
        if i == 0:
            md_rows.append("| " + " | ".join("---" for _ in row) + " |")
    return "\n".join(md_rows)


def process_xlsx(file_path: Path, output_folder: str, relative_path: Optional[Path] = None) -> bool:
    """处理 XLSX 文件 → Markdown"""
    try:
        logger.info(f"XLSX -> Markdown: {file_path.name}")

        output_path = Path(output_folder)
        if relative_path:
            target_folder = output_path / relative_path
        else:
            target_folder = output_path
        os.makedirs(target_folder, exist_ok=True)

        dfs = pd.read_excel(file_path, sheet_name=None, header=None)
        md_parts = [f"# {file_path.stem}"]

        for sheet_name, df in dfs.items():
            md_parts.append(f"## {sheet_name}")
            df = df.dropna(how='all').dropna(axis=1, how='all')
            if not df.empty:
                md_parts.append(_df_to_markdown(df))
            else:
                md_parts.append("*（空表格）*")

        output_file = target_folder / f"{file_path.stem}.md"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n\n".join(md_parts))

        logger.info(f"XLSX 处理完成: {output_file.name}")
        return True

    except Exception as e:
        logger.error(f"XLSX 处理失败 {file_path.name}: {e}")
        return False


def process_pptx(file_path: Path, output_folder: str, relative_path: Optional[Path] = None) -> bool:
    """处理 PPTX 文件"""
    try:
        logger.info(f"PPTX -> Markdown: {file_path.name}")
        
        output_path = Path(output_folder)
        if relative_path:
            target_folder = output_path / relative_path
        else:
            target_folder = output_path
        os.makedirs(target_folder, exist_ok=True)
        
        prs = Presentation(file_path)
        content_parts = [f"# {file_path.stem}"]
        
        for i, slide in enumerate(prs.slides, 1):
            slide_texts = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_texts.append(shape.text.strip())
            
            if slide_texts:
                content_parts.append(f"## 第 {i} 页")
                content_parts.append("\n".join(slide_texts))
        
        output_file = target_folder / f"{file_path.stem}.md"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n\n".join(content_parts))
        
        logger.info(f"PPTX 处理完成: {output_file.name}")
        return True
        
    except Exception as e:
        logger.error(f"PPTX 处理失败 {file_path.name}: {e}")
        return False


def process_txt(file_path: Path, output_folder: str, relative_path: Optional[Path] = None) -> bool:
    """处理纯文本文件"""
    try:
        logger.info(f"TXT -> Markdown: {file_path.name}")

        output_path = Path(output_folder)
        if relative_path:
            target_folder = output_path / relative_path
        else:
            target_folder = output_path
        os.makedirs(target_folder, exist_ok=True)

        # 多编码尝试
        content = None
        for encoding in ['utf-8', 'gbk', 'gb2312', 'gb18030', 'latin-1']:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if content is None:
            logger.error(f"无法识别编码: {file_path.name}")
            return False
        
        output_file = target_folder / f"{file_path.stem}.md"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"# {file_path.stem}\n\n")
            f.write(content)
        
        logger.info(f"TXT 处理完成: {output_file.name}")
        return True
        
    except Exception as e:
        logger.error(f"TXT 处理失败 {file_path.name}: {e}")
        return False


# ==========================旧格式 Office 兼容 ==========================

def process_doc(file_path: Path, output_folder: str, relative_path: Optional[Path] = None) -> bool:
    """处理旧格式 .doc 文件 —— 尝试用 docx 处理器"""
    logger.warning(f"  旧格式 .doc 支持有限，尝试按 DOCX 处理: {file_path.name}")
    return process_docx(file_path, output_folder, relative_path)


def process_xls(file_path: Path, output_folder: str, relative_path: Optional[Path] = None) -> bool:
    """处理旧格式 .xls 文件 —— 用 pandas 读取"""
    try:
        logger.warning(f"  旧格式 .xls，尝试用 pandas 读取: {file_path.name}")
        output_path = Path(output_folder)
        target_folder = output_path / relative_path if relative_path else output_path
        os.makedirs(target_folder, exist_ok=True)

        dfs = pd.read_excel(file_path, sheet_name=None, header=None)
        md_parts = [f"# {file_path.stem}"]
        for sheet_name, df in dfs.items():
            md_parts.append(f"## {sheet_name}")
            df = df.dropna(how='all').dropna(axis=1, how='all')
            if not df.empty:
                md_parts.append(_df_to_markdown(df))
            else:
                md_parts.append("*（空表格）*")

        output_file = target_folder / f"{file_path.stem}.md"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n\n".join(md_parts))

        logger.info(f"XLS 处理完成: {output_file.name}")
        return True
    except Exception as e:
        logger.error(f"XLS 处理失败 {file_path.name}: {e}")
        return False


def process_ppt(file_path: Path, output_folder: str, relative_path: Optional[Path] = None) -> bool:
    """处理旧格式 .ppt 文件 —— 尝试用 pptx 处理器"""
    logger.warning(f"  旧格式 .ppt 支持有限，尝试按 PPTX 处理: {file_path.name}")
    return process_pptx(file_path, output_folder, relative_path)


# ==========================处理器类==========================

class MultiSourceProcessor:
    """多源文档统一处理器 - 递归遍历子文件夹版本"""

    def __init__(self, input_folder: str = DEFAULT_INPUT_FOLDER, output_folder: str = DEFAULT_OUTPUT_FOLDER) -> None:
        self.input_folder = input_folder
        self.output_folder = output_folder

    def get_relative_path(self, file_path: Path, input_path: Path) -> Path:
        """获取文件相对于输入目录的路径"""
        return file_path.parent.relative_to(input_path) if file_path.parent != input_path else Path(".")

    def process_folder(self, file_names: list[str] | None = None) -> dict[str, int | list[str]]:
        """
        递归遍历并批量处理文件夹中的所有文档
        file_names: 可选，仅处理指定文件名的文件
        返回: {"total": int, "success": int, "failed": int, "failed_files": list}
        """
        os.makedirs(self.output_folder, exist_ok=True)

        handlers = {
            'pdf': process_pdf,
            'doc': process_doc,
            'docx': process_docx,
            'xls': process_xls,
            'xlsx': process_xlsx,
            'ppt': process_ppt,
            'pptx': process_pptx,
            'txt': process_txt,
        }

        input_path = Path(self.input_folder)
        if not input_path.exists():
            logger.error(f"输入目录不存在: {self.input_folder}")
            return {"total": 0, "success": 0, "failed": 0, "failed_files": []}

        # 递归遍历所有子文件夹
        all_files = []
        for file_path in input_path.rglob('*'):
            if file_path.is_file() and not file_path.name.startswith('.'):
                # 如果指定了 file_names，仅处理列表中的文件
                if file_names is not None and file_path.name not in file_names:
                    continue
                all_files.append(file_path)
        
        if not all_files:
            logger.warning(f"在 {self.input_folder} 中没有找到任何文件")
            return {"total": 0, "success": 0, "failed": 0, "failed_files": []}
        
        logger.info("=" * 60)
        logger.info("多源文档统一处理开始（递归遍历子文件夹）")
        logger.info(f"输入目录: {self.input_folder}")
        logger.info(f"输出目录: {self.output_folder}")
        logger.info(f"文件数量: {len(all_files)}")
        logger.info("=" * 60)
        
        total = 0
        success = 0
        failed_files = []
        
        for file_path in all_files:
            total += 1
            logger.info(f"\n[{total}/{len(all_files)}] 检测: {file_path}")
            
            # 计算相对路径
            relative_path = self.get_relative_path(file_path, input_path)
            
            # 检查是否已转换
            md_path = Path(self.output_folder) / relative_path / f"{file_path.stem}.md"
            if md_path.exists():
                src_mtime = file_path.stat().st_mtime
                md_mtime = md_path.stat().st_mtime
                if md_mtime >= src_mtime:
                    logger.info(f"跳过已转换: {file_path.name} -> {md_path}")
                    success += 1
                    continue
                else:
                    logger.info(f"  源文件已更新，重新转换: {file_path.name}")
            
            file_type = detect_file_type(file_path)
            logger.info(f"  识别类型: {file_type} | 相对路径: {relative_path}")
            
            if file_type in handlers:
                try:
                    if handlers[file_type](file_path, self.output_folder, relative_path):
                        success += 1
                        logger.info(f"处理成功: {file_path.name}")
                    else:
                        logger.warning(f"处理失败: {file_path.name}")
                        failed_files.append(str(file_path))
                except Exception as e:
                    logger.error(f"处理异常 {file_path.name}: {e}")
                    failed_files.append(str(file_path))
            else:
                logger.warning(f"不支持的类型: {file_path.name} ({file_type})")
                failed_files.append(str(file_path))
        
        logger.info("\n" + "=" * 60)
        logger.info("处理完成统计")
        logger.info("=" * 60)
        logger.info(f"总文件数: {total}")
        logger.info(f"成功处理: {success}")
        logger.info(f"失败/跳过: {total - success}")
        
        if failed_files:
            logger.warning(f"\n失败文件列表:")
            for f in failed_files[:20]:  
                logger.warning(f"  - {f}")
            if len(failed_files) > 20:
                logger.warning(f"  ... 还有 {len(failed_files) - 20} 个")
        
        logger.info(f"\n输出目录: {os.path.abspath(self.output_folder)}")
        logger.info("=" * 60)
        
        return {"total": total, "success": success, "failed": total - success, "failed_files": failed_files}


# ==========================独立运行入口==========================

def main() -> None:
    """独立运行入口"""
    # 检查输入目录是否存在
    if not os.path.exists(DEFAULT_INPUT_FOLDER):
        print(f"输入目录不存在: {DEFAULT_INPUT_FOLDER}")
        print("请修改 DEFAULT_INPUT_FOLDER 为正确的路径")
        return
    
    processor = MultiSourceProcessor()
    processor.process_folder()


if __name__ == "__main__":
    main()