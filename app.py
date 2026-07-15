#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MinerU 文档解析 + 智能问答系统
FastAPI + 
  1. 上传文档 → 自动解析流水线（convert → extract → vectorize）
  2. 聊天提问 → 向量检索 + AI 总结 
"""

import os
import sys
import json

import uuid
import asyncio
import shutil
import threading
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

MultiSourceProcessor = None
AIExtraction = None
Vectorizer = None
_service_import_error = None

try:
    from utils.logger import logger
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("mineru")

try:
    from service.multi_source_processor import MultiSourceProcessor as _MSP
    MultiSourceProcessor = _MSP
except Exception as e:
    _service_import_error = f"multi_source_processor: {e}"
    logger.warning(f"multi_source_processor 导入失败: {e}")

try:
    from service.ai_extraction import AIExtraction as _AIE
    AIExtraction = _AIE
except Exception as e:
    _service_import_error = _service_import_error or f"ai_extraction: {e}"
    logger.warning(f"ai_extraction 导入失败: {e}")

try:
    from service.vectorize import Vectorizer as _VEC
    Vectorizer = _VEC
except Exception as e:
    _service_import_error = _service_import_error or f"vectorize: {e}"
    logger.warning(f"vectorize 导入失败: {e}")

# RedisMemory
RedisMemory = None
try:
    from service.redis_memory import RedisMemory as _RM
    RedisMemory = _RM
except Exception as e:
    logger.warning(f"redis_memory 导入失败: {e}，多轮对话功能不可用")

# ReminderService（提醒功能）
ReminderService = None
try:
    from service.reminder import ReminderService as _RS
    ReminderService = _RS
except Exception as e:
    logger.warning(f"reminder 导入失败: {e}，提醒功能不可用")

# ========================== 配置 ==========================

INPUT_FOLDER    = os.getenv("INPUT_FOLDER",    "./folder")
MARKDOWN_OUTPUT = os.getenv("MARKDOWN_OUTPUT", "./markdown_output")
AI_TEXT_OUTPUT  = os.getenv("AI_TEXT_OUTPUT",  "./ai_text_output")
METADATA_OUTPUT = os.getenv("METADATA_OUTPUT", "./metadata_output")
MILVUS_URI      = os.getenv("MILVUS_URI",      "./milvus_purchase_history.db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "purchase_records")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# 共享 Vectorizer 实例
_shared_vectorizer = None
if Vectorizer is not None:
    try:
        _shared_vectorizer = Vectorizer(
            txt_folder=AI_TEXT_OUTPUT,
            metadata_folder=METADATA_OUTPUT,
            milvus_uri=MILVUS_URI,
            collection_name=COLLECTION_NAME,
            embedding_model=EMBEDDING_MODEL,
        )
    except Exception as e:
        logger.warning(f"共享 Vectorizer 创建失败: {e}")

# 共享 RedisMemory 实例
_redis_memory = None
if RedisMemory is not None:
    try:
        _redis_memory = RedisMemory(
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
            ttl=int(os.getenv("REDIS_TTL", "1800")),
            max_turns=int(os.getenv("REDIS_MAX_TURNS", "10")),
        )
    except Exception as e:
        logger.warning(f"RedisMemory 创建失败: {e}，多轮对话将不可用")

# 共享 ReminderService 实例
_reminder_service = None
if ReminderService is not None:
    try:
        _reminder_service = ReminderService(
            db_path=os.getenv("REMINDER_DB_PATH", "./reminders.db"),
            check_interval=int(os.getenv("REMINDER_CHECK_INTERVAL", "30")),
        )
        logger.info("提醒服务已就绪")
    except Exception as e:
        logger.warning(f"ReminderService 创建失败: {e}，提醒功能不可用")

# ========================== FastAPI 应用 ==========================

app = FastAPI(title="MinerU 文档智能问答系统", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 确保必要目录存在
for d in [INPUT_FOLDER, MARKDOWN_OUTPUT, AI_TEXT_OUTPUT, METADATA_OUTPUT]:
    os.makedirs(d, exist_ok=True)


# ========================== 上传查重 ==========================

HASH_REGISTRY_FILE = os.path.join(os.path.dirname(__file__), "hash_registry.json")
_hash_registry_lock = threading.Lock()


def _load_hash_registry() -> dict:
    """加载已上传文件的 SHA256 登记表（调用方需持有 _hash_registry_lock）"""
    if os.path.exists(HASH_REGISTRY_FILE):
        try:
            with open(HASH_REGISTRY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            logger.warning("hash_registry.json 损坏，将重建")
    return {}


def _save_hash_registry(registry: dict) -> None:
    """保存哈希登记表（调用方需持有 _hash_registry_lock）"""
    with open(HASH_REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)


def _file_sha256(content: bytes) -> str:
    """计算文件内容的 SHA256 指纹"""
    return hashlib.sha256(content).hexdigest()


@app.on_event("startup")
async def _capture_event_loop():
    """捕获事件循环引用，并预热模型"""
    global _event_loop
    _event_loop = asyncio.get_running_loop()

    # 预热 embedding 模型和 Milvus 连接
    if _shared_vectorizer:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _shared_vectorizer._load_embedder)
        await loop.run_in_executor(None, _shared_vectorizer._init_client)
        logger.info("模型预热完成，就绪")
    _event_loop = asyncio.get_running_loop()

    # 启动提醒定时检查
    if _reminder_service:
        await _reminder_service.start_checker()
        logger.info("提醒检查服务已启动")

# ========================== 任务管理 ==========================

task_queues: dict[str, asyncio.Queue] = {}
task_queues_lock = threading.Lock()
task_results: dict[str, dict] = {}
_event_loop: asyncio.AbstractEventLoop | None = None


def _push_progress(task_id: str, msg: dict):
    """向指定任务推送进度消息（线程安全）"""
    loop = _event_loop
    if loop is None:
        return
    with task_queues_lock:
        queue = task_queues.get(task_id)
    if queue is None:
        return
    loop.call_soon_threadsafe(
        lambda q=queue, m=msg: q.put_nowait(m) if not q.full() else None
    )


def run_pipeline_sync(task_id: str, file_names: list[str]):
    """同步执行流水线"""
    if not MultiSourceProcessor or not AIExtraction or not Vectorizer:
        _push_progress(task_id, {
            "step": "error", "status": "error",
            "message": f"服务依赖未就绪: {_service_import_error}"
        })
        _push_progress(task_id, {"type": "complete"})
        return

    total_docs = 0

    try:
        _push_progress(task_id, {
            "step": "start", "status": "running",
            "message": f"开始处理 {len(file_names)} 个文件..."
        })

        # === 步骤 1: 文档转换 ===
        _push_progress(task_id, {
            "step": "convert", "status": "running",
            "message": "正在将文档转为 Markdown...",
            "progress": 0
        })

        processor = MultiSourceProcessor(
            input_folder=INPUT_FOLDER,
            output_folder=MARKDOWN_OUTPUT,
        )
        result_convert = processor.process_folder(file_names=file_names)

        # 推导后续步骤的文件名
        md_names = [Path(f).stem + ".md" for f in file_names]
        txt_names = [Path(f).stem + ".txt" for f in file_names]

        _push_progress(task_id, {
            "step": "convert", "status": "done",
            "message": f"转换完成：成功 {result_convert.get('success', 0)}/{result_convert.get('total', 0)} 个文件",
            "result": result_convert
        })

        if result_convert.get("success", 0) == 0:
            _push_progress(task_id, {
                "step": "error", "status": "error",
                "message": "没有成功转换任何文档，流水线终止"
            })
            _push_progress(task_id, {"type": "complete"})
            return

        # === 步骤 2: AI 提取 ===
        _push_progress(task_id, {
            "step": "extract", "status": "running",
            "message": "正在用 AI 提取文档关键信息...",
            "progress": 0
        })

        extractor = AIExtraction(
            input_folder=MARKDOWN_OUTPUT,
            output_folder=AI_TEXT_OUTPUT,
            metadata_folder=METADATA_OUTPUT,
            max_workers=2,
            request_interval=1.5,
        )
        result_extract = extractor.batch_extract(file_names=md_names)

        _push_progress(task_id, {
            "step": "extract", "status": "done",
            "message": f"AI 提取完成：成功 {result_extract.get('success', 0)}/{result_extract.get('total', 0)} 个文件",
            "result": result_extract
        })

        if result_extract.get("success", 0) == 0:
            _push_progress(task_id, {
                "step": "error", "status": "error",
                "message": "没有成功提取任何文本，流水线终止"
            })
            _push_progress(task_id, {"type": "complete"})
            return

        # === 步骤 3: 向量化入库 ===
        _push_progress(task_id, {
            "step": "vectorize", "status": "running",
            "message": "正在生成向量索引...",
            "progress": 0
        })

        vectorizer = Vectorizer(
            txt_folder=AI_TEXT_OUTPUT,
            metadata_folder=METADATA_OUTPUT,
            milvus_uri=MILVUS_URI,
            collection_name=COLLECTION_NAME,
            embedding_model=EMBEDDING_MODEL,
        )
        result_vectorize = vectorizer.vectorize_and_store(file_names=txt_names)

        _push_progress(task_id, {
            "step": "vectorize", "status": "done",
            "message": f"入库完成：新增 {result_vectorize.get('new_added', 0)} 条，共 {result_vectorize.get('success', 0)} 条",
            "result": result_vectorize
        })

        # 全部完成
        total_docs = result_vectorize.get("success", 0)
        task_results[task_id] = {
            "status": "success",
            "convert": result_convert,
            "extract": result_extract,
            "vectorize": result_vectorize,
        }

        _push_progress(task_id, {
            "step": "complete", "status": "done",
            "message": "全部处理完成！现在可以开始提问了。",
            "total_docs": total_docs
        })

    except Exception as e:
        logger.error(f"流水线执行异常: {e}", exc_info=True)
        _push_progress(task_id, {
            "step": "error", "status": "error",
            "message": f"处理异常: {str(e)}"
        })

    finally:
        _push_progress(task_id, {"type": "complete", "total_docs": total_docs})


# ========================== API 端点 ==========================

@app.get("/", response_class=HTMLResponse)
async def index():
    """返回前端页面"""
    html_path = Path(__file__).parent / "front_end" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/api/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    """上传文件并启动处理流水线（自动跳过重复文件）"""
    if not files:
        return JSONResponse({"error": "请选择文件"}, status_code=400)

    max_size = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50")) * 1024 * 1024

    # 先读取所有文件内容到内存（在锁外完成，避免阻塞其他请求的 I/O）
    file_contents = []
    for f in files:
        if not f.filename:
            continue
        content = await f.read()
        if len(content) > max_size:
            logger.warning(f"文件过大，跳过: {f.filename} ({len(content) / 1024 / 1024:.1f}MB)")
            continue
        file_contents.append((f.filename, content))

    saved_files = []
    duplicate_files = []

    # 持有锁完成读-改-写，避免并发竞态
    with _hash_registry_lock:
        registry = _load_hash_registry()

        for filename, content in file_contents:
            file_hash = _file_sha256(content)
            if file_hash in registry:
                duplicate_files.append({
                    "filename": filename,
                    "first_upload": registry[file_hash]["filename"],
                    "upload_time": registry[file_hash]["upload_time"],
                })
                logger.info(f"重复文件，跳过: {filename} → 首次上传为 {registry[file_hash]['filename']}")
                continue

            # 处理重名：添加时间戳
            dest = Path(INPUT_FOLDER) / filename
            if dest.exists():
                stem, suffix = os.path.splitext(filename)
                dest = Path(INPUT_FOLDER) / f"{stem}_{datetime.now().strftime('%H%M%S')}{suffix}"

            try:
                with open(dest, "wb") as buffer:
                    buffer.write(content)
                saved_files.append(dest.name)
                # 登记 SHA256 指纹
                registry[file_hash] = {
                    "filename": dest.name,
                    "original_name": filename,
                    "upload_time": datetime.now().isoformat(),
                    "size": len(content),
                }
                logger.info(f"文件已保存: {dest.name}")
            except Exception as e:
                logger.error(f"保存文件失败 {filename}: {e}")

        _save_hash_registry(registry)

    if not saved_files and not duplicate_files:
        return JSONResponse({"error": "文件保存失败"}, status_code=500)

    # 全是重复文件，不启动流水线
    if not saved_files:
        return {
            "all_duplicates": True,
            "duplicates": duplicate_files,
            "message": f"所有 {len(duplicate_files)} 个文件均已上传过，无需重复处理。",
        }

    # 创建任务（只处理新文件）
    task_id = str(uuid.uuid4())[:8]
    with task_queues_lock:
        task_queues[task_id] = asyncio.Queue(maxsize=100)

    # 在后台线程中运行流水线
    t = threading.Thread(target=run_pipeline_sync, args=(task_id, saved_files), daemon=True)
    t.start()

    return {
        "task_id": task_id,
        "message": f"已接收 {len(saved_files)} 个新文件"
                   + (f"，跳过 {len(duplicate_files)} 个重复文件" if duplicate_files else ""),
        "files": saved_files,
        "duplicates": duplicate_files if duplicate_files else None,
    }


@app.get("/api/progress/{task_id}")
async def stream_progress(task_id: str):
    """SSE 端点：推送流水线处理进度"""
    with task_queues_lock:
        if task_id not in task_queues:
            return JSONResponse({"error": "任务不存在"}, status_code=404)
        queue = task_queues[task_id]

    async def event_generator():
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=600)
                    yield f"data: {json.dumps(msg, ensure_ascii=False)}\n\n"
                    if msg.get("type") == "complete":
                        break
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({'step': 'timeout', 'message': '处理超时'}, ensure_ascii=False)}\n\n"
                    break
        except asyncio.CancelledError:
            # 客户端断连，确保清理
            pass
        finally:
            # 清理（线程安全）
            with task_queues_lock:
                task_queues.pop(task_id, None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.post("/api/chat")
async def chat(request: Request):
    """用户提问 → 向量检索 + 流式 AI 总结 (SSE) —— 支持多轮对话"""
    try:
        body = await request.json()
        query = body.get("query", "").strip()
        session_id = body.get("session_id", "").strip()
    except Exception:
        return JSONResponse({"error": "请求格式错误"}, status_code=400)

    if not query:
        return JSONResponse({"error": "请输入问题"}, status_code=400)

    if not Vectorizer or not _shared_vectorizer:
        return JSONResponse({"error": "向量检索服务未就绪"}, status_code=400)

    if not os.path.exists(MILVUS_URI):
        return JSONResponse({"error": "数据库尚未初始化，请先上传文档。"}, status_code=400)

    # 获取对话历史
    history = None
    if _redis_memory and session_id:
        history = _redis_memory.get_messages_for_llm(session_id)
        if history:
            logger.info(f"会话 {session_id}: 加载 {len(history)} 条历史消息")

    # 先保存用户问题到历史
    if _redis_memory and session_id:
        _redis_memory.add_message(session_id, "user", query)

    async def event_generator():
        full_answer = ""
        try:
            top_k = int(os.getenv("SEARCH_TOP_K", "4"))
            # 1. 向量检索（线程池执行，避免阻塞事件循环）
            loop = asyncio.get_running_loop()
            results = await loop.run_in_executor(
                None, lambda: _shared_vectorizer.search(query, top_k=top_k)
            )

            # 2. 先发送来源信息
            sources = []
            for r in (results or [])[:5]:
                sources.append({
                    "source": r.get("source", ""),
                    "doc_type": r.get("doc_type", ""),
                    "device_name": r.get("device_name", ""),
                    "title": r.get("title", ""),
                    "similarity": round(r.get("similarity", 0), 4),
                })
            yield f"data: {json.dumps({'type': 'sources', 'data': sources}, ensure_ascii=False)}\n\n"

            if not results:
                full_answer = "未找到相关结果。"
                yield f"data: {json.dumps({'type': 'chunk', 'content': full_answer}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"
                return

            # 3. 流式 LLM 总结（传入对话历史）
            async for chunk in _shared_vectorizer.search_and_summarize_stream(
                query, top_k=4, history=history
            ):
                full_answer += chunk
                yield f"data: {json.dumps({'type': 'chunk', 'content': chunk}, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"

        except Exception as e:
            logger.error(f"检索异常: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"

        finally:
            # 保存助手回答到历史
            if _redis_memory and session_id and full_answer:
                _redis_memory.add_message(session_id, "assistant", full_answer)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.post("/api/list")
async def list_products(request: Request):
    """清单模式：搜公司名 / 产品名 → 返回结构化产品列表（不调用 LLM）"""
    try:
        body = await request.json()
        query = body.get("query", "").strip()
        top_k = body.get("top_k", 30)
    except Exception:
        return JSONResponse({"error": "请求格式错误"}, status_code=400)

    if not query:
        return JSONResponse({"error": "请输入查询内容"}, status_code=400)

    if not Vectorizer or not _shared_vectorizer:
        return JSONResponse({"error": "向量检索服务未就绪"}, status_code=400)

    if not os.path.exists(MILVUS_URI):
        return JSONResponse({"error": "数据库尚未初始化，请先上传文档。"}, status_code=400)

    try:
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(
            None, lambda: _shared_vectorizer.list_by_query(query, top_k=max(top_k, 50))
        )
    except Exception as e:
        logger.error(f"清单检索异常: {e}", exc_info=True)
        return JSONResponse({"error": str(e)}, status_code=500)

    # 构建简洁的结构化返回
    items = []
    for r in results:
        amount = r.get("amount")
        amount_str = f"{amount:.2f}" if isinstance(amount, (int, float)) and amount > 0 else ""
        items.append({
            "source": r.get("source", ""),
            "doc_type": r.get("doc_type", ""),
            "device_name": r.get("device_name", ""),
            "title": r.get("title", ""),
            "supplier": r.get("supplier", "") or r.get("counterparty", ""),
            "buyer": r.get("buyer", "") or r.get("our_role", ""),
            "amount": amount_str,
            "amount_type": r.get("amount_type", ""),
            "date": r.get("date", ""),
            "require": r.get("require", ""),
            "similarity": round(r.get("similarity", 0), 4),
            "keyword_score": round(r.get("keyword_score", 0), 4),
            "final_score": round(r.get("final_score", 0), 4),
        })

    return {
        "query": query,
        "total": len(items),
        "results": items,
    }


@app.get("/api/status")
async def get_status():
    """获取系统状态"""
    db_exists = os.path.exists(MILVUS_URI)
    doc_count = 0

    if db_exists and _shared_vectorizer:
        try:
            client = _shared_vectorizer._init_client()
            if client.has_collection(COLLECTION_NAME):
                stats = client.get_collection_stats(collection_name=COLLECTION_NAME)
                doc_count = stats.get("row_count", 0)
        except Exception as e:
            logger.debug(f"获取数据库状态失败: {e}")

    folder_count = len(list(Path(INPUT_FOLDER).glob("*"))) if os.path.exists(INPUT_FOLDER) else 0
    md_count = len(list(Path(MARKDOWN_OUTPUT).glob("*.md"))) if os.path.exists(MARKDOWN_OUTPUT) else 0

    return {
        "db_exists": db_exists,
        "doc_count": doc_count,
        "uploaded_files": folder_count,
        "processed_md": md_count,
    }


# ========================== 提醒 API ==========================

def _validate_remind_time(remind_time: str) -> Optional[str]:
    """校验提醒时间格式且不能是过去，返回错误信息或 None"""
    try:
        remind_dt = datetime.strptime(remind_time, "%Y-%m-%d %H:%M:%S")
        if remind_dt <= datetime.now():
            return "提醒时间不能是过去"
    except ValueError:
        return "时间格式错误，请使用 YYYY-MM-DD HH:MM:SS"
    return None


@app.post("/api/reminders")
async def create_reminder(request: Request):
    """创建提醒"""
    if not _reminder_service:
        return JSONResponse({"error": "提醒服务未就绪"}, status_code=503)

    try:
        body = await request.json()
        title = body.get("title", "").strip()
        content = body.get("content", "").strip()
        remind_time = body.get("remind_time", "").strip()
        wechat_contact = body.get("wechat_contact", "").strip()
    except Exception:
        return JSONResponse({"error": "请求格式错误"}, status_code=400)

    if not title:
        return JSONResponse({"error": "请输入提醒标题"}, status_code=400)
    if not remind_time:
        return JSONResponse({"error": "请选择提醒时间"}, status_code=400)

    time_err = _validate_remind_time(remind_time)
    if time_err:
        return JSONResponse({"error": time_err}, status_code=400)

    try:
        reminder = _reminder_service.create_reminder(title, content, remind_time, wechat_contact)
        return JSONResponse(reminder, status_code=201)
    except Exception as e:
        logger.error(f"创建提醒失败: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/reminders")
async def list_reminders(status: Optional[str] = None):
    """获取提醒列表"""
    if not _reminder_service:
        return JSONResponse({"error": "提醒服务未就绪"}, status_code=503)

    try:
        result = _reminder_service.list_reminders(status)
        return result
    except Exception as e:
        logger.error(f"获取提醒列表失败: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.put("/api/reminders/{reminder_id}")
async def update_reminder(reminder_id: str, request: Request):
    """更新提醒"""
    if not _reminder_service:
        return JSONResponse({"error": "提醒服务未就绪"}, status_code=503)

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "请求格式错误"}, status_code=400)

    # 校验提醒时间
    remind_time = body.get("remind_time", "").strip()
    if remind_time:
        time_err = _validate_remind_time(remind_time)
        if time_err:
            return JSONResponse({"error": time_err}, status_code=400)

    updated = _reminder_service.update_reminder(reminder_id, **body)
    if not updated:
        return JSONResponse({"error": "提醒不存在"}, status_code=404)
    return updated


@app.delete("/api/reminders/{reminder_id}")
async def delete_reminder(reminder_id: str):
    """删除提醒"""
    if not _reminder_service:
        return JSONResponse({"error": "提醒服务未就绪"}, status_code=503)

    deleted = _reminder_service.delete_reminder(reminder_id)
    if not deleted:
        return JSONResponse({"error": "提醒不存在"}, status_code=404)
    return {"ok": True}


@app.post("/api/wechat/send")
async def send_wechat_now(request: Request):
    """即时发送微信消息（不依赖提醒，直接发送）"""
    if not _reminder_service:
        return JSONResponse({"error": "提醒服务未就绪"}, status_code=503)

    try:
        body = await request.json()
        contact = body.get("contact", "").strip()
        message = body.get("message", "").strip()
    except Exception:
        return JSONResponse({"error": "请求格式错误"}, status_code=400)

    if not contact:
        return JSONResponse({"error": "请输入微信联系人"}, status_code=400)
    if not message:
        return JSONResponse({"error": "请输入消息内容"}, status_code=400)

    # 在线程池中执行，避免阻塞事件循环
    import asyncio as _asyncio
    try:
        loop = _asyncio.get_running_loop()
        success = await loop.run_in_executor(
            None, _reminder_service.send_wechat_message, contact, message
        )
    except Exception as e:
        logger.error(f"微信发送异常: {e}", exc_info=True)
        return JSONResponse({"error": f"发送异常: {str(e)}"}, status_code=500)

    if success:
        return {"ok": True, "contact": contact, "message": "发送成功"}
    else:
        return JSONResponse(
            {"error": "发送失败，请确认：1) 微信已登录且窗口可见  2) 联系人名称正确  3) Windows Python 已安装 uiautomation"},
            status_code=500
        )


# ========================== 启动入口 ==========================

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8001"))
    logger.info(f"MinerU 文档智能问答系统启动: http://{host}:{port}")
    uvicorn.run("app:app", host=host, port=port, reload=False, log_level="info")
