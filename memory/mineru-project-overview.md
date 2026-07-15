---
name: mineru-project-overview
description: Overview of the MinerU document intelligent Q&A system project
metadata:
  type: project
---

# MinerU 文档智能问答系统

A local-first document processing and intelligent Q&A system built with FastAPI + Ollama + Milvus.

## Tech Stack
- **Backend**: FastAPI (Python 3.11+), runs on port 8001
- **LLM**: Ollama with qwen2.5:7b (local, no cloud API)
- **Embedding**: BGE-M3 (sentence-transformers)
- **Vector DB**: Milvus Lite (local file-based)
- **Session Memory**: Redis (with in-memory fallback)
- **Document Parsing**: MinerU v3.3.1 (PDF/DOCX/XLSX/PPTX → Markdown)
- **Frontend**: Single HTML page (front_end/index.html)
- **Deployment**: Docker Compose (app + ollama + redis)
- **Notifications**: Windows Toast + WeChat (via uiautomation)
- **Logging**: colorlog + file-based logs

## Key Services (service/)
- `multi_source_processor.py` — Multi-format document → Markdown conversion
- `ai_extraction.py` — Markdown → AI metadata extraction
- `vectorize.py` — Vectorization + Milvus storage + RAG search + LLM summarization
- `reminder.py` / `reminder_db.py` — Reminder service with SQLite backend
- `redis_memory.py` — Multi-turn conversation memory

## Key API Endpoints
- `POST /api/upload` — Upload document, trigger processing pipeline
- `GET /api/progress/{task_id}` — SSE progress streaming
- `POST /api/chat` — Streaming RAG Q&A
- `POST /api/list` — Batch listing mode
- `GET/POST /api/reminders` — CRUD for reminders
- `POST /api/wechat/send` — Send WeChat message

## Configuration
- Environment variables in `.env`, docker-compose.yml for containers
- Key config: MODEL_NAME, BASE_URL, MILVUS_URI, REDIS_URL, EMBEDDING_MODEL

## Git History (recent)
- vector_knowledge_assistant → wechat_sender series → 前后端分离

**Why:** This is the user's primary project. Understanding its architecture is essential for any development work.
**How to apply:** When modifying code, follow the existing service-layer pattern, use the logger from utils/logger.py, and maintain Docker compatibility.