# 📄 MinerU 文档智能问答系统

基于 MinerU + Ollama + Milvus 的智能文档处理与问答系统，支持文档自动解析、向量化检索、AI 问答、定时提醒和微信通知。

---

## ✨ 功能特性

- 📂 **多源文档解析**：支持 PDF / DOCX / XLSX / PPTX → Markdown 自动转换
- 🤖 **AI 智能提取**：调用 Ollama 大模型自动识别文档类型，提取元数据
- 🧠 **向量化检索**：BGE-M3 Embedding + Milvus Lite，支持语义搜索 + 关键词混合检索
- 💬 **智能问答**：自然语言提问，RAG 检索增强生成，流式输出，支持多轮对话
- 📋 **清单模式**：搜公司/产品名 → 批量列出结构化结果
- ⏰ **定时提醒**：24h / 1h / 准时 三级通知（Windows Toast + 微信推送）
- 🐳 **Docker 部署**：docker-compose 一键启动（app + ollama + redis）
- 🔒 **完全本地化**：所有 AI 推理和数据处理均在本地，无需联网 API

---

## 🏗️ 架构

```
┌──────────────────────────────────────────────────┐
│                    FastAPI (:8001)                 │
│                                                    │
│  上传文档  →  转换(MD)  →  AI提取  →  向量化入库   │
│                     ↓                              │
│               Milvus 向量库                        │
│                     ↓                              │
│  用户提问  →  向量检索  →  LLM总结  →  流式回答    │
│                                                    │
│  提醒系统: SQLite + 定时检查 → Toast / 微信通知    │
│  会话记忆: Redis（带内存降级）                     │
└──────────────────────────────────────────────────┘
```

---

## 📁 目录结构

```
mineru_project/
├── app.py                         # FastAPI 主入口
├── service/
│   ├── multi_source_processor.py  # 多源文档 → Markdown
│   ├── ai_extraction.py           # Markdown → AI 提取元数据
│   ├── vectorize.py               # 向量化入库 + 检索 + LLM 总结
│   ├── reminder.py                # 提醒核心服务
│   ├── reminder_db.py             # 提醒数据层（SQLite）
│   └── redis_memory.py            # 多轮对话记忆（Redis）
├── utils/
│   └── logger.py                  # 日志模块
├── front_end/
│   └── index.html                 # Web 前端页面
├── wechat_sender.py               # 微信自动发送（Windows UI Automation）
├── Dockerfile                     # Docker 镜像构建
├── docker-compose.yml             # Docker 多容器编排
├── docker-entrypoint.sh           # 容器启动入口
├── requirement.txt                # Python 依赖
└── readme.md                      # 本文件
```

---

## 🚀 快速开始

### 1️⃣ 克隆项目

```bash
git clone <your-repo-url>
cd mineru_project
```

### 2️⃣ 安装 Ollama 并拉取模型

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:7b
ollama list
```

### 3️⃣ 安装依赖

```bash
# Python 3.11+ 推荐
pip install -r requirement.txt
```

### 4️⃣ 配置环境变量

```bash
cp .env.example .env   # 或直接创建 .env
```

关键配置：

```env
# Ollama 连接
API_KEY=ollama-local
BASE_URL=http://localhost:11434
MODEL_NAME=qwen2.5:7b

# 向量库
EMBEDDING_MODEL=BAAI/bge-m3
MILVUS_URI=./milvus_purchase_history.db

# 会话记忆（可选，不可用时自动降级为内存）
REDIS_URL=redis://localhost:6379
```

### 5️⃣ 启动

```bash
# 直接运行
python app.py

# 或 Docker 部署
docker compose up -d
```

浏览器打开 `http://localhost:8001`。

---

## 🐳 Docker 部署

```bash
docker compose up -d
```

启动 3 个容器：`mineru-app`（主应用）、`mineru-ollama`（LLM）、`mineru-redis`（会话记忆）。

> ⚠️ 微信通知和 Windows Toast 弹窗依赖 Windows 宿主环境，Docker 容器内不可用。

---

## 📌 API 端点

| 端点 | 功能 |
|------|------|
| `GET /` | Web 前端页面 |
| `POST /api/upload` | 上传文档，启动处理流水线 |
| `GET /api/progress/{task_id}` | SSE 实时推送处理进度 |
| `POST /api/chat` | 流式问答（支持多轮对话） |
| `POST /api/list` | 清单模式检索 |
| `GET /api/status` | 系统状态 |
| `POST /api/reminders` | 创建提醒 |
| `GET /api/reminders` | 获取提醒列表 |
| `PUT /api/reminders/{id}` | 更新提醒 |
| `DELETE /api/reminders/{id}` | 删除提醒 |
| `POST /api/wechat/send` | 即时发送微信消息 |

---

## 📦 核心依赖

| 包名 | 用途 |
|------|------|
| `mineru` | PDF 文档解析引擎 |
| `sentence-transformers` | BGE-M3 向量化模型 |
| `pymilvus` | Milvus Lite 向量数据库 |
| `pandas` / `openpyxl` | Excel 处理 |
| `python-docx` | Word 处理 |
| `python-pptx` | PPT 处理 |
| `python-magic` | 文件魔数检测 |
| `requests` / `httpx` | LLM API 调用 |
| `redis` | 多轮对话记忆 |
| `uiautomation` | 微信自动发送（仅 Windows） |

外部依赖：

| 工具 | 用途 |
|------|------|
| `ollama` | 本地 LLM 运行环境 |
| `qwen2.5:7b` | 中文大语言模型 |

---

## 🔧 故障排查

### Ollama 连接失败

```bash
curl http://localhost:11434/api/tags
ollama serve
```

### BGE-M3 模型下载慢

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### Milvus 数据异常

```bash
rm -rf milvus_purchase_history.db*
# 重新上传文档走流水线
```

### 微信通知不工作

- 确认微信已登录且窗口可见
- Windows 安装 `uiautomation`：`pip install uiautomation`
- 容器内不可用，需在 WSL / Windows 直接运行

---

## 📄 许可证

[MIT](LICENSE)