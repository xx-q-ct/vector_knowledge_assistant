# ============================================================
# MinerU 文档智能问答系统 Dockerfile
# ============================================================
# 构建: docker build -t mineru-app .
# 运行: docker run -p 8001:8001 --env-file .env mineru-app
# 推荐: docker compose up -d（使用 docker-compose.yml）
# ============================================================

FROM python:3.11-slim-bookworm

# ========================== 系统依赖 ==========================
# - libmagic1:       python-magic 魔数检测
# - libgl1 / libglib: MinerU 图像处理依赖
# - libgomp1:        PyTorch / OpenMP 运行时
# - wget / curl:     模型下载和健康检查
# - libsm6 / libxext6 / libxrender1: OpenCV 依赖（MinerU 引入）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgfortran5 \
    libopenblas0 \
    wget \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ========================== 工作目录 ==========================
WORKDIR /app

# ========================== Python 依赖 ==========================
# 先复制 requirement.txt 以利用 Docker 缓存层
COPY requirement.txt .

# 安装 PyTorch CPU 版（减少镜像体积，GPU 用户请替换为 CUDA 版）
# 国内用户可添加镜像源加速: --index-url https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirement.txt

# ========================== 预下载模型 ==========================
# BGE-M3 embedding 模型（约 2GB），避免首次运行时下载
# 国内环境可设置 HF_ENDPOINT 镜像
ARG HF_ENDPOINT=https://hf-mirror.com
ENV HF_ENDPOINT=${HF_ENDPOINT} \
    HF_HUB_OFFLINE=0 \
    TRANSFORMERS_OFFLINE=0

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', device='cpu')" && \
    echo "BGE-M3 模型下载完成"

# ========================== 应用代码 ==========================
# 复制源代码（含 wechat_sender.py，但容器内不可用，见下方说明）
COPY . .

# 注意：微信通知功能（wechat_sender.py）依赖 Windows UI Automation，
# 仅在 WSL / Windows 宿主机直接运行 Python 时可用。
# Docker 容器内调用 _send_wechat_message() 会优雅降级返回 False，
# Windows Toast 通知同理不可用，定时提醒仅记录日志。

# ========================== 运行时目录 ==========================
RUN mkdir -p /app/folder \
             /app/markdown_output \
             /app/ai_text_output \
             /app/metadata_output \
             /app/logs && \
    chmod -R 755 /app

# ========================== 环境变量默认值 ==========================
ENV HOST=0.0.0.0 \
    PORT=8001 \
    INPUT_FOLDER=/app/folder \
    MARKDOWN_OUTPUT=/app/markdown_output \
    AI_TEXT_OUTPUT=/app/ai_text_output \
    METADATA_OUTPUT=/app/metadata_output \
    MILVUS_URI=/app/milvus_purchase_history.db \
    COLLECTION_NAME=purchase_records \
    EMBEDDING_MODEL=BAAI/bge-m3 \
    LOG_FILE=/app/logs/app.log \
    LOG_LEVEL=INFO \
    PYTHONUNBUFFERED=1

# ========================== 入口脚本 ==========================
COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# ========================== 端口 ==========================
EXPOSE 8001

# ========================== 健康检查 ==========================
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8001/api/status || exit 1

# ========================== 启动 ==========================
# 使用 entrypoint 脚本等待 Ollama 并自动拉取模型
# 如果不需要等待 Ollama（如使用外部 API），可覆盖 CMD：
#   docker run ... mineru-app python app.py
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["python", "app.py"]