#!/bin/bash
# ============================================================
# MinerU 容器启动入口
# 1. 等待 Ollama 就绪
# 2. 确保所需模型已拉取
# 3. 启动 FastAPI 应用
# ============================================================
set -e

echo "========================================="
echo " MinerU 文档智能问答系统 容器启动"
echo "========================================="

# Ollama 地址（从 BASE_URL 解析，默认 http://ollama:11434）
OLLAMA_HOST="${OLLAMA_HOST:-ollama:11434}"

# ---- 等待 Ollama ----
echo "⏳ 等待 Ollama 服务就绪 (${OLLAMA_HOST})..."
until curl -s "http://${OLLAMA_HOST}/api/tags" > /dev/null 2>&1; do
    sleep 2
done
echo "✅ Ollama 服务已就绪"

# ---- 检查并拉取模型 ----
if [ -n "$MODEL_NAME" ]; then
    echo "🔍 检查模型 ${MODEL_NAME} ..."
    if ! curl -s "http://${OLLAMA_HOST}/api/tags" | grep -q "\"name\":\"${MODEL_NAME}\""; then
        echo "📥 正在拉取模型 ${MODEL_NAME}（首次启动约需几分钟，取决于网络速度）..."
        curl -s "http://${OLLAMA_HOST}/api/pull" -d "{\"name\":\"${MODEL_NAME}\"}"
        echo "✅ 模型 ${MODEL_NAME} 拉取完成"
    else
        echo "✅ 模型 ${MODEL_NAME} 已存在"
    fi
fi

# ---- 启动应用 ----
echo "🚀 启动 MinerU 应用..."
exec python app.py