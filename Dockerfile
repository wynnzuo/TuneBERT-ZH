# ==========================================
# 中文情感分析 API - Dockerfile
# 基于 MacBERT 微调 + ONNX Runtime 推理
# ==========================================

# ---------- Base Image ----------
FROM python:3.10-slim AS base

WORKDIR /app

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ---------- 依赖安装 ----------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------- 模型与代码 ----------
COPY config/ config/
COPY src/ src/
COPY app/ app/

# ---------- 模型（二选一）----------
# 方案 A: ONNX 模型（推荐，更小更快）
COPY outputs/best_model_onnx/ outputs/best_model_onnx/

# 方案 B: PyTorch 模型（备用）
# COPY outputs/best_model/ outputs/best_model/

# ---------- 运行 ----------
EXPOSE 8000

# 默认使用 ONNX 后端（自动检测）
ENV TOKENIZERS_PARALLELISM=false

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
