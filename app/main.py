#!/usr/bin/env python3
"""
FastAPI 应用入口
- 加载微调后的 MacBERT 模型
- 提供情感分析 RESTful API
"""

import os
import sys
from contextlib import asynccontextmanager

import yaml
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# 将项目根目录加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app.schemas import (
    PredictRequest,
    PredictResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ErrorResponse,
)
from src.predict import SentimentPredictor


# ---------- 全局变量 ----------
predictor: SentimentPredictor = None
app_config: dict = None


def load_config() -> dict:
    """加载配置文件"""
    config_path = os.path.join(PROJECT_ROOT, "config", "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理
    - 启动时加载模型
    - 关闭时释放资源
    """
    global predictor, app_config

    print("[启动] 正在初始化 FastAPI 应用...")

    # 加载配置
    app_config = load_config()

    # 确定模型路径
    model_path = app_config["api"]["model_path"]
    if not os.path.isabs(model_path):
        model_path = os.path.join(PROJECT_ROOT, model_path)

    # 检查模型是否存在
    if not os.path.exists(model_path):
        print(f"[启动] ⚠️ 模型目录不存在: {model_path}")
        print(f"[启动] 请先运行 python src/train.py 进行微调训练")
        predictor = None
    else:
        # 加载模型
        print(f"[启动] 正在加载模型: {model_path}")
        predictor = SentimentPredictor(
            model_path=model_path,
            max_length=app_config["model"]["max_seq_length"],
        )
        print("[启动] ✓ 模型加载完成，API 就绪")

    yield

    # 关闭时清理
    print("[关闭] 释放资源...")


# ---------- 创建 FastAPI 应用 ----------
app = FastAPI(
    title="中文情感分析 API (MacBERT)",
    description="基于 MacBERT 全参数微调的中文情感分析服务",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
)

# CORS 配置（允许跨域调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== API 路由 ==========


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="健康检查",
    description="检查服务运行状态和模型加载情况",
)
async def health_check():
    """健康检查接口"""
    model_loaded = predictor is not None
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        device=predictor.device if predictor else "N/A",
        model_name=app_config["model"]["pretrained_model_name"],
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={503: {"model": ErrorResponse}},
    summary="单条情感预测",
    description="对输入的中文文本进行情感分析，返回积极/消极判断",
)
async def predict(request: PredictRequest):
    """
    单条文本情感预测

    - **text**: 待分析的中文文本（1-512字）
    - **max_length**: 模型最大序列长度（可选，默认128）
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="模型未加载，请先运行 python src/train.py 进行训练",
        )

    try:
        result = predictor.predict(request.text)
        return PredictResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    responses={503: {"model": ErrorResponse}},
    summary="批量情感预测",
    description="对多段中文文本进行批量情感分析（最多100条）",
)
async def predict_batch(request: BatchPredictRequest):
    """
    批量文本情感预测

    - **texts**: 待分析的文本列表（1-100条）
    - **max_length**: 模型最大序列长度（可选，默认128）
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="模型未加载，请先运行 python src/train.py 进行训练",
        )

    try:
        results = predictor.predict_batch(request.texts)
        positive_count = sum(1 for r in results if r["label_id"] == 1)
        negative_count = sum(1 for r in results if r["label_id"] == 0)

        return BatchPredictResponse(
            results=[PredictResponse(**r) for r in results],
            total_count=len(results),
            positive_count=positive_count,
            negative_count=negative_count,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ========== 入口 ==========

if __name__ == "__main__":
    config = load_config()
    uvicorn.run(
        "app.main:app",
        host=config["api"]["host"],
        port=config["api"]["port"],
        reload=False,
    )
