"""
Pydantic 请求/响应模型
"""

from typing import List, Optional, Dict
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """单条预测请求"""
    text: str = Field(..., min_length=1, max_length=512, description="待预测的文本")
    max_length: Optional[int] = Field(128, description="最大序列长度")


class PredictResponse(BaseModel):
    """单条预测响应"""
    text: str = Field(..., description="输入文本")
    label: str = Field(..., description="预测标签 (中文)")
    label_id: int = Field(..., description="标签 ID (0/1)")
    confidence: float = Field(..., description="置信度", ge=0.0, le=1.0)
    probabilities: Dict[str, float] = Field(..., description="各类别概率")


class BatchPredictRequest(BaseModel):
    """批量预测请求"""
    texts: List[str] = Field(..., min_length=1, max_length=100, description="待预测文本列表")
    max_length: Optional[int] = Field(128, description="最大序列长度")


class BatchPredictResponse(BaseModel):
    """批量预测响应"""
    results: List[PredictResponse] = Field(..., description="预测结果列表")
    total_count: int = Field(..., description="总数")
    positive_count: int = Field(..., description="积极数量")
    negative_count: int = Field(..., description="消极数量")


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = Field("ok", description="服务状态")
    model_loaded: bool = Field(..., description="模型是否已加载")
    device: str = Field(..., description="推理设备")
    model_name: str = Field("hfl/macbert-base", description="模型名称")


class ErrorResponse(BaseModel):
    """错误响应"""
    error: str = Field(..., description="错误信息")
    detail: Optional[str] = Field(None, description="详细错误")
