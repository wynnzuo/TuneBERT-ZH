"""
预测封装模块
- 支持 PyTorch 和 ONNX 两种推理后端
- 自动检测模型格式
- 单条预测与批量预测
"""

import os
from typing import List

import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SentimentPredictor:
    """
    情感分析预测器

    Usage:
        predictor = SentimentPredictor("outputs/best_model")
        result = predictor.predict("这个电影太好看了")
        results = predictor.predict_batch(["真好", "太差了"])
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_length: int = 128,
    ):
        """
        Args:
            model_path: 模型保存路径
            device: 运行设备 ("auto" / "cpu" / "cuda")
            max_length: 最大序列长度
        """
        self.max_length = max_length
        self.backend = "pytorch"  # "pytorch" or "onnx"

        # 设备选择
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[预测] 设备: {self.device}")

        # 自动检测模型格式并加载
        self._load_model(model_path)

        # 标签映射
        self.id2label = {0: "消极 (negative)", 1: "积极 (positive)"}

        print(f"[预测] 后端: {self.backend}")
        print(f"[预测] 标签映射: {self.id2label}")

    def _load_model(self, model_path: str):
        """自动检测并加载模型（PyTorch / ONNX）"""
        onnx_file = os.path.join(model_path, "model.onnx")

        if os.path.exists(onnx_file):
            self._load_onnx(model_path, onnx_file)
        else:
            self._load_pytorch(model_path)

    def _load_pytorch(self, model_path: str):
        """加载 PyTorch 模型"""
        print(f"[预测] 加载 PyTorch 模型: {model_path}")
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.backend = "pytorch"

    def _load_onnx(self, model_path: str, onnx_file: str):
        """加载 ONNX 模型"""
        import onnxruntime as ort

        print(f"[预测] 加载 ONNX 模型: {onnx_file}")

        # ONNX Runtime 配置
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4

        available_providers = ort.get_available_providers()
        provider = "CPUExecutionProvider"
        if self.device == "cuda" and "CUDAExecutionProvider" in available_providers:
            provider = "CUDAExecutionProvider"

        self.ort_session = ort.InferenceSession(
            onnx_file, sess_options=sess_options, providers=[provider]
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.backend = "onnx"

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        """
        单条文本情感预测
        """
        if self.backend == "onnx":
            return self._predict_onnx(text)
        return self._predict_pytorch(text)

    @torch.no_grad()
    def predict_batch(self, texts: List[str]) -> List[dict]:
        """
        批量文本情感预测
        """
        if self.backend == "onnx":
            return self._predict_batch_onnx(texts)
        return self._predict_batch_pytorch(texts)

    # -------- PyTorch 推理 --------

    def _predict_pytorch(self, text: str) -> dict:
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        label_id = int(np.argmax(probabilities))
        confidence = float(probabilities[label_id])

        return self._format_result(text, label_id, probabilities)

    def _predict_batch_pytorch(self, texts: List[str]) -> List[dict]:
        inputs = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        label_ids = np.argmax(probabilities, axis=-1)

        return [
            self._format_result(texts[i], int(label_ids[i]), probabilities[i])
            for i in range(len(texts))
        ]

    # -------- ONNX 推理 --------

    def _predict_onnx(self, text: str) -> dict:
        tokens = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="np",
        )
        inputs = {
            "input_ids": tokens["input_ids"].astype(np.int64),
            "attention_mask": tokens["attention_mask"].astype(np.int64),
        }
        outputs = self.ort_session.run(None, inputs)
        probabilities = torch.softmax(torch.tensor(outputs[0]), dim=-1).numpy()[0]
        label_id = int(np.argmax(probabilities))
        confidence = float(probabilities[label_id])

        return self._format_result(text, label_id, probabilities)

    def _predict_batch_onnx(self, texts: List[str]) -> List[dict]:
        tokens = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="np",
        )
        inputs = {
            "input_ids": tokens["input_ids"].astype(np.int64),
            "attention_mask": tokens["attention_mask"].astype(np.int64),
        }
        outputs = self.ort_session.run(None, inputs)
        probabilities = torch.softmax(torch.tensor(outputs[0]), dim=-1).numpy()
        label_ids = np.argmax(probabilities, axis=-1)

        return [
            self._format_result(texts[i], int(label_ids[i]), probabilities[i])
            for i in range(len(texts))
        ]

    # -------- 通用 --------

    def _format_result(self, text: str, label_id: int, probabilities: np.ndarray) -> dict:
        """统一结果格式"""
        return {
            "text": text,
            "label": self.id2label[label_id],
            "label_id": label_id,
            "confidence": round(float(probabilities[label_id]), 4),
            "probabilities": {
                "消极 (negative)": round(float(probabilities[0]), 4),
                "积极 (positive)": round(float(probabilities[1]), 4),
            },
        }


if __name__ == "__main__":
    """快捷测试"""
    import sys
    sys.path.insert(0, ".")

    test_texts = [
        "这个电影拍得太好了，剧情引人入胜！",
        "东西质量很差，完全不值这个价格。",
        "一般般吧，没什么特别的。",
    ]

    # 测试 PyTorch 模式
    print("=" * 60)
    print("PyTorch 推理测试")
    print("=" * 60)
    predictor = SentimentPredictor("outputs/best_model")
    for text in test_texts:
        result = predictor.predict(text)
        print(f"  [{result['label_id']}] {result['text'][:30]:30s} -> {result['label']} ({result['confidence']:.2%})")

    # 测试 ONNX 模式
    print("\n" + "=" * 60)
    print("ONNX 推理测试")
    print("=" * 60)
    predictor_onnx = SentimentPredictor("outputs/best_model_onnx")
    for text in test_texts:
        result = predictor_onnx.predict(text)
        print(f"  [{result['label_id']}] {result['text'][:30]:30s} -> {result['label']} ({result['confidence']:.2%})")
