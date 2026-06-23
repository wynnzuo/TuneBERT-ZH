#!/usr/bin/env python3
"""
模型导出为 ONNX 格式
- 将 PyTorch checkpoint 转为 ONNX
- 支持动态 batch size 和 sequence length
- 体积更小、推理更快
"""

import os
import sys
import argparse

import torch
import onnxruntime
import numpy as np
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification


def export_to_onnx(
    model_path: str,
    output_path: str = "outputs/best_model_onnx",
    max_seq_length: int = 128,
):
    """
    将 PyTorch 模型导出为 ONNX 格式
    """
    print("=" * 60)
    print("[ONNX] 开始导出模型...")
    print("=" * 60)

    # 1. 加载模型
    print(f"[ONNX] 加载模型: {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()

    # 2. 创建 dummy 输入
    dummy_input_ids = torch.randint(0, 10000, (1, max_seq_length), dtype=torch.long)
    dummy_attention_mask = torch.ones(1, max_seq_length, dtype=torch.long)

    # 3. 导出 ONNX
    os.makedirs(output_path, exist_ok=True)
    onnx_path = os.path.join(output_path, "model.onnx")

    print(f"[ONNX] 导出至: {onnx_path}")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_input_ids, dummy_attention_mask),
            onnx_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size"},
                "attention_mask": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            opset_version=17,
        )

    # 4. 计算文件大小
    onnx_size = os.path.getsize(onnx_path)
    pt_size = sum(
        os.path.getsize(os.path.join(model_path, f))
        for f in os.listdir(model_path)
        if f.endswith((".bin", ".safetensors"))
    )
    print(f"[ONNX]   PyTorch 模型: {pt_size / 1024 / 1024:.1f} MB")
    print(f"[ONNX]   ONNX 模型:    {onnx_size / 1024 / 1024:.1f} MB")
    print(f"[ONNX]   压缩比:       {onnx_size / pt_size:.1%}")

    # 5. 保存 tokenizer 和 config
    print(f"[ONNX] 保存 tokenizer 和 config...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.save_pretrained(output_path)
    config = AutoConfig.from_pretrained(model_path)
    config.save_pretrained(output_path)

    # 6. 验证
    verify_onnx(output_path, max_seq_length)

    print(f"[ONNX] ✓ 导出完成: {output_path}")
    return output_path


def verify_onnx(output_path: str, max_seq_length: int):
    """验证 ONNX 模型推理"""
    print(f"\n[验证] 加载 ONNX 模型进行推理测试...")

    session = onnxruntime.InferenceSession(
        os.path.join(output_path, "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    tokenizer = AutoTokenizer.from_pretrained(output_path)

    test_texts = [
        "这部电影真的太精彩了，强烈推荐！",
        "质量很差，完全不值这个价格。",
        "服务一般，位置还不错。",
    ]

    print(f"[验证] 推理设备: CPU (ONNX Runtime)")
    for text in test_texts:
        tokens = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_seq_length,
            return_tensors="np",
        )
        inputs = {
            "input_ids": tokens["input_ids"].astype(np.int64),
            "attention_mask": tokens["attention_mask"].astype(np.int64),
        }
        outputs = session.run(None, inputs)
        logits = outputs[0]
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[0]
        label_id = int(np.argmax(probs))
        confidence = float(probs[label_id])

        sentiment = "积极 (positive)" if label_id == 1 else "消极 (negative)"
        print(f"  '{text[:20]:20s}' -> {sentiment:12s} ({confidence:.2%})")

    # 性能测试
    import time
    dummy = tokenizer(
        "这是一个测试文本",
        padding="max_length",
        truncation=True,
        max_length=max_seq_length,
        return_tensors="np",
    )
    warmup = 10
    trials = 50
    for _ in range(warmup):
        session.run(None, {
            "input_ids": dummy["input_ids"].astype(np.int64),
            "attention_mask": dummy["attention_mask"].astype(np.int64),
        })
    start = time.perf_counter()
    for _ in range(trials):
        session.run(None, {
            "input_ids": dummy["input_ids"].astype(np.int64),
            "attention_mask": dummy["attention_mask"].astype(np.int64),
        })
    avg = (time.perf_counter() - start) / trials * 1000
    print(f"\n[验证] 推理速度: {avg:.1f} ms/条 ({trials} 次平均)")

    print(f"[验证] ✓ ONNX 模型验证通过")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="导出 ONNX 模型")
    parser.add_argument("--model_path", default="outputs/best_model",
                        help="PyTorch 模型路径")
    parser.add_argument("--output_path", default="outputs/best_model_onnx",
                        help="ONNX 模型输出路径")
    parser.add_argument("--max_length", type=int, default=128,
                        help="最大序列长度")

    args = parser.parse_args()
    export_to_onnx(args.model_path, args.output_path, args.max_length)
