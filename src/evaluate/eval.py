"""
模型评估模块
- 在测试集上计算完整指标
- 输出分类报告
- 混淆矩阵可视化
"""

import os
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from transformers import Trainer, AutoModelForSequenceClassification, AutoTokenizer
from datasets import DatasetDict


def compute_metrics(eval_pred) -> dict:
    """
    计算分类指标

    Returns:
        {"accuracy", "precision", "recall", "f1"}
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary"
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_model(
    trainer: Trainer,
    test_dataset,
    label_names: Optional[list] = None,
    save_dir: Optional[str] = None,
) -> dict:
    """
    在测试集上完整评估模型

    Args:
        trainer: Hugging Face Trainer
        test_dataset: 测试集
        label_names: 标签名称列表 (如 ["消极", "积极"])
        save_dir: 结果保存目录

    Returns:
        包含各项指标的字典
    """
    if label_names is None:
        label_names = ["negative", "positive"]

    # 1. 预测
    print("[评估] 在测试集上进行预测...")
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids

    # 2. 详细分类报告
    print("\n" + "=" * 60)
    print("[评估] 分类报告")
    print("=" * 60)
    report = classification_report(
        labels, preds, target_names=label_names, digits=4
    )
    print(report)

    # 3. 各项指标
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary"
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro"
    )

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
    }

    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")

    # 4. 混淆矩阵
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        _plot_confusion_matrix(
            labels, preds, label_names,
            save_path=os.path.join(save_dir, "confusion_matrix.png"),
        )

    return metrics


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list,
    save_path: str,
):
    """绘制并保存混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
    )
    plt.title("Confusion Matrix - Chinese Sentiment Analysis")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[评估] 混淆矩阵已保存至: {save_path}")


def load_model_and_tokenizer(model_dir: str, num_labels: int = 2):
    """
    加载训练好的模型和 tokenizer

    Args:
        model_dir: 模型目录路径
        num_labels: 分类数

    Returns:
        (model, tokenizer)
    """
    print(f"[加载] 从 {model_dir} 加载模型...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=num_labels,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    print(f"[加载] 模型加载完成，参数量: {model.num_parameters():,}")
    return model, tokenizer
