"""
模型训练模块
- 基于 Hugging Face Trainer 进行全参数微调
- 支持自定义评估指标
- 自动保存最佳 checkpoint
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from datasets import DatasetDict


@dataclass
class TrainConfig:
    """训练配置"""
    output_dir: str = "outputs"
    logging_dir: str = "outputs/logs"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 32
    per_device_eval_batch_size: int = 64
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    logging_steps: int = 50
    eval_steps: int = 200
    save_steps: int = 500
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_accuracy"
    greater_is_better: bool = True
    seed: int = 42
    fp16: bool = False


def compute_metrics(eval_pred):
    """
    评估指标计算函数
    返回 accuracy, precision, recall, f1
    """
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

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


def create_trainer(
    model_name: str,
    tokenized_datasets: DatasetDict,
    num_labels: int,
    label_column: str,
    config: TrainConfig,
    cache_dir: Optional[str] = None,
) -> Trainer:
    """
    创建 Hugging Face Trainer 实例

    Args:
        model_name: 预训练模型名称 (如 "hfl/macbert-base")
        tokenized_datasets: 分词后的数据集 (含 train/validation/test)
        num_labels: 标签数量
        label_column: 标签列名
        config: 训练配置
        cache_dir: 模型缓存目录

    Returns:
        Trainer 实例
    """
    # 1. 加载模型
    print(f"[训练] 加载预训练模型: {model_name}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        cache_dir=cache_dir,
    )
    print(f"[训练] 参数量: {model.num_parameters():,}")

    # 验证全参数微调 — 确认所有参数 requires_grad=True
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[训练] 全部参数: {total_params:,} | 可训练参数: {trainable_params:,}")
    assert total_params == trainable_params, "全参数微调模式下所有参数都应可训练!"
    print("[训练] ✓ 全参数微调模式已确认")

    # 2. 配置训练参数
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        logging_dir=config.logging_dir,
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        fp16=config.fp16,
        seed=config.seed,
        report_to=["tensorboard"],
        remove_unused_columns=False,
        dataloader_num_workers=4,
        disable_tqdm=False,
    )

    # 3. 创建 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=None,  # 数据已预处理
        compute_metrics=compute_metrics,
    )

    return trainer


def train_and_save(
    trainer: Trainer,
    tokenized_datasets: DatasetDict,
    label_column: str,
    output_dir: str,
) -> str:
    """
    执行训练并保存最佳模型

    Args:
        trainer: Hugging Face Trainer 实例
        tokenized_datasets: 数据集
        label_column: 标签列名
        output_dir: 输出目录

    Returns:
        最佳模型保存路径
    """
    # 1. 开始训练
    print("\n" + "=" * 60)
    print("[训练] 开始全参数微调...")
    print("=" * 60)
    trainer.train()

    # 2. 保存最佳模型
    best_model_dir = os.path.join(output_dir, "best_model")
    os.makedirs(best_model_dir, exist_ok=True)
    trainer.save_model(best_model_dir)
    print(f"\n[训练] 最佳模型已保存至: {best_model_dir}")

    # 3. 在测试集上评估
    print("\n" + "=" * 60)
    print("[评估] 在测试集上评估最佳模型...")
    print("=" * 60)
    test_results = trainer.predict(tokenized_datasets["test"])
    metrics = compute_metrics((test_results.predictions, test_results.label_ids))
    for k, v in metrics.items():
        print(f"  Test {k}: {v:.4f}")

    return best_model_dir
