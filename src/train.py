#!/usr/bin/env python3
"""
训练入口脚本
- 读取配置 → 加载数据 → 创建 Trainer → 训练 → 评估 → 保存模型
"""

import os
import sys
import yaml
import torch

# 将项目根目录加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data.dataset import create_datasets, DataConfig
from src.model.trainer import create_trainer, train_and_save, TrainConfig


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    print(f"[配置] 已加载: {config_path}")
    return config


def set_seed(seed: int):
    """设置随机种子"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[配置] 随机种子已固定: seed={seed}")


def main():
    # 1. 加载配置
    config_path = os.path.join(PROJECT_ROOT, "config", "config.yaml")
    cfg = load_config(config_path)

    # 2. 设置随机种子
    set_seed(cfg["training"]["seed"])

    # 3. 准备数据
    data_cfg = DataConfig(
        dataset_name=cfg["data"]["dataset_name"],
        text_column=cfg["data"]["text_column"],
        label_column=cfg["data"]["label_column"],
        tokenizer_name=cfg["model"]["pretrained_model_name"],
        max_seq_length=cfg["model"]["max_seq_length"],
        cache_dir=cfg["model"].get("cache_dir"),
    )
    tokenized_datasets, tokenizer = create_datasets(data_cfg)

    # 4. 创建训练器
    train_cfg = TrainConfig(
        output_dir=cfg["training"]["output_dir"],
        logging_dir=cfg["training"]["logging_dir"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["training"]["per_device_eval_batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        weight_decay=cfg["training"]["weight_decay"],
        logging_steps=cfg["training"]["logging_steps"],
        eval_steps=cfg["training"]["eval_steps"],
        save_steps=cfg["training"]["save_steps"],
        save_total_limit=cfg["training"]["save_total_limit"],
        load_best_model_at_end=cfg["training"]["load_best_model_at_end"],
        metric_for_best_model=cfg["training"]["metric_for_best_model"],
        greater_is_better=cfg["training"]["greater_is_better"],
        seed=cfg["training"]["seed"],
        fp16=cfg["training"]["fp16"] and torch.cuda.is_available(),
    )

    trainer = create_trainer(
        model_name=cfg["model"]["pretrained_model_name"],
        tokenized_datasets=tokenized_datasets,
        num_labels=cfg["model"]["num_labels"],
        label_column=cfg["data"]["label_column"],
        config=train_cfg,
        cache_dir=cfg["model"].get("cache_dir"),
    )

    # 5. 训练并保存
    best_model_dir = train_and_save(
        trainer=trainer,
        tokenized_datasets=tokenized_datasets,
        label_column=cfg["data"]["label_column"],
        output_dir=cfg["training"]["output_dir"],
    )

    # 6. 保存 tokenizer
    tokenizer.save_pretrained(best_model_dir)
    print(f"[训练] Tokenizer 已保存至: {best_model_dir}")

    print("\n" + "=" * 60)
    print("[完成] 微调全流程结束!")
    print(f"  最佳模型: {best_model_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
