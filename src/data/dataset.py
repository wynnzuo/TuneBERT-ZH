"""
数据加载与预处理模块
- 从 GitHub 下载 ChnSentiCorp 中文情感分析数据集
- 使用 MacBERT Tokenizer 进行分词编码
- 返回 PyTorch Dataset（兼容 Transformers Trainer）
"""

import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

# ChnSentiCorp 酒店评论数据集（GitHub 原始源，国内可访问）
CHNSENTICORP_URL = (
    "https://raw.githubusercontent.com/"
    "SophonPlus/ChineseNlpCorpus/master/datasets/"
    "ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv"
)


@dataclass
class DataConfig:
    """数据配置"""
    dataset_name: str = "ChnSentiCorp"
    text_column: str = "text"
    label_column: str = "label"
    tokenizer_name: str = "hfl/macbert-base"
    max_seq_length: int = 128
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    # test_ratio 为剩余的 0.1
    cache_dir: Optional[str] = None


def _download_and_split(config: DataConfig) -> DatasetDict:
    """
    从 GitHub 下载 ChnSentiCorp CSV 或使用本地缓存

    Returns:
        DatasetDict 包含 train / validation / test
    """
    # 检查本地缓存
    local_cache = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", "raw", "ChnSentiCorp_htl_all.csv"
    )

    if os.path.exists(local_cache):
        print(f"[数据] 使用本地缓存: {local_cache}")
        df = pd.read_csv(local_cache)
    else:
        print(f"[数据] 从 GitHub 下载 ChnSentiCorp 数据集...")
        df = pd.read_csv(CHNSENTICORP_URL)
        # 保存缓存
        os.makedirs(os.path.dirname(local_cache), exist_ok=True)
        df.to_csv(local_cache, index=False)
        print(f"[数据] 已缓存至: {local_cache}")

    print(f"[数据] 共 {len(df)} 条记录")

    # 数据集包含两列: label (0/1), text (评论文本)
    # 检查列名
    print(f"[数据] 列: {list(df.columns)}")

    # 重命名为统一格式
    df = df.rename(columns={"label": config.label_column, "review": config.text_column})

    # 移除空值
    df = df.dropna(subset=[config.text_column, config.label_column])

    # 标签分布
    label_counts = df[config.label_column].value_counts()
    print(f"[数据] 标签分布:")
    for label, count in label_counts.items():
        sentiment = "积极 (positive)" if label == 1 else "消极 (negative)"
        print(f"  {sentiment}: {count} ({count / len(df) * 100:.1f}%)")

    # 划分数据集
    np.random.seed(42)
    indices = np.random.permutation(len(df))
    n_total = len(indices)
    n_train = int(n_total * config.train_ratio)
    n_val = int(n_total * config.val_ratio)

    train_indices = indices[:n_train]
    val_indices = indices[n_train : n_train + n_val]
    test_indices = indices[n_train + n_val:]

    # 构建 DatasetDict
    dataset_dict = DatasetDict({
        "train": Dataset.from_pandas(df.iloc[train_indices].reset_index(drop=True)),
        "validation": Dataset.from_pandas(df.iloc[val_indices].reset_index(drop=True)),
        "test": Dataset.from_pandas(df.iloc[test_indices].reset_index(drop=True)),
    })

    print(f"\n[数据] 划分完成:")
    for split, ds in dataset_dict.items():
        print(f"  {split}: {len(ds)} 条")

    return dataset_dict


def create_datasets(config: DataConfig) -> tuple[DatasetDict, AutoTokenizer]:
    """
    加载数据集并完成分词预处理

    Args:
        config: 数据配置对象

    Returns:
        (tokenized_datasets, tokenizer): 分词后的数据集和 tokenizer
    """
    # 1. 下载并划分数据集
    dataset_dict = _download_and_split(config)

    # 2. 加载 Tokenizer
    print(f"\n[数据] 加载 Tokenizer: {config.tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)

    # 3. 分词预处理函数
    def tokenize_function(examples):
        """对文本进行 tokenize、padding、truncation"""
        return tokenizer(
            examples[config.text_column],
            padding="max_length",
            truncation=True,
            max_length=config.max_seq_length,
        )

    # 4. 批量处理
    tokenized_datasets = dataset_dict.map(
        tokenize_function,
        batched=True,
        desc="[数据] Tokenizing",
    )

    # 5. 设置格式为 PyTorch Tensor
    # 动态确定保留列（token_type_ids 可能不存在）
    train_cols = set(tokenized_datasets["train"].column_names)
    keep_columns = {"input_ids", "attention_mask", config.label_column}
    if "token_type_ids" in train_cols:
        keep_columns.add("token_type_ids")
    format_columns = sorted(keep_columns)

    columns_to_remove = [
        col for col in tokenized_datasets["train"].column_names
        if col not in keep_columns
    ]
    tokenized_datasets = tokenized_datasets.remove_columns(columns_to_remove)
    tokenized_datasets.set_format(type="torch", columns=format_columns)

    # 统计信息
    print(f"\n[数据] 预处理完成!")
    for split, ds in tokenized_datasets.items():
        print(f"  {split}: {len(ds)} 条")

    return tokenized_datasets, tokenizer


if __name__ == "__main__":
    """快捷测试"""
    cfg = DataConfig()
    datasets, tokenizer = create_datasets(cfg)
    print("\n[测试] 数据加载成功!")
    print(f"  train: {len(datasets['train'])}")
    print(f"  validation: {len(datasets['validation'])}")
    print(f"  test: {len(datasets['test'])}")
