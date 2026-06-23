# 中文情感分析微调系统 — 需求文档

## 1. 项目概述

基于 MacBERT 预训练模型，使用全参数微调（Full Fine-Tuning）实现中文文本情感分类，支持 ONNX Runtime 推理加速，通过 FastAPI 封装为 RESTful API 服务，并提供 Docker 容器化部署方案。

## 2. 功能需求

### 2.1 数据处理
- 从 GitHub 直接下载 ChnSentiCorp 中文情感分析数据集（酒店评论）
- 数据集包含"积极/消极"二分类标签
- 支持数据集的 train / validation / test 划分（8:1:1）
- 使用 MacBERT 对应的 Tokenizer 进行分词与编码
- 支持动态 padding 与 batch 组装
- 本地 CSV 缓存避免重复下载

### 2.2 模型微调
- 基座模型：`hfl/chinese-macbert-base`（哈工大讯飞联合发布的 MacBERT 中文预训练模型）
- 微调方式：全参数微调（所有 1.02 亿参数参与训练）
- 分类头：BERT pooling 输出 + 全连接分类层（2 分类）
- 损失函数：CrossEntropyLoss
- 优化器：AdamW
- 学习率调度：线性预热 + 线性衰减（Linear Warmup + Linear Decay）
- 评估指标：Accuracy、Precision、Recall、F1-Score

### 2.3 训练配置
- 可配置参数：batch_size、learning_rate、num_epochs、max_seq_length、warmup_ratio
- 训练过程自动保存最佳 checkpoint（基于 validation accuracy）
- 支持训练日志输出（loss、accuracy、F1）
- 随机种子固定确保可复现

### 2.4 模型评估
- 在 test set 上计算 Accuracy、Precision、Recall、F1
- 输出分类报告（Precision/Recall/F1 per class）
- 混淆矩阵可视化

### 2.5 ONNX 推理加速
- 支持将 PyTorch 模型导出为 ONNX 格式
- 支持动态 batch size
- 使用 ONNX Runtime 进行推理优化（~55ms/条，CPU）
- API 自动检测并优先加载 ONNX 模型

### 2.6 API 服务
- 基于 FastAPI 构建 RESTful API
- 单条文本情感预测接口：`POST /predict`
- 批量预测接口：`POST /predict/batch`
- 健康检查接口：`GET /health`
- 标准化请求/响应格式（Pydantic schema）
- 自动加载最佳 checkpoint（优先 ONNX）
- CORS 跨域支持

### 2.7 容器化部署
- Docker 镜像构建（多阶段精简）
- Docker Compose 编排服务
- 容器健康检查

## 3. 非功能需求

### 3.1 性能
- 单条预测响应时间 < 200ms（ONNX CPU 推理）
- 支持批量预测提升吞吐量
- 自动线程优化（ONNX Runtime 配置）

### 3.2 可维护性
- 模块化代码结构（data / model / evaluate / app 分离）
- YAML 配置文件管理超参数
- 类型注解与文档字符串
- 预测器支持双后端（PyTorch / ONNX），自动切换

### 3.3 可复现性
- 固定随机种子
- requirements.txt 记录依赖版本
- Docker 锁定运行环境

## 4. 技术栈

| 组件 | 技术选型 |
|------|----------|
| 编程语言 | Python 3.10+ |
| 预训练模型 | MacBERT (`hfl/chinese-macbert-base`) |
| 深度学习框架 | PyTorch 2.x |
| 微调框架 | Hugging Face Transformers + Trainer |
| 数据加载 | 本地 CSV + Pandas |
| 推理优化 | ONNX Runtime |
| API 框架 | FastAPI |
| 服务部署 | Uvicorn |
| 容器化 | Docker + Docker Compose |
| 配置管理 | PyYAML |

## 5. 项目目录结构

```
TuneBERT-ZH/
├── docs/
│   └── requirements.md            # 需求文档
├── config/
│   └── config.yaml                # 训练与推理配置文件
├── data/
│   └── raw/
│       └── ChnSentiCorp_htl_all.csv  # 缓存的数据集
├── src/
│   ├── data/
│   │   └── dataset.py             # 数据加载与预处理
│   ├── model/
│   │   └── trainer.py             # 模型训练逻辑
│   ├── evaluate/
│   │   └── eval.py                # 评估与可视化
│   ├── train.py                   # 训练入口脚本
│   └── predict.py                 # 预测封装（PyTorch + ONNX 双后端）
├── app/
│   ├── main.py                    # FastAPI 应用
│   └── schemas.py                 # 请求/响应 Pydantic 模型
├── outputs/
│   ├── best_model/                # PyTorch 最佳模型 checkpoint
│   ├── best_model_onnx/           # ONNX 模型（推理加速）
│   ├── confusion_matrix.png       # 混淆矩阵图
│   └── logs/                      # TensorBoard 训练日志
├── scripts/
│   ├── run.sh                     # 一键运行脚本
│   └── export_onnx.py             # ONNX 模型导出脚本
├── Dockerfile                     # Docker 容器化配置
├── docker-compose.yml             # Docker Compose 编排
├── .dockerignore                  # Docker 构建忽略文件
├── requirements.txt
└── README.md
```

## 6. 交付物

1. 完整的微调训练代码，可在 Mac/GPU 上运行
2. 训练好的最佳模型 checkpoint（PyTorch + ONNX）
3. 推理 API 服务，可直接启动并提供 HTTP 接口
4. Docker 镜像，支持容器化一键部署
5. 项目文档 README

## 7. 里程碑

| 阶段 | 内容 | 状态 |
|------|------|------|
| 1 | 环境搭建 & 数据准备 | ✅ |
| 2 | 模型微调训练 | ✅ |
| 3 | 模型评估 | ✅ |
| 4 | ONNX 导出与加速 | ✅ |
| 5 | API 封装 | ✅ |
| 6 | Docker 容器化 | ✅ |
| 7 | 集成测试 | ✅ |
