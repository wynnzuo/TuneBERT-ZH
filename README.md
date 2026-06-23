# TuneBERT-ZH: 中文情感分析微调

基于 **MacBERT**（`hfl/chinese-macbert-base`）全参数微调的中文情感分析系统，支持 PyTorch 和 ONNX 双推理后端，FastAPI 封装为 RESTful API。

## 功能

- ✅ **全参数微调** — MacBERT 1.02 亿参数全部参与训练
- ✅ **中文情感分类** — 积极/消极二分类，Accuracy **92.15%**
- ✅ **ONNX 加速** — 推理速度 **55ms/条**（ONNX Runtime）
- ✅ **RESTful API** — FastAPI 封装，支持单条和批量预测
- ✅ **容器化部署** — Docker 一键部署

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 微调训练

```bash
bash scripts/run.sh train
# 或直接: python src/train.py
```

训练完成后：
- 最佳模型 → `outputs/best_model/`
- 训练日志 → `outputs/logs/`（可用 TensorBoard 查看）

### 3. 导出 ONNX（推荐，加速推理）

```bash
bash scripts/run.sh export-onnx
# 或: python scripts/export_onnx.py
```

ONNX 模型 → `outputs/best_model_onnx/`
- 推理速度：**~55ms/条**（CPU）
- API 自动检测 ONNX 模型优先加载

### 4. 评估模型

```bash
bash scripts/run.sh evaluate
```

输出 Accuracy / Precision / Recall / F1 和混淆矩阵。

### 5. 启动 API 服务

```bash
bash scripts/run.sh serve
```

- API 文档: http://localhost:8000/docs
- 健康检查: http://localhost:8000/health

### 6. 调用 API

```bash
# 单条预测
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "这部电影真是太精彩了，强烈推荐！"}'

# 批量预测
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["真好看", "太差了", "一般般吧"]}'
```

### 7. Docker 部署

```bash
# 构建镜像
bash scripts/run.sh docker

# 或手动构建
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api

# 或使用 docker-compose
docker-compose up -d
```

### 8. 完整流程

```bash
bash scripts/run.sh all
# train → evaluate → export-onnx
```

## 项目结构

```
TuneBERT-ZH/
├── app/
│   ├── main.py               # FastAPI 应用入口
│   └── schemas.py            # 请求/响应 Pydantic 模型
├── src/
│   ├── data/dataset.py       # 数据加载与预处理
│   ├── model/trainer.py      # 微调训练核心逻辑
│   ├── evaluate/eval.py      # 评估与可视化
│   ├── train.py              # 训练入口
│   └── predict.py            # 预测封装（支持 PyTorch + ONNX）
├── config/config.yaml        # 超参数配置文件
├── scripts/
│   ├── run.sh                # 一键运行脚本
│   └── export_onnx.py        # ONNX 模型导出脚本
├── outputs/
│   ├── best_model/           # PyTorch 最佳模型 checkpoint
│   ├── best_model_onnx/      # ONNX 模型（推理加速）
│   └── confusion_matrix.png  # 混淆矩阵
├── Dockerfile                # Docker 容器化配置
├── docker-compose.yml        # Docker Compose 配置
├── requirements.txt
└── README.md
```

## 配置说明

所有超参数集中在 `config/config.yaml`：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model.pretrained_model_name` | `hfl/chinese-macbert-base` | 预训练模型 |
| `model.max_seq_length` | 128 | 最大序列长度 |
| `training.num_train_epochs` | 3 | 训练轮数 |
| `training.learning_rate` | 2e-5 | 学习率 |
| `api.model_path` | `outputs/best_model` | 推理模型路径 |
| `api.use_onnx` | `true` | 优先使用 ONNX 推理 |

## 推理性能对比

| 后端 | 模型大小 | 单条推理速度 | 适用场景 |
|------|----------|-------------|----------|
| PyTorch | ~400 MB | ~180 ms | 开发调试 |
| **ONNX Runtime** | ~390 MB | **~55 ms** | **生产部署** |

## 数据集

使用 [ChnSentiCorp](https://github.com/SophonPlus/ChineseNlpCorpus) 中文情感分析数据集（酒店评论），共 **7,766 条**：

- 积极 (positive): 5,322 条 (68.5%)
- 消极 (negative): 2,443 条 (31.5%)

## 测试结果

| 指标 | 分数 |
|------|------|
| Accuracy | **92.15%** |
| Precision | **92.84%** |
| Recall | **95.83%** |
| F1 | **94.32%** |

## 技术栈

| 组件 | 选型 |
|------|------|
| 模型 | MacBERT (`hfl/chinese-macbert-base`) |
| 微调 | Hugging Face Transformers Trainer |
| 框架 | PyTorch 2.x |
| 推理优化 | ONNX Runtime |
| API | FastAPI + Uvicorn |
| 容器化 | Docker + Compose |
