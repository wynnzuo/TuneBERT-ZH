#!/bin/bash
# ==========================================
# 中文情感分析微调 - 一键运行脚本
# ==========================================
set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_step() {
    echo -e "\n${BLUE}═══════════════════════════════════════════${NC}"
    echo -e "${GREEN}  $1${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════${NC}"
}

print_info() {
    echo -e "${YELLOW}[INFO]${NC} $1"
}

# ---------- 显示帮助 ----------
show_help() {
    echo "用法: ./scripts/run.sh <命令>"
    echo ""
    echo "命令:"
    echo "  train        执行微调训练"
    echo "  evaluate     在测试集上评估模型"
    echo "  export-onnx  导出 ONNX 模型（加速推理）"
    echo "  serve        启动 FastAPI 推理服务（自动使用 ONNX）"
    echo "  test         运行模型预测测试"
    echo "  docker       构建 Docker 镜像并启动"
    echo "  all          完整流程: train -> evaluate -> export-onnx"
    echo "  help         显示帮助信息"
}

# ---------- 检查环境 ----------
check_env() {
    print_step "检查运行环境"

    # Python
    if command -v python3 &> /dev/null; then
        PYTHON=python3
    elif command -v python &> /dev/null; then
        PYTHON=python
    else
        echo -e "${RED}[错误] 未找到 Python3${NC}"
        exit 1
    fi
    print_info "Python: $($PYTHON --version 2>&1)"

    # 检查依赖
    if ! $PYTHON -c "import torch; import transformers; import datasets; import fastapi" &> /dev/null; then
        echo -e "${RED}[错误] 缺少依赖，请先运行: pip install -r requirements.txt${NC}"
        exit 1
    fi
    print_info "依赖检查通过"
    print_info "PyTorch: $($PYTHON -c "import torch; print(torch.__version__)")"
    print_info "Transformers: $($PYTHON -c "import transformers; print(transformers.__version__)")"

    # GPU 检测
    if $PYTHON -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
        GPU_INFO=$($PYTHON -c "import torch; print(torch.cuda.get_device_name(0))")
        print_info "GPU: $GPU_INFO"
    else
        print_info "GPU: 未检测到 (使用 CPU 训练)"
    fi
}

# ---------- 训练 ----------
run_train() {
    print_step "开始微调训练"
    $PYTHON src/train.py
}

# ---------- 评估 ----------
run_evaluate() {
    print_step "在测试集上评估模型"
    $PYTHON -c "
import sys, os
sys.path.insert(0, '.')
from src.evaluate.eval import load_model_and_tokenizer, compute_metrics
from src.data.dataset import create_datasets, DataConfig
from src.model.trainer import create_trainer, TrainConfig
from transformers import Trainer
import yaml

# 加载配置
with open('config/config.yaml', 'r') as f:
    cfg = yaml.safe_load(f)

# 准备数据
data_cfg = DataConfig(
    dataset_name=cfg['data']['dataset_name'],
    max_seq_length=cfg['model']['max_seq_length'],
    tokenizer_name=cfg['model']['pretrained_model_name'],
)
datasets, _ = create_datasets(data_cfg)

# 创建 Trainer 并加载最佳模型
model_dir = cfg['training']['output_dir'] + '/best_model'
if os.path.exists(model_dir):
    print(f'\\n从 {model_dir} 加载最佳模型进行评估...')
    from src.evaluate.eval import evaluate_model
    model, tokenizer = load_model_and_tokenizer(model_dir)
    from transformers import TrainingArguments
    args = TrainingArguments(output_dir='outputs/eval_tmp', per_device_eval_batch_size=64)
    trainer = Trainer(model=model, args=args, compute_metrics=compute_metrics)
    evaluate_model(trainer, datasets['test'], label_names=['消极 (negative)', '积极 (positive)'], save_dir='outputs')
else:
    print('[警告] 未找到最佳模型，请先运行 train')
"
}

# ---------- 启动 API ----------
run_serve() {
    print_step "启动 FastAPI 推理服务"
    echo -e "${GREEN}API 文档: http://localhost:8000/docs${NC}"
    echo -e "${GREEN}健康检查: http://localhost:8000/health${NC}"
    $PYTHON -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
}

# ---------- 预测测试 ----------
run_test() {
    print_step "运行模型预测测试"
    $PYTHON src/predict.py
}

# ---------- ONNX 导出 ----------
run_export_onnx() {
    print_step "导出 ONNX 模型"
    $PYTHON scripts/export_onnx.py
}

# ---------- Docker 构建 ----------
run_docker() {
    print_step "构建 Docker 镜像"
    docker build -t sentiment-api .
    echo -e "${GREEN}镜像构建完成!${NC}"
    echo -e "${GREEN}运行: docker run -p 8000:8000 sentiment-api${NC}"
    echo -e "${GREEN}或用 docker-compose: docker-compose up -d${NC}"
}

# ==========================================
# 主入口
# ==========================================

case "${1:-help}" in
    train)
        check_env
        run_train
        ;;
    evaluate)
        check_env
        run_evaluate
        ;;
    export-onnx)
        check_env
        run_export_onnx
        ;;
    serve)
        check_env
        run_serve
        ;;
    test)
        check_env
        run_test
        ;;
    docker)
        run_docker
        ;;
    all)
        check_env
        run_train
        run_evaluate
        run_export_onnx
        echo -e "\n${GREEN}✓ 完整流程执行完毕!${NC}"
        echo -e "${GREEN}  运行 ./scripts/run.sh serve 启动 API 服务${NC}"
        echo -e "${GREEN}  或 ./scripts/run.sh docker 构建 Docker 镜像${NC}"
        ;;
    help|*)
        show_help
        ;;
esac
