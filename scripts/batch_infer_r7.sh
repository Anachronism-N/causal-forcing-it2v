#!/bin/bash
# R7 批量推理脚本: 对指定实验的所有 checkpoint 进行推理
# 用法: bash scripts/batch_infer_r7.sh <EXP_NAME> [NUM_FRAMES]
# 示例: bash scripts/batch_infer_r7.sh r7_exp1_fine_grained_steps 21
# 会自动推理所有可用的 checkpoint，分别使用 generator 和 generator_ema 权重
set -euo pipefail
EXP_NAME="${1:?请指定实验名称}"
NUM_FRAMES="${2:-21}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "========== R7 批量推理: ${EXP_NAME} =========="
echo ""

# 找到所有可用的 checkpoint
CKPT_DIRS=$(ls -d outputs/${EXP_NAME}/checkpoint_model_* 2>/dev/null | sort)
if [ -z "$CKPT_DIRS" ]; then
    echo "错误: 没有找到任何 checkpoint: outputs/${EXP_NAME}/checkpoint_model_*"
    exit 1
fi

echo "找到以下 checkpoints:"
for ckpt in $CKPT_DIRS; do
    step=$(basename "$ckpt" | sed 's/checkpoint_model_0*//')
    echo "  step=$step"
done
echo ""

# 对每个 checkpoint 分别用 generator 和 generator_ema 推理
for ckpt in $CKPT_DIRS; do
    step=$(basename "$ckpt" | sed 's/checkpoint_model_0*//')
    echo "====== step=$step ======"
    
    # 使用 generator 权重推理
    echo "--- 使用 generator 权重 ---"
    bash scripts/infer_r7.sh "$EXP_NAME" "$step" "$NUM_FRAMES" 0 || echo "[WARN] generator 推理失败: step=$step"
    
    # 使用 generator_ema 权重推理
    echo "--- 使用 generator_ema 权重 ---"
    bash scripts/infer_r7.sh "$EXP_NAME" "$step" "$NUM_FRAMES" 1 || echo "[WARN] EMA 推理失败: step=$step"
    
    echo ""
done

echo "========== 批量推理完成 =========="
echo "推理结果目录:"
ls -d outputs/${EXP_NAME}_inference_* 2>/dev/null || echo "  (无)"
