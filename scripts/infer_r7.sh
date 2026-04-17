#!/bin/bash
# R7 通用推理脚本: 支持选择 generator 或 generator_ema 权重
# 用法: bash scripts/infer_r7.sh <EXP_NAME> <STEP> [NUM_FRAMES] [USE_EMA]
# 示例:
#   bash scripts/infer_r7.sh r7_exp1_fine_grained_steps 50 21 0    # 使用 generator 权重
#   bash scripts/infer_r7.sh r7_exp1_fine_grained_steps 50 21 1    # 使用 generator_ema 权重
#   bash scripts/infer_r7.sh r7_exp1_fine_grained_steps 50         # 默认 21 帧，使用 EMA
set -euo pipefail
EXP_NAME="${1:?请指定实验名称，如 r7_exp1_fine_grained_steps}"
STEP="${2:?请指定步数，如 50}"
NUM_FRAMES="${3:-21}"
USE_EMA="${4:-1}"  # 默认使用 EMA

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
CKPT_DIR="outputs/${EXP_NAME}/checkpoint_model_$(printf '%06d' $STEP)"

if [ "$USE_EMA" = "1" ]; then
    OUTPUT_DIR="outputs/${EXP_NAME}_inference_${STEP}_ema"
    EMA_FLAG="--use_ema"
    echo "========== 推理: ${EXP_NAME} step=${STEP} frames=${NUM_FRAMES} [EMA] =========="
else
    OUTPUT_DIR="outputs/${EXP_NAME}_inference_${STEP}_gen"
    EMA_FLAG=""
    echo "========== 推理: ${EXP_NAME} step=${STEP} frames=${NUM_FRAMES} [Generator] =========="
fi

cd "$PROJECT_DIR"
if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi
source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive

echo "CKPT=$CKPT_DIR"
if [ ! -f "$CKPT_DIR/model.pt" ]; then
    echo "错误: checkpoint 不存在: $CKPT_DIR/model.pt"
    echo "可用的 checkpoints:"
    ls outputs/${EXP_NAME}/checkpoint_model_*/model.pt 2>/dev/null || echo "  (无)"
    exit 1
fi

python inference.py \
  --config_path "configs/${EXP_NAME}.yaml" \
  --checkpoint_path "$CKPT_DIR/model.pt" \
  --output_folder "$OUTPUT_DIR" \
  --num_output_frames "$NUM_FRAMES" \
  --i2v \
  $EMA_FLAG \
  --data_path "/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf"
