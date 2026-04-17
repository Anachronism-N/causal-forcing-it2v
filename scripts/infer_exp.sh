#!/bin/bash
# 通用推理脚本: 支持所有实验
# 用法: bash scripts/infer_exp.sh <EXP_NAME> [STEP] [NUM_FRAMES]
# 示例: bash scripts/infer_exp.sh exp1_14b_teacher_baseline 400 21
set -euo pipefail
EXP_NAME="${1:?请指定实验名称}"
STEP="${2:-400}"
NUM_FRAMES="${3:-21}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
CKPT_DIR="outputs/${EXP_NAME}/checkpoint_model_$(printf '%06d' $STEP)"
OUTPUT_DIR="outputs/${EXP_NAME}_inference_${STEP}"
cd "$PROJECT_DIR"
if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi
source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
echo "========== 推理: ${EXP_NAME} step=${STEP} frames=${NUM_FRAMES} =========="
echo "CKPT=$CKPT_DIR"
if [ ! -f "$CKPT_DIR/model.pt" ]; then
    echo "错误: checkpoint 不存在: $CKPT_DIR/model.pt"
    echo "可用的 checkpoints:"
    ls outputs/${EXP_NAME}/checkpoint_model_*/model.pt 2>/dev/null || echo "  (无)"
    exit 1
fi
# 默认使用 generator 原始权重（不使用 EMA）
# EMA 在 DMD 短训练中会导致效果退化，详见 docs/11_stage3_experiment_log.md
python inference.py \
  --config_path "configs/${EXP_NAME}.yaml" \
  --checkpoint_path "$CKPT_DIR/model.pt" \
  --output_folder "$OUTPUT_DIR" \
  --num_output_frames "$NUM_FRAMES" \
  --i2v \
  --data_path "/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf"
