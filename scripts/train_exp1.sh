#!/bin/bash
# R5-exp1: 14B I2V 教师 + 不传 I2V 条件（基线）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
CONFIG="configs/exp1_14b_teacher_baseline.yaml"
LOGDIR="outputs/exp1_14b_teacher_baseline"
WANDB_SAVE_DIR="outputs/wandb"
MASTER_PORT="${MASTER_PORT:-29522}"
LOG_FILE="$LOGDIR/train_$(date +%F_%H-%M-%S).log"
mkdir -p "$LOGDIR" "$WANDB_SAVE_DIR"
source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
cd "$PROJECT_DIR"
echo "========== R5-EXP1: 14B I2V 教师 + zero_all（基线） =========="
if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export PYTHONUNBUFFERED=1
torchrun --nproc_per_node=8 --master_port="$MASTER_PORT" \
  train.py --config_path "$CONFIG" --logdir "$LOGDIR" \
  --wandb-save-dir "$WANDB_SAVE_DIR" --disable-wandb 2>&1 | tee -a "$LOG_FILE"
