#!/bin/bash
# R5-exp4: 1.3B T2V 教师 + 1.3B I2V 判别器（交叉架构实验 B）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
CONFIG="configs/exp4_t2v_teacher_i2v_critic.yaml"
LOGDIR="outputs/exp4_t2v_teacher_i2v_critic"
WANDB_SAVE_DIR="outputs/wandb"
MASTER_PORT="${MASTER_PORT:-29523}"
LOG_FILE="$LOGDIR/train_$(date +%F_%H-%M-%S).log"
mkdir -p "$LOGDIR" "$WANDB_SAVE_DIR"
source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
cd "$PROJECT_DIR"
echo "========== R5-EXP4: 1.3B T2V 教师 + 1.3B I2V 判别器 =========="
if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export PYTHONUNBUFFERED=1
torchrun --nproc_per_node=8 --master_port="$MASTER_PORT" \
  train.py --config_path "$CONFIG" --logdir "$LOGDIR" \
  --wandb-save-dir "$WANDB_SAVE_DIR" --disable-wandb 2>&1 | tee -a "$LOG_FILE"
