#!/bin/bash
# R4-exp2 推理
# 用法: bash scripts/infer_r4_exp2.sh [STEP] [NUM_FRAMES]
set -euo pipefail
STEP="${1:-600}"
NUM_FRAMES="${2:-21}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
CKPT_DIR="outputs/r4_exp2_i2v_score_clip_only/checkpoint_model_$(printf '%06d' $STEP)"
OUTPUT_DIR="outputs/r4_exp2_i2v_score_clip_only_inference_${STEP}"
cd "$PROJECT_DIR"
if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi
source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
echo "========== R4-EXP2 推理: I2V score + clip_only =========="
echo "STEP=$STEP  NUM_FRAMES=$NUM_FRAMES  CKPT=$CKPT_DIR"
python inference.py \
  --config_path "configs/r4_exp2_i2v_score_clip_only.yaml" \
  --checkpoint_path "$CKPT_DIR/model.pt" \
  --output_folder "$OUTPUT_DIR" \
  --num_output_frames "$NUM_FRAMES" \
  --i2v \
  --data_path "/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf"
