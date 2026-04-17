#!/bin/bash
# 对比推理脚本: Stage2 ODE 模型 vs R5-exp2 DMD 200步模型
# 用法: bash scripts/infer_compare_stage2_vs_dmd.sh
# 两者都使用 1+4*10 配置，生成 ~10s 视频（41 latent frames -> 161 pixel frames @ 16fps）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi

source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive

# 配置参数
NUM_FRAMES=41          # 41 latent frames = 40 noise + 1 initial = 1+4*10 = 161 pixel frames ≈ 10.06s
CONFIG="configs/exp2_14b_full_i2v_cond.yaml"  # 共用 exp2 配置（1+4*N，I2V）
DATA_PATH="/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf"

# Stage2 ODE 模型
STAGE2_CKPT="/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing/outputs/stage2_ode_i2v/checkpoint_model_003000/model.pt"
STAGE2_OUTPUT="outputs/compare_stage2_vs_dmd/stage2_ode_10s"

# R5-exp2 DMD 200步模型
DMD_CKPT="outputs/exp2_14b_full_i2v_cond/checkpoint_model_000200/model.pt"
DMD_OUTPUT="outputs/compare_stage2_vs_dmd/exp2_dmd_200step_10s"

echo "=========================================="
echo "  对比推理: Stage2 ODE vs R5-exp2 DMD 200步"
echo "  帧数: ${NUM_FRAMES} latent frames (≈10s)"
echo "  配置: 1+4*10 (independent_first_frame=true)"
echo "=========================================="

# ---- 推理 Stage2 ODE 模型 ----
echo ""
echo ">>> [1/2] 推理 Stage2 ODE 模型..."
echo "    CKPT: ${STAGE2_CKPT}"
echo "    OUTPUT: ${STAGE2_OUTPUT}"

python inference.py \
  --config_path "$CONFIG" \
  --checkpoint_path "$STAGE2_CKPT" \
  --output_folder "$STAGE2_OUTPUT" \
  --num_output_frames "$NUM_FRAMES" \
  --i2v \
  --data_path "$DATA_PATH"

echo ">>> Stage2 ODE 推理完成!"

# ---- 推理 R5-exp2 DMD 200步模型 ----
echo ""
echo ">>> [2/2] 推理 R5-exp2 DMD 200步模型..."
echo "    CKPT: ${DMD_CKPT}"
echo "    OUTPUT: ${DMD_OUTPUT}"

python inference.py \
  --config_path "$CONFIG" \
  --checkpoint_path "$DMD_CKPT" \
  --output_folder "$DMD_OUTPUT" \
  --num_output_frames "$NUM_FRAMES" \
  --i2v \
  --data_path "$DATA_PATH"

echo ">>> R5-exp2 DMD 200步推理完成!"

echo ""
echo "=========================================="
echo "  推理全部完成!"
echo "  Stage2 ODE 结果: ${STAGE2_OUTPUT}"
echo "  DMD 200步结果:   ${DMD_OUTPUT}"
echo "=========================================="
