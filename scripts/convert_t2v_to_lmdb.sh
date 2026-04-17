#!/bin/bash
# 将 Wan2.1-T2V 视频数据转换为 Causal-Forcing 训练所需的 LMDB 格式
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# ============ 配置 ============
DATA_DIR="/apdcephfs/wx_feature/home/cedricnie/data/Wan2.1-T2V/merged"
OUTPUT_DIR="/apdcephfs_gy2/share_302533218/cedricnie/data/lmdb_wan21_t2v"
SHARD_SIZE=600
NUM_FRAMES=81
BATCH_SIZE=1
NUM_GPUS="${NUM_GPUS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
MASTER_PORT="${MASTER_PORT:-29609}"
# ============ 配置结束 ============

source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
cd "$PROJECT_DIR"

if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "  Wan2.1-T2V -> LMDB 转换"
echo "  数据源:   $DATA_DIR"
echo "  输出目录: $OUTPUT_DIR"
echo "  GPU数量:  $NUM_GPUS"
echo "  Shard大小: $SHARD_SIZE"
echo "=========================================="

LOG_FILE="${OUTPUT_DIR}/convert_$(date +%F_%H-%M-%S).log"

if [ "$NUM_GPUS" -gt 1 ]; then
    torchrun --nproc_per_node="$NUM_GPUS" --master_port="$MASTER_PORT" \
        scripts/convert_t2v_to_lmdb.py \
        --data_dir "$DATA_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --shard_size "$SHARD_SIZE" \
        --num_frames "$NUM_FRAMES" \
        --batch_size "$BATCH_SIZE" \
        2>&1 | tee -a "$LOG_FILE"
else
    python3 scripts/convert_t2v_to_lmdb.py \
        --data_dir "$DATA_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --shard_size "$SHARD_SIZE" \
        --num_frames "$NUM_FRAMES" \
        --batch_size "$BATCH_SIZE" \
        2>&1 | tee -a "$LOG_FILE"
fi

echo "=========================================="
echo "转换完成! LMDB 数据位于: $OUTPUT_DIR"
echo "可创建软链接: ln -s $OUTPUT_DIR /apdcephfs/wx_feature/home/cedricnie/data/lmdb_wan21_t2v"
echo "=========================================="
