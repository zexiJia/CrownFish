#!/bin/bash
# ============================================================
# CrownFish RAE: Multi-Resolution Training Script
# ============================================================
#
# Single-node (8 GPUs):
#   bash run_train.sh
#   bash run_train.sh --resume
#
# Multi-node:
#   NNODES=3 NODE_RANK=0 MASTER_ADDR=<ip> bash run_train.sh
#   NNODES=3 NODE_RANK=1 MASTER_ADDR=<ip> bash run_train.sh
#   NNODES=3 NODE_RANK=2 MASTER_ADDR=<ip> bash run_train.sh
# ============================================================

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# ---------- Defaults ----------
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
NPROC="${NPROC:-8}"

CONFIG="configs/dinov3_multiscale_conv_dec_multires.yaml"
RESUME_MODE=""
RESUME_PATH=""

# ---------- Parse arguments ----------
EXPECT_RESUME_PATH=false
for arg in "$@"; do
    if [[ "$arg" == "--resume" ]] || [[ "$arg" == "-r" ]]; then
        RESUME_MODE="auto"
        EXPECT_RESUME_PATH=true
    elif $EXPECT_RESUME_PATH && [[ "$arg" != -* ]]; then
        RESUME_PATH="$arg"
        RESUME_MODE="path"
        EXPECT_RESUME_PATH=false
    elif [[ "$arg" == *.yaml ]]; then
        CONFIG="$arg"
    fi
done

RESUME_ARGS=""
if [[ "$RESUME_MODE" == "auto" ]]; then
    RESUME_ARGS="--resume"
elif [[ "$RESUME_MODE" == "path" ]]; then
    RESUME_ARGS="--resume $RESUME_PATH"
fi

TOTAL_GPUS=$((NNODES * NPROC))

echo "============================================"
echo "  CrownFish RAE Training"
echo "============================================"
echo "  Config       : $CONFIG"
echo "  Nodes        : $NNODES"
echo "  GPUs/node    : $NPROC"
echo "  Total GPUs   : $TOTAL_GPUS"
if [[ "$RESUME_MODE" == "auto" ]]; then
    echo "  Mode         : RESUME (auto-find)"
elif [[ "$RESUME_MODE" == "path" ]]; then
    echo "  Mode         : RESUME from $RESUME_PATH"
else
    echo "  Mode         : NEW training"
fi
echo "============================================"

export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"
export WANDB_MODE=offline
TRAINING_TIMESTAMP="${TRAINING_TIMESTAMP:-$(date +"%Y-%m-%dT%H-%M-%S")}"
export TRAINING_TIMESTAMP

# ---------- Launch ----------
torchrun \
    --nproc_per_node="$NPROC" \
    --nnodes="$NNODES" \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    main_multires.py \
    --config "$CONFIG" \
    --num_nodes "$NNODES" \
    $RESUME_ARGS

echo "Training completed or interrupted."
