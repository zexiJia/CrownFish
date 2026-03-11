#!/usr/bin/env bash
set -e

# ============================================================
# CrownFish T2I: Distributed Training Script
# ============================================================
#
# Usage:
#   Single node (8 GPUs):
#     bash run_train.sh
#
#   Multi-node:
#     Node 0: NNODES=2 NODE_RANK=0 MASTER_ADDR=<ip> bash run_train.sh
#     Node 1: NNODES=2 NODE_RANK=1 MASTER_ADDR=<ip> bash run_train.sh
#
#   Resume from latest checkpoint:
#     bash run_train.sh --resume
#
#   Resume from specific checkpoint:
#     bash run_train.sh results/<exp>/checkpoints/0010000
#
#   Override config values via CLI:
#     bash run_train.sh --lr 5e-5 --resol "512,768,1024" --micro_bsz "32,16,6"
# ============================================================

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# ==================== Network configuration ====================
SOCKET_IFNAME="${SOCKET_IFNAME:-eth0}"
export NCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"
export NCCL_IB_DISABLE=0
export NCCL_DEBUG=WARN
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600

# ==================== Node configuration ====================
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-23456}"
NPROC="${NPROC:-8}"

# ==================== Config file ====================
config_path='configs/config_fused.yaml'

# ==================== Compute global_bsz from config ====================
_micro_bsz=""
_global_bsz=""
for i in $(seq 1 $#); do
    arg="${!i}"
    if [[ "$arg" == "--micro_bsz" ]]; then
        next=$((i+1)); _micro_bsz="${!next}"
    elif [[ "$arg" == "--global_bsz" ]]; then
        next=$((i+1)); _global_bsz="${!next}"
    fi
done

if [[ -z "$_global_bsz" ]]; then
    if [[ -z "$_micro_bsz" ]]; then
        _micro_bsz=$(python3 -c "
import yaml
with open('$config_path') as f:
    cfg = yaml.safe_load(f)
print(cfg.get('training', {}).get('micro_bsz', '1'))
" 2>/dev/null || echo "1")
    fi
    IFS=',' read -ra _MB <<< "$_micro_bsz"
    _GB=()
    for _m in "${_MB[@]}"; do _GB+=("$((_m * NPROC * NNODES))"); done
    _global_bsz=$(IFS=','; echo "${_GB[*]}")
fi

GLOBAL_BSZ_ARGS="--global_bsz ${_global_bsz}"

# ==================== Script basename ====================
SCRIPT_BASENAME="$(basename "${BASH_SOURCE[0]}" .sh)"

# ==================== Parse resume arguments ====================
RESUME_MODE=""
RESUME_PATH=""
EXTRA_ARGS=()

for arg in "$@"; do
    if [[ "$arg" == "--resume" ]] || [[ "$arg" == "-r" ]]; then
        RESUME_MODE="auto"
    elif [[ -d "$arg" ]] || [[ "$arg" == results/* ]]; then
        RESUME_PATH="$arg"
        RESUME_MODE="path"
    else
        EXTRA_ARGS+=("$arg")
    fi
done

# ==================== Determine results_dir ====================
if [[ "$RESUME_MODE" == "path" ]]; then
    _rdir="$RESUME_PATH"
    while [[ "$_rdir" == */checkpoints* ]] || [[ "$(basename "$_rdir")" =~ ^[0-9]+$ ]]; do
        _rdir="$(dirname "$_rdir")"
    done
    results_dir="$_rdir"
    RESUME_ARGS="--resume $RESUME_PATH"
    NO_AUTO_RESUME_ARG="--no_auto_resume"
elif [[ "$RESUME_MODE" == "auto" ]]; then
    latest_dir="$(ls -dt results/*_${SCRIPT_BASENAME} 2>/dev/null | head -1)"
    if [[ -z "$latest_dir" ]]; then
        echo "ERROR: --resume requested but no matching results/*_${SCRIPT_BASENAME} directory found."
        exit 1
    fi
    results_dir="$latest_dir"
    RESUME_ARGS=""
    NO_AUTO_RESUME_ARG=""
else
    TRAINING_TIMESTAMP="${TRAINING_TIMESTAMP:-$(date +"%Y-%m-%dT%H-%M-%S")}"
    results_dir="results/${TRAINING_TIMESTAMP}_${SCRIPT_BASENAME}"
    RESUME_ARGS=""
    NO_AUTO_RESUME_ARG="--no_auto_resume"
fi

# ==================== Display configuration ====================
echo "================================================================"
echo "  CrownFish T2I Training"
echo "================================================================"
echo "  Config         : $config_path"
echo "  Nodes          : $NNODES"
echo "  Node rank      : $NODE_RANK"
echo "  GPUs/node      : $NPROC"
echo "  Total GPUs     : $((NNODES * NPROC))"
echo "  Global bsz     : $_global_bsz"
echo "  Master         : $MASTER_ADDR:$MASTER_PORT"
echo "  Results dir    : $results_dir"
if [[ "$RESUME_MODE" == "path" ]]; then
    echo "  Resume         : $RESUME_PATH"
elif [[ "$RESUME_MODE" == "auto" ]]; then
    echo "  Resume         : auto (latest in $results_dir)"
else
    echo "  Resume         : new training"
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    echo "  CLI overrides  : ${EXTRA_ARGS[*]}"
fi
echo "================================================================"

# ==================== Create results directory ====================
mkdir -p "$results_dir"

# ==================== Logging ====================
if [[ "$NODE_RANK" -eq 0 ]]; then
    log_cmd="2>&1 | tee -a ${results_dir}/output_rank0.log"
else
    log_cmd=""
fi

# ==================== Launch ====================
eval torchrun \
    --nnodes=${NNODES} \
    --nproc_per_node=${NPROC} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    --max-restarts=3 \
    train_t2i.py \
    --config ${config_path} \
    --results_dir ${results_dir} \
    ${GLOBAL_BSZ_ARGS} \
    ${NO_AUTO_RESUME_ARG} \
    ${RESUME_ARGS} \
    "${EXTRA_ARGS[@]}" \
    $log_cmd

echo "Training completed or interrupted on node $NODE_RANK."
