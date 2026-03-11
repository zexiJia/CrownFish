#!/usr/bin/env bash
set -e

# ============================================================
# CrownFish T2I: Evaluation Script (8 GPUs by default)
# ============================================================
#
# Usage:
#   bash run_eval.sh <checkpoint_dir>
#   bash run_eval.sh latest
#   bash run_eval.sh latest --no-ema --skip-fid
# ============================================================

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"
BASE_DIR="$(pwd)"

# ==================== Parse checkpoint ====================
CKPT_ARG="${1:?ERROR: Please provide checkpoint path or 'latest'}"
shift || true

if [ "$CKPT_ARG" = "latest" ]; then
    RESULTS_ROOT="results"
    LATEST_RUN=$(ls -dt "$RESULTS_ROOT"/*_run_train* 2>/dev/null | head -1)
    if [ -z "$LATEST_RUN" ]; then
        echo "ERROR: No training directory found in $RESULTS_ROOT"
        exit 1
    fi
    CKPT_DIR="$LATEST_RUN/checkpoints"
    LATEST_CKPT=$(ls -d "$CKPT_DIR"/*/ 2>/dev/null | sort | tail -1)
    if [ -z "$LATEST_CKPT" ]; then
        echo "ERROR: No checkpoint found in $CKPT_DIR"
        exit 1
    fi
    CKPT="${LATEST_CKPT%/}"
    echo "Auto-detected latest checkpoint: $CKPT"
else
    CKPT="$CKPT_ARG"
fi

if [ ! -d "$CKPT" ]; then
    echo "ERROR: checkpoint directory does not exist: $CKPT"
    exit 1
fi

CKPT="$(cd "$CKPT" && pwd)"

# ==================== Build output path ====================
STEP_NAME=$(basename "$CKPT")
CHECKPOINTS_DIR=$(dirname "$CKPT")
RUN_DIR=$(dirname "$CHECKPOINTS_DIR")
RUN_NAME=$(basename "$RUN_DIR")

EVAL_ROOT="${BASE_DIR}/eval_output"
OUTDIR="${EVAL_ROOT}/${RUN_NAME}/checkpoints/${STEP_NAME}"

# ==================== Configuration ====================
PROMPT_FILE="${BASE_DIR}/eval/prompts/eval_300_zh_en.jsonl"
CONFIG="${BASE_DIR}/configs/config_fused.yaml"
RES="512:512x512"
SYSTEM_TYPE="base"
N_SAMPLES=1
STEPS="${EVAL_STEPS:-50}"
CFG_SCALE="${EVAL_CFG:-4.5}"
TIME_SHIFT="${EVAL_TIME_SHIFT:-6.0}"
SOLVER="${EVAL_SOLVER:-dpm}"
PRECISION=bf16
USE_EMA="--ema"
ENCODE_MODE="fused"
FIXED_SEED=42

# Auto-detect GPUs
if [ -z "${GPU_LIST:-}" ]; then
    N_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
    if [ "$N_GPUS" -eq 0 ]; then
        echo "ERROR: No GPU detected"
        exit 1
    fi
    GPU_LIST=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | paste -sd,)
fi

# ==================== Parse extra arguments ====================
SKIP_FID="--skip_fid"
SKIP_CLIP=""
for arg in "$@"; do
    case "$arg" in
        --no-ema)      USE_EMA="" ;;
        --skip-fid)    SKIP_FID="--skip_fid" ;;
        --with-fid)    SKIP_FID="" ;;
        --skip-clip)   SKIP_CLIP="--skip_clip" ;;
    esac
done

# ==================== Display info ====================
mkdir -p "$OUTDIR"
PROMPT_COUNT=$(wc -l < "$PROMPT_FILE")
echo "================================================================"
echo "  CrownFish T2I Evaluation"
echo "================================================================"
echo "  Checkpoint : $CKPT"
echo "  EMA        : $([ -n "$USE_EMA" ] && echo 'YES' || echo 'NO')"
echo "  Prompts    : $PROMPT_COUNT"
echo "  Resolution : $RES"
echo "  Solver     : $SOLVER, steps=$STEPS, cfg=$CFG_SCALE"
echo "  GPUs       : $GPU_LIST"
echo "  Output     : $OUTDIR"
echo "================================================================"

# ==================== Step 1: Generate images ====================
echo ""
echo "[Step 1/2] Generating images ..."
echo ""

cd "${BASE_DIR}/eval"

python generation/generate_dist.py \
    "$PROMPT_FILE" \
    --ckpt "$CKPT" \
    --outdir "$OUTDIR" \
    --gpus "$GPU_LIST" \
    --resolution "$RES" \
    --encode-mode "$ENCODE_MODE" \
    --system-type "$SYSTEM_TYPE" \
    --solver "$SOLVER" \
    --steps $STEPS \
    --cfg-scale $CFG_SCALE \
    --time-shifting-factor $TIME_SHIFT \
    --precision $PRECISION \
    --n-samples $N_SAMPLES \
    --autoencoder-config "$CONFIG" \
    --skip-grid \
    --flat-output \
    --seed $FIXED_SEED \
    $USE_EMA

cd "$BASE_DIR"

N_IMAGES=$(ls "$OUTDIR"/*.png 2>/dev/null | wc -l)
echo ""
echo "[Step 1/2] Generation complete: $OUTDIR ($N_IMAGES images)"

# ==================== Step 2: Compute metrics ====================
echo ""
echo "[Step 2/2] Computing metrics ..."
echo ""

METRICS_JSON="${OUTDIR}/metrics.json"
METRICS_TXT="${OUTDIR}/metrics.txt"

python "${BASE_DIR}/eval/compute_metrics.py" \
    --generated_dir "$OUTDIR" \
    --prompt_file "$PROMPT_FILE" \
    --clip_model "RN50-quickgelu" \
    --output "$METRICS_JSON" \
    $SKIP_FID \
    $SKIP_CLIP

# Write human-readable metrics
{
    echo "================================================================"
    echo "  CrownFish Evaluation Results"
    echo "================================================================"
    echo "  Checkpoint : $CKPT"
    echo "  Step       : $STEP_NAME"
    echo "  EMA        : $([ -n "$USE_EMA" ] && echo 'YES' || echo 'NO')"
    echo "  Resolution : $RES"
    echo "  Solver     : $SOLVER, steps=$STEPS, cfg=$CFG_SCALE"
    echo "  Images     : $N_IMAGES"
    echo "================================================================"
    echo ""
    if [ -f "$METRICS_JSON" ]; then
        python -c "
import json
with open('$METRICS_JSON') as f:
    d = json.load(f)
for k, v in d.items():
    if isinstance(v, float):
        print(f'  {k:20s} = {v:.6f}')
    else:
        print(f'  {k:20s} = {v}')
"
    fi
    echo ""
    echo "================================================================"
} > "$METRICS_TXT"

echo ""
cat "$METRICS_TXT"
echo ""
echo "  Images  : $OUTDIR"
echo "  Metrics : $METRICS_TXT"
echo "================================================================"
