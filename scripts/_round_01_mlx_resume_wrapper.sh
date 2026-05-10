#!/usr/bin/env bash
# Round-1 MLX resume wrapper.
#
# Runs:
#   1. scripts/round_01_mlx_train.py with --resume-from-ckpt (step_00400)
#      and --resume-at-step 400 to reach 600/600.
#   2. On train exit==0: scripts/round_01_mlx_posttrain_gate.py
#
# Designed to be detached from the Claude Code harness via
#   nohup setsid bash scripts/_round_01_mlx_resume_wrapper.sh < /dev/null &
# so a harness restart does NOT cascade-kill the training child again.
set -o pipefail

ROOT="/Users/kair/Projects/kAir_models"
cd "$ROOT"

PY=".venv/bin/python"
RECIPE="configs/training/round_01_mps_safe_recipe.yaml"
CKPT="checkpoints/qwen35_08b_rounds/round_01/checkpoints/step_00400_adapters.safetensors"
RESUME_AT=400

LOG_DIR="artifacts/reports/training"
mkdir -p "$LOG_DIR"
TRAIN_LOG="$LOG_DIR/round_01_mlx_train.resume.log"
GATE_LOG="$LOG_DIR/round_01_mlx_posttrain_gate.log"
WRAP_LOG="$LOG_DIR/round_01_mlx_resume_wrapper.log"

{
  echo "=== resume wrapper starting $(date -u +%FT%TZ) ==="
  echo "pid=$$ sid=$(ps -o sid= -p $$ | tr -d ' ')"
  echo "cwd=$PWD"
  echo "python=$($PY --version)"
  echo "recipe=$RECIPE"
  echo "resume_from=$CKPT"
  echo "resume_at_step=$RESUME_AT"
  echo "train_log=$TRAIN_LOG"
  echo "gate_log=$GATE_LOG"

  echo "--- phase 1: training ---"
  $PY -u scripts/round_01_mlx_train.py \
    --recipe "$RECIPE" \
    --ckpt-every 50 \
    --resume-from-ckpt "$CKPT" \
    --resume-at-step "$RESUME_AT" \
    > "$TRAIN_LOG" 2>&1
  TRAIN_RC=$?
  echo "train_rc=$TRAIN_RC"

  if [ $TRAIN_RC -ne 0 ]; then
    echo "=== training failed (rc=$TRAIN_RC); SKIPPING post-train gate ==="
    echo "=== resume wrapper ending $(date -u +%FT%TZ) ==="
    exit $TRAIN_RC
  fi

  echo "--- phase 2: post-train gate ---"
  $PY -u scripts/round_01_mlx_posttrain_gate.py > "$GATE_LOG" 2>&1
  GATE_RC=$?
  echo "gate_rc=$GATE_RC"

  echo "=== resume wrapper ending $(date -u +%FT%TZ) ==="
  exit $GATE_RC
} > "$WRAP_LOG" 2>&1
