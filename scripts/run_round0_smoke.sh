#!/usr/bin/env bash
# Round 0 smoke test: full data -> validate -> pack -> (train | mock) -> eval -> gate -> report.
# One-command exec. Detects mlx-lm + llama.cpp; if absent, falls back to mock predictions
# so the eval/gate chain still produces a deterministic PASS/FAIL.

set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

PY=${PYTHON:-python3}
SEED=${SEED:-42}
DATASET_SOURCE=${ROUND0_DATASET_SOURCE:-synthetic}
PRED_IS_MOCK=1
READINESS_EXIT=0

if [[ "$DATASET_SOURCE" == "runtime" ]]; then
  STEP_BUILD="1/6"
  STEP_PRED="2/6"
  STEP_ROUTER="3/6"
  STEP_CALIB="4/6"
  STEP_GATE="5/6"
  STEP_READINESS="6/6"
else
  STEP_BUILD="1/7"
  STEP_VALIDATE="2/7"
  STEP_PACK="3/7"
  STEP_PRED="4/7"
  STEP_ROUTER="5/7"
  STEP_CALIB="6/7"
  STEP_GATE="7/7"
fi

if [[ "$DATASET_SOURCE" == "runtime" ]]; then
  RUNTIME_MANIFEST=${RUNTIME_MANIFEST:-"$ROOT/configs/runtime/phase1_closure_runtime_round0.yaml"}
  RUNTIME_READINESS_CONFIG=${RUNTIME_READINESS_CONFIG:-"$ROOT/configs/eval/runtime_training_readiness.yaml"}
  PROC_ROOT=${ROUND0_PROC_ROOT:-"$ROOT/data/processed/runtime_round0"}
  BASELINE_VERSION=$($PY - "$RUNTIME_MANIFEST" <<'PY'
import sys, yaml
from pathlib import Path
manifest = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(manifest["baseline_artifact_version"])
PY
)
  PROC="$PROC_ROOT/$BASELINE_VERSION"
  ART=${ROUND0_ART_DIR:-"$ROOT/artifacts/reports/round0_runtime"}
  mkdir -p "$PROC_ROOT" "$ART"

  echo "===[${STEP_BUILD}] build runtime-derived round-0 bundle ==="
  $PY scripts/build_runtime_round0_bundle.py \
      --manifest "$RUNTIME_MANIFEST" \
      --out-root "$PROC_ROOT" \
      --seed "$SEED"
  VAL_REPORT="$PROC/validation_report.json"
  STATS_FILE="$PROC/dataset_stats.json"
  EVAL_TRUTH="$PROC/runtime_rows_all.jsonl"
  GATE_CONFIG="configs/eval/offline_gate_runtime.yaml"
  RUNTIME_READINESS_REPORT="$ART/runtime_training_readiness.json"
else
  RAW="$ROOT/data/raw/synthetic"
  PROC="$ROOT/data/processed"
  ART="$ROOT/artifacts/reports/round0"
  mkdir -p "$RAW" "$PROC" "$ART"

  echo "===[${STEP_BUILD}] generate 4 V1 datasets ==="
  $PY scripts/generate_dataset.py --kind easy      --n 1000 --seed $SEED       --out "$RAW/synthetic_easy.jsonl"
  $PY scripts/generate_dataset.py --kind mixed     --n 1500 --seed $((SEED+1)) --out "$RAW/synthetic_mixed.jsonl"
  $PY scripts/generate_dataset.py --kind hardcases --n 500  --seed $((SEED+2)) --out "$RAW/hard_cases.jsonl"
  $PY scripts/generate_dataset.py --kind balance   --n 1000 --seed $((SEED+3)) --out "$RAW/tool_specific_balance.jsonl"

  echo "===[${STEP_VALIDATE}] validate jsonl against router_sample.schema.json ==="
  $PY scripts/validate_jsonl.py \
      "$RAW/synthetic_easy.jsonl" "$RAW/synthetic_mixed.jsonl" \
      "$RAW/hard_cases.jsonl"     "$RAW/tool_specific_balance.jsonl" \
      --report "$ART/validation_report.json"

  echo "===[${STEP_PACK}] pack train/dev/test with stats ==="
  $PY scripts/pack_round_data.py \
      --easy "$RAW/synthetic_easy.jsonl" --mixed "$RAW/synthetic_mixed.jsonl" \
      --hardcases "$RAW/hard_cases.jsonl" --balance "$RAW/tool_specific_balance.jsonl" \
      --out-dir "$PROC" \
      --stats-out "$PROC/dataset_stats.json" \
      --train 0.8 --dev 0.1 --test 0.1 --seed $SEED
  VAL_REPORT="$ART/validation_report.json"
  STATS_FILE="$PROC/dataset_stats.json"
  EVAL_TRUTH="$PROC/dev.jsonl"
  GATE_CONFIG="configs/eval/offline_gate.yaml"
fi

echo "===[${STEP_PRED}] obtain predictions ==="
HAVE_MLX=0; HAVE_LLAMA=0
$PY -c "import mlx_lm" >/dev/null 2>&1 && HAVE_MLX=1
command -v llama-cli >/dev/null 2>&1 && HAVE_LLAMA=1

PRED="$PROC/round0_predictions.jsonl"
PRED_SOURCE="mock_${DATASET_SOURCE}"
if [[ "$HAVE_MLX" == "1" && "$HAVE_LLAMA" == "1" && -x scripts/_train_round0_real.sh ]]; then
  echo "  mlx-lm AND llama-cli detected; running real Round 0 training + inference."
  bash scripts/_train_round0_real.sh "$PROC" "$PRED" "$ART"
  PRED_SOURCE="real_round0_functiongemma_270m"
  PRED_IS_MOCK=0
else
  echo "  mlx-lm or llama-cli missing; emitting MOCK predictions to validate the chain."
  echo "    HAVE_MLX=$HAVE_MLX HAVE_LLAMA=$HAVE_LLAMA"
  $PY scripts/mock_predictions.py --truth "$EVAL_TRUTH" --out "$PRED" --noise 0.05 --seed $SEED
fi

echo "===[${STEP_ROUTER}] eval router metrics ==="
$PY scripts/eval_router_metrics.py \
    --predictions "$PRED" --truth "$EVAL_TRUTH" \
    --report "$ART/router_metrics.json"

echo "===[${STEP_CALIB}] eval calibration ==="
$PY scripts/eval_calibration.py \
    --predictions "$PRED" --truth "$EVAL_TRUTH" \
    --report "$ART/calibration.json" --bins 10

echo "===[${STEP_GATE}] gate ==="
$PY scripts/gate_round.py \
    --config "$GATE_CONFIG" \
    --router "$ART/router_metrics.json" \
    --calibration "$ART/calibration.json" \
    --out "$ART/gate_decision.json" \
  || GATE_EXIT=$?
GATE_EXIT=${GATE_EXIT:-0}

if [[ "$DATASET_SOURCE" == "runtime" ]]; then
  echo "===[${STEP_READINESS}] runtime training readiness ==="
  $PY scripts/eval_runtime_readiness.py \
      --config "$RUNTIME_READINESS_CONFIG" \
      --manifest "$RUNTIME_MANIFEST" \
      --bundle-dir "$PROC" \
      --router-report "$ART/router_metrics.json" \
      --out "$RUNTIME_READINESS_REPORT" \
    || READINESS_EXIT=$?
fi

# Compose the final fixed-format Round 0 report.
$PY - <<PY
import json, pathlib
art = pathlib.Path("$ART"); proc = pathlib.Path("$PROC")
def _load(p):
    p = pathlib.Path(p)
    return json.loads(p.read_text()) if p.exists() else None
router = _load(art/"router_metrics.json") or {}
calib  = _load(art/"calibration.json") or {}
gate   = _load(art/"gate_decision.json") or {}
val    = _load("$VAL_REPORT") or {}
stats  = _load("$STATS_FILE") or {}
runtime_readiness = _load(art/"runtime_training_readiness.json") if "$DATASET_SOURCE" == "runtime" else None
gate_all_pass = bool(gate.get("all_pass"))
readiness_all_pass = runtime_readiness.get("training_readiness_pass", {}).get("all_pass") if runtime_readiness else None
plumbing_all_pass = runtime_readiness.get("plumbing_pass", {}).get("all_pass") if runtime_readiness else None
overall_gate_pass = gate_all_pass if runtime_readiness is None else bool(gate_all_pass and plumbing_all_pass and readiness_all_pass)
report = {
    "dataset_source": "$DATASET_SOURCE",
    "eval_truth_file": "$EVAL_TRUTH",
    "training_input_scale": {
        "datasets": {k: v["total"] for k, v in stats.get("per_dataset", {}).items()},
        "after_dedup": stats.get("total_after_dedup"),
        "splits": {k: v["total"] for k, v in stats.get("splits", {}).items()},
    },
    "schema_valid_rate": (1.0 - (val.get("failed", 0) / val.get("total", 1))) if val.get("total") else None,
    "tool_accuracy":          router.get("tool_accuracy"),
    "per_tool_macro_f1":      router.get("per_tool_macro_f1"),
    "clarification_precision": router.get("clarification_precision"),
    "clarification_recall":    router.get("clarification_recall"),
    "json_validity":           router.get("json_validity"),
    "ece":                     calib.get("ece"),
    "prediction_source":       "$PRED_SOURCE",
    "gguf_export_success":     False,
    "llama_cpp_inference_success": False,
    "gate": {
        "all_pass": overall_gate_pass,
        "smoke_pass": gate_all_pass,
        "n_smoke_gates": len(gate.get("gates", [])),
        "runtime_plumbing_pass": plumbing_all_pass,
        "runtime_training_readiness_pass": readiness_all_pass,
    },
    "current_real_gaps": [
        ("mlx-lm not installed; real round-0 training was not run; predictions are MOCK." if "$PRED_IS_MOCK" == "1" else None),
        ("llama-cli not on PATH; GGUF export and grammar-decoded inference not exercised." if "$PRED_IS_MOCK" == "1" else None),
    ],
}
report["current_real_gaps"] = [g for g in report["current_real_gaps"] if g]
if runtime_readiness:
    report["runtime_dataset_readiness"] = {
        "baseline_artifact_version": runtime_readiness.get("baseline_artifact_version"),
        "policy_version": runtime_readiness.get("policy_version"),
        "sessions_total": runtime_readiness.get("sessions_total"),
        "rows_total": runtime_readiness.get("rows_total"),
        "per_tool_coverage": runtime_readiness.get("per_tool_coverage"),
        "mapped_terminal_outcome_distribution": runtime_readiness.get("mapped_terminal_outcome_distribution"),
        "feedback_coverage_count": runtime_readiness.get("feedback_coverage_count"),
        "execution_return_coverage_count": runtime_readiness.get("execution_return_coverage_count"),
        "clarification_resolved_count": runtime_readiness.get("clarification_resolved_count"),
    }
(art/"round0_smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2))
PY

echo
echo "round0 report: $ART/round0_smoke_report.json"
FINAL_EXIT=0
if [[ "$GATE_EXIT" != "0" || "$READINESS_EXIT" != "0" ]]; then
  FINAL_EXIT=1
fi
exit ${FINAL_EXIT}
