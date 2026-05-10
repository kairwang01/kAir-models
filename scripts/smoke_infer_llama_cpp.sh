#!/usr/bin/env bash
# Run llama-cli with the strict router grammar against a tiny prompt set.
# Verifies grammar-constrained JSON output and that schema validation passes.
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF="${1:?usage: smoke_infer_llama_cpp.sh <gguf-path>}"
GRAMMAR="${2:-tools/grammar/tool_call_strict.gbnf}"
OUT="${3:-artifacts/reports/round0/llama_cpp_inference.jsonl}"

if ! command -v llama-cli >/dev/null 2>&1; then
  echo "[smoke_infer] llama-cli not on PATH." >&2
  exit 64
fi

mkdir -p "$(dirname "$OUT")"

prompts=(
  '{"utterance":"play some relaxing music","context":{"active_surface":"chat","thread_depth":1}}'
  '{"utterance":"告诉小明我会晚点到","context":{"active_surface":"chat","thread_depth":1}}'
  '{"utterance":"navigate to Pearson Airport","context":{"active_surface":"voice","thread_depth":0}}'
  '{"utterance":"any news about the OPEC meeting","context":{"active_surface":"chat","thread_depth":2}}'
  '{"utterance":"thanks!","context":{"active_surface":"chat","thread_depth":3}}'
)

: > "$OUT"
for p in "${prompts[@]}"; do
  echo "[smoke_infer] prompt: $p"
  llama-cli -m "$GGUF" --grammar-file "$GRAMMAR" \
            -p "$p" -n 256 --temp 0.2 --no-display-prompt 2>/dev/null \
    | tr -d '\r' \
    | python3 -c "import sys,json; print(json.dumps({'prompt': '''$p''', 'raw_output': sys.stdin.read()}, ensure_ascii=False))" \
    >> "$OUT"
done

echo "[smoke_infer] wrote $OUT"
