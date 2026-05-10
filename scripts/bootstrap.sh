#!/usr/bin/env bash
# Bootstrap a Python env for kAir_models. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python3}
PIP="$PYTHON -m pip"

echo "[bootstrap] python: $($PYTHON --version)"

# Required at all times (zero-LLM Round 0 chain).
$PIP install --user --quiet pyyaml jsonschema

# Required to actually train Round 0 on Apple Silicon.
# Comment out if you only want to exercise the data + eval chain.
if [[ "${KAIR_INSTALL_TRAINING:-0}" == "1" ]]; then
  $PIP install --user --quiet mlx-lm transformers accelerate peft trl sentencepiece
fi

# Required to convert and run GGUF.
# Expect llama.cpp built from source; we only check the binaries here.
if ! command -v llama-cli >/dev/null 2>&1; then
  echo "[bootstrap] llama-cli not on PATH. Install llama.cpp:"
  echo "  brew install llama.cpp           # macOS quick path"
  echo "  # or build from source: https://github.com/ggml-org/llama.cpp"
fi

echo "[bootstrap] done."
