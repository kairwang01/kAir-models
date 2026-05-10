#!/usr/bin/env bash
# Export a fused safetensors model to GGUF (Q4_K_M by default).
# Requires llama.cpp's convert + quantize tooling.
set -euo pipefail
cd "$(dirname "$0")/.."

SRC="${1:?usage: export_gguf.sh <fused-safetensors-dir> <out-gguf-path> [QTYPE]}"
DST="${2:?missing out-gguf-path}"
QTYPE="${3:-Q4_K_M}"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/src/llama.cpp}"
CONVERT="${CONVERT:-$LLAMA_CPP_DIR/convert_hf_to_gguf.py}"

if [[ ! -f "$CONVERT" ]]; then
  echo "[export_gguf] $CONVERT not found." >&2
  echo "  Set LLAMA_CPP_DIR to your llama.cpp checkout, or set CONVERT to the script path." >&2
  exit 64
fi

if ! command -v llama-quantize >/dev/null 2>&1; then
  echo "[export_gguf] llama-quantize not on PATH; install llama.cpp." >&2
  exit 64
fi

TMP_F16="${DST%.gguf}.f16.gguf"
echo "[export_gguf] convert -> $TMP_F16"
python3 "$CONVERT" "$SRC" --outfile "$TMP_F16" --outtype f16

echo "[export_gguf] quantize $QTYPE -> $DST"
llama-quantize "$TMP_F16" "$DST" "$QTYPE"

echo "[export_gguf] done: $DST"
