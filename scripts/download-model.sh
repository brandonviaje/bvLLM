#!/usr/bin/env bash
# Download a small instruct model for llama.cpp.
set -euo pipefail
cd "$(dirname "$0")/.."

URL="${MODEL_URL:-https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
OUT="models/$(basename "$URL")"

mkdir -p models
if [[ -f "$OUT" ]]; then
  echo "already downloaded: $OUT"
  exit 0
fi
curl -fL --progress-bar -o "$OUT.part" "$URL"
mv "$OUT.part" "$OUT"
echo "saved $OUT"
