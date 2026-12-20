#!/usr/bin/env bash
# Runs N llama.cpp servers on ports 9001 and up (NGL=99 puts every layer on the GPU); README shows how to build it.
set -euo pipefail
cd "$(dirname "$0")/.."

N="${N:-3}"
BASE_PORT="${BASE_PORT:-9001}"
MODEL="${MODEL:-models/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
THREADS="${THREADS:-4}"   # CPU threads per replica: keep N × THREADS at or below your core count
NGL="${NGL:-0}"           # layers offloaded to the GPU (0 = CPU only)
SLOTS="${SLOTS:-4}"       # requests each replica runs at once
CTX="${CTX:-32768}"       # total context per replica, shared by its slots
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"

[[ -f "$MODEL" ]] || { echo "missing $MODEL: run ./scripts/download-model.sh" >&2; exit 1; }
command -v "$LLAMA_SERVER" >/dev/null || { echo "llama-server not found: set LLAMA_SERVER=/path/to/llama-server" >&2; exit 1; }

mkdir -p logs
trap 'kill 0' EXIT   # ctrl + C stops every replica
for ((i = 0; i < N; i++)); do
  port=$((BASE_PORT + i))
  "$LLAMA_SERVER" -m "$MODEL" --host 127.0.0.1 --port "$port" \
    -t "$THREADS" -ngl "$NGL" -np "$SLOTS" -c "$CTX" --metrics \
    > "logs/llama-$port.log" 2>&1 &
  echo "replica $i on :$port (log: logs/llama-$port.log)"
done
wait
