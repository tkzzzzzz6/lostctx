#!/usr/bin/env bash
# Serve Qwen/Qwen3-14B in BF16 on a single A100 40GB GPU for the S1 open-weight write backbone.
# Requires vllm>=0.8.5. Expose locally via SSH port forwarding to 127.0.0.1:8000.
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-14B}"
MODEL_REVISION="${MODEL_REVISION:-main}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

exec vllm serve "${MODEL_ID}" \
  --revision "${MODEL_REVISION}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --served-model-name "Qwen/Qwen3-14B"
