#!/usr/bin/env bash
# Serve Qwen/Qwen3-32B-AWQ (awq_marlin, float16, 16k context) on a single A100 40GB GPU
# for the S2 open-weight executor subset.
# NOTE: Qwen3 model card warns against greedy decoding; callers must use fixed-seed sampling
# with thinking disabled (enable_thinking=false). Requires vllm>=0.8.5.
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
MODEL_REVISION="${MODEL_REVISION:-main}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

exec vllm serve "${MODEL_ID}" \
  --revision "${MODEL_REVISION}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --quantization awq_marlin \
  --dtype float16 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --served-model-name "Qwen/Qwen3-32B-AWQ"
