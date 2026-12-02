#!/usr/bin/env bash
# Serve Qwen/Qwen3-14B-FP8 (native Blackwell FP8, ~15 GB weights + ~14 GB KV cache)
# on a single RTX 5090 (32 GB, sm_120) for the S1 open-weight write backbone.
# Requires vllm>=0.8.5 and CUDA>=12.8. Expose locally via SSH tunnel to 127.0.0.1:8000.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
if [[ -f "${DATA_ROOT}/env_vllm.sh" ]]; then
  # shellcheck disable=SC1090
  source "${DATA_ROOT}/env_vllm.sh"
fi

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-14B-FP8}"
MODEL_REVISION="${MODEL_REVISION:-main}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen3-14B-FP8}"

exec vllm serve "${MODEL_ID}" \
  --revision "${MODEL_REVISION}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype auto \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --served-model-name "${SERVED_MODEL_NAME}"
