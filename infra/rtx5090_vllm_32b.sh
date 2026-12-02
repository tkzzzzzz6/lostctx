#!/usr/bin/env bash
# Serve Qwen/Qwen3-32B-AWQ on a single RTX 5090 (32 GB, Blackwell sm_120)
# for the S2 open-weight executor subset.
# NOTE:
# - Default QUANTIZATION=awq_marlin; override QUANTIZATION=awq if Marlin hits a kernel issue.
# - Set KV_CACHE_DTYPE=fp8 to roughly double Blackwell KV cache capacity under concurrency.
# - Qwen3 model card warns against greedy decoding; callers must use fixed-seed sampling
#   with thinking disabled (enable_thinking=false). Requires vllm>=0.8.5 and CUDA>=12.8.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
if [[ -f "${DATA_ROOT}/env_vllm.sh" ]]; then
  # shellcheck disable=SC1090
  source "${DATA_ROOT}/env_vllm.sh"
fi

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
MODEL_REVISION="${MODEL_REVISION:-main}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
QUANTIZATION="${QUANTIZATION:-awq_marlin}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen3-32B-AWQ}"

exec vllm serve "${MODEL_ID}" \
  --revision "${MODEL_REVISION}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --quantization "${QUANTIZATION}" \
  --dtype float16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --served-model-name "${SERVED_MODEL_NAME}"
