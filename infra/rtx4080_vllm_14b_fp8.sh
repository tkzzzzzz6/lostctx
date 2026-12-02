#!/usr/bin/env bash
# Serve Qwen/Qwen3-14B-FP8 (block-wise FP8, ~15.2 GiB weights + ~11 GiB KV cache)
# on a single RTX 4080 32 GB (Ada Lovelace, sm_89) for the S1 open-weight write backbone.
# NOTE:
# - Ada sm_89 natively supports FP8 Tensor Cores (Triton W8A8 block-FP8 in vLLM >= 0.8.5).
# - Default GPU_MEMORY_UTILIZATION=0.88 leaves modest headroom for expanded-VRAM 32 GB cards
#   while still providing ~10.8 GiB KV cache (~70k FP16 tokens at 160 KiB/token).
# - Qwen3 model card warns against greedy decoding; callers must use fixed-seed sampling
#   with thinking disabled (enable_thinking=false). Expose locally via SSH tunnel to 127.0.0.1:8000.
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
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen3-14B-FP8}"

exec vllm serve "${MODEL_ID}" \
  --revision "${MODEL_REVISION}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype auto \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --served-model-name "${SERVED_MODEL_NAME}"
