#!/usr/bin/env bash
# Serve Qwen/Qwen3-14B-FP8 (block-wise FP8, ~15.2 GiB weights + ~13 GiB KV cache)
# on a single RTX 4080 32 GB (Ada Lovelace, sm_89, CUDA >= 12.8) for the S1 open-weight write backbone.
# NOTE:
# - Ada sm_89 natively supports FP8 Tensor Cores (Triton W8A8 block-FP8 in vLLM >= 0.8.5; verified on vLLM 0.11.0).
# - All caches (HF_HOME, VLLM_CACHE_ROOT, UV_CACHE_DIR, PIP_CACHE_DIR) live under DATA_ROOT (default: /root/autodl-tmp).
# - Qwen3 model card warns against greedy decoding and recommends thinking disabled (enable_thinking=false)
#   for non-reasoning tasks; callers should pass fixed-seed non-greedy sampling (temperature=0.7, top_p=0.8,
#   top_k=20, seed=42) and chat_template_kwargs={"enable_thinking": false}. If ${DATA_ROOT}/qwen3_no_think.jinja
#   is present, it defaults enable_thinking=false for OpenAI-compatible SDKs that cannot pass chat_template_kwargs.
# - Binds strictly to 127.0.0.1; expose locally via SSH port forwarding (never bind 0.0.0.0 publicly).
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
if [[ -f "${DATA_ROOT}/env_vllm.sh" ]]; then
  # shellcheck disable=SC1090
  source "${DATA_ROOT}/env_vllm.sh"
fi

export HF_HOME="${HF_HOME:-${DATA_ROOT}/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${DATA_ROOT}/vllm_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${DATA_ROOT}/uv_cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${DATA_ROOT}/pip_cache}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-14B-FP8}"
MODEL_REVISION="${MODEL_REVISION:-9a283b4a5efbc09ce247e0ae5b02b744739e525a}"
MODEL_PATH="${MODEL_PATH:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen3-14B-FP8}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${DATA_ROOT}/qwen3_no_think.jinja}"
OVERRIDE_GEN_CFG="${OVERRIDE_GEN_CFG:-{\"temperature\": 0.7, \"top_p\": 0.8, \"top_k\": 20}}"

ARGS=()
if [[ -n "${MODEL_PATH}" && -d "${MODEL_PATH}" ]]; then
  TARGET_MODEL="${MODEL_PATH}"
else
  TARGET_MODEL="${MODEL_ID}"
  ARGS+=(--revision "${MODEL_REVISION}")
fi

if [[ -n "${CHAT_TEMPLATE}" && -f "${CHAT_TEMPLATE}" ]]; then
  ARGS+=(--chat-template "${CHAT_TEMPLATE}")
fi

if [[ -n "${OVERRIDE_GEN_CFG}" ]]; then
  ARGS+=(--override-generation-config "${OVERRIDE_GEN_CFG}")
fi

exec vllm serve "${TARGET_MODEL}" \
  "${ARGS[@]}" \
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
