#!/usr/bin/env bash
# Serve Qwen/Qwen3-32B-AWQ (~18.0 GiB weights) on a single RTX 4080 32 GB (Ada Lovelace, sm_89, CUDA >= 12.8)
# for the S2 open-weight executor subset.
# NOTE:
# - Default QUANTIZATION=awq_marlin + --dtype float16 is mature on Ada sm_89 (verified on vLLM 0.11.0);
#   override QUANTIZATION=awq if needed.
# - All caches (HF_HOME, VLLM_CACHE_ROOT, UV_CACHE_DIR, PIP_CACHE_DIR, TMPDIR) live under DATA_ROOT
#   (default: /root/autodl-tmp).
# - Default KV_CACHE_DTYPE=auto keeps exact FP16 KV parity with 5090/A100 (~7.1 GiB KV at 0.88
#   utilization ≈ ~29k tokens; with prefix caching, 6 concurrent WorkSuite episodes fit easily).
# - Override KV_CACHE_DTYPE=fp8 MAX_NUM_SEQS=10 to double KV cache capacity (~58k tokens)
#   or lower GPU_MEMORY_UTILIZATION=0.85 if an expanded-VRAM 32 GB card shows thermal/memory instability.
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
export TMPDIR="${TMPDIR:-${DATA_ROOT}/tmp}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B-AWQ}"
MODEL_REVISION="${MODEL_REVISION:-0499c3ac83fdef8810b907a23894ba91e95eddd8}"
MODEL_PATH="${MODEL_PATH:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
QUANTIZATION="${QUANTIZATION:-awq_marlin}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-6}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen3-32B-AWQ}"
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
