#!/usr/bin/env bash
# Serve BAAI/bge-m3 dense embeddings (1024-dim, CLS pooling + L2 normalization, FP16 on CUDA)
# via an OpenAI-compatible HTTP server bound strictly to 127.0.0.1:8001.
# Runs directly inside the existing vLLM virtual environment (${DATA_ROOT}/venvs/vllm)
# alongside Qwen3-14B-FP8 or Qwen3-32B-AWQ (~1.2 GiB VRAM footprint).
#
# Expose locally via SSH port forwarding (never bind 0.0.0.0 publicly):
#   ssh -N -L <local-emb-port>:127.0.0.1:8001 -p <ssh-port> <user>@<cloud-host>
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
if [[ -f "${DATA_ROOT}/env_vllm.sh" ]]; then
  # shellcheck disable=SC1090
  source "${DATA_ROOT}/env_vllm.sh"
fi

if [[ -z "${VIRTUAL_ENV:-}" && -f "${DATA_ROOT}/venvs/vllm/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "${DATA_ROOT}/venvs/vllm/bin/activate"
fi

export HF_HOME="${HF_HOME:-${DATA_ROOT}/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TMPDIR="${TMPDIR:-${DATA_ROOT}/tmp}"
mkdir -p "${TMPDIR}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SERVER_PY:-}" && -f "${SERVER_PY}" ]]; then
  TARGET_PY="${SERVER_PY}"
elif [[ -f "${SCRIPT_DIR}/serve_bge_m3_gpu.py" ]]; then
  TARGET_PY="${SCRIPT_DIR}/serve_bge_m3_gpu.py"
elif [[ -f "${DATA_ROOT}/serve_bge_m3_gpu.py" ]]; then
  TARGET_PY="${DATA_ROOT}/serve_bge_m3_gpu.py"
else
  echo "ERROR: serve_bge_m3_gpu.py not found in ${SCRIPT_DIR} or ${DATA_ROOT}." >&2
  exit 1
fi

export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-8001}"
export MODEL_ID="${MODEL_ID:-BAAI/bge-m3}"
export MODEL_REVISION="${MODEL_REVISION:-5617a9f61b028005a4858fdac845db406aefb181}"
export DTYPE="${DTYPE:-float16}"
export DEVICE="${DEVICE:-cuda}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export MAX_LENGTH="${MAX_LENGTH:-8192}"
export EMBEDDING_DIM="${EMBEDDING_DIM:-1024}"

DEFAULT_LOCAL_MODEL="${DATA_ROOT}/hf_cache/BAAI--bge-m3"
if [[ -z "${MODEL_PATH:-}" && -d "${DEFAULT_LOCAL_MODEL}" ]]; then
  export MODEL_PATH="${DEFAULT_LOCAL_MODEL}"
fi

exec python "${TARGET_PY}"
