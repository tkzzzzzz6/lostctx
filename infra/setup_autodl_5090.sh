#!/usr/bin/env bash
# One-shot vLLM serving environment setup for AutoDL RTX 5090 (32 GB, Blackwell sm_120)
# or any Linux GPU cloud host with a persistent data volume.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
USE_HF_MIRROR="${USE_HF_MIRROR:-1}"
VLLM_USE_MODELSCOPE="${VLLM_USE_MODELSCOPE:-0}"
HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
PREFETCH_14B="${PREFETCH_14B:-0}"
PREFETCH_32B="${PREFETCH_32B:-0}"
SMOKE_URL="${SMOKE_URL:-}"
SMOKE_ONLY=0
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

usage() {
  cat <<'EOF'
Usage: bash infra/setup_autodl_5090.sh [OPTIONS]

Options:
  --prefetch-14b          Download Qwen/Qwen3-14B-FP8 weights into ${DATA_ROOT}/hf_cache
  --prefetch-32b          Download Qwen/Qwen3-32B-AWQ weights into ${DATA_ROOT}/hf_cache
  --smoke-url URL         Run /models + non-greedy enable_thinking=false check against URL
                          (e.g. http://127.0.0.1:8000/v1)
  --smoke-only            Skip installation and run only the --smoke-url check
  -h, --help              Show this help text

Environment overrides:
  DATA_ROOT               Persistent data directory (default: /root/autodl-tmp)
  USE_HF_MIRROR           1 to set HF_ENDPOINT=https://hf-mirror.com (default: 1)
  VLLM_USE_MODELSCOPE     1 to enable ModelScope model downloads (default: 0)
  HF_ENDPOINT             Custom Hugging Face Hub endpoint when USE_HF_MIRROR=1
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefetch-14b)
      PREFETCH_14B=1
      shift
      ;;
    --prefetch-32b)
      PREFETCH_32B=1
      shift
      ;;
    --smoke-url)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --smoke-url requires a URL argument." >&2
        exit 2
      fi
      SMOKE_URL="$2"
      shift 2
      ;;
    --smoke-only)
      SMOKE_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

VENV_DIR="${DATA_ROOT}/venvs/vllm"
ENV_FILE="${DATA_ROOT}/env_vllm.sh"

run_smoke_check() {
  local base_url="$1"
  local py_bin="${VENV_DIR}/bin/python"
  if [[ ! -x "${py_bin}" ]]; then
    py_bin="$(command -v python3 || command -v python)"
  fi
  echo "==> Running vLLM smoke check against ${base_url}"
  SMOKE_BASE_URL="${base_url}" "${py_bin}" - <<'PY'
import json
import os
import sys
import urllib.request

base_url = os.environ["SMOKE_BASE_URL"].rstrip("/")
models_url = f"{base_url}/models"

with urllib.request.urlopen(models_url, timeout=15) as resp:
    data = json.loads(resp.read().decode("utf-8"))

models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
if not models:
    print(f"ERROR: No served models returned from {models_url}: {data}", file=sys.stderr)
    sys.exit(1)

model_id = models[0]
print(f"  /models OK -> served model: {model_id}")

from openai import OpenAI

client = OpenAI(base_url=base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))
completion = client.chat.completions.create(
    model=model_id,
    messages=[{"role": "user", "content": "Reply with exactly OK."}],
    temperature=0.7,
    top_p=0.8,
    max_tokens=32,
    seed=42,
    extra_body={
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    },
)
choice = completion.choices[0]
content = (choice.message.content or "").strip()
print(f"  chat.completions OK -> content={content!r}, usage={completion.usage}")
if "<think>" in content.lower():
    print("ERROR: Thinking tags appeared despite enable_thinking=False!", file=sys.stderr)
    sys.exit(1)
print("  Smoke check PASSED (non-greedy sampling + enable_thinking=False).")
PY
}

if [[ "${SMOKE_ONLY}" -eq 1 ]]; then
  if [[ -z "${SMOKE_URL}" ]]; then
    SMOKE_URL="http://127.0.0.1:8000/v1"
  fi
  if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
  fi
  run_smoke_check "${SMOKE_URL}"
  exit 0
fi

echo "==> [1/6] Checking GPU & CUDA driver via nvidia-smi"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. This script requires an NVIDIA GPU host." >&2
  exit 1
fi

nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
CUDA_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
GPU_INFO="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -n 1 || true)"
echo "  Detected GPU: ${GPU_INFO:-unknown} | Driver CUDA: ${CUDA_VER:-unknown}"

if [[ -n "${CUDA_VER}" ]]; then
  CUDA_MAJOR="${CUDA_VER%%.*}"
  CUDA_MINOR="${CUDA_VER#*.}"
  if echo "${GPU_INFO}" | grep -Eiq '5090|blackwell|12\.0'; then
    if (( CUDA_MAJOR < 12 || (CUDA_MAJOR == 12 && CUDA_MINOR < 8) )); then
      echo "WARNING: Blackwell (sm_120 / RTX 5090) requires CUDA >= 12.8; detected CUDA ${CUDA_VER}." >&2
      echo "WARNING: Switch to a CUDA 12.8+ image or vLLM/PyTorch kernels may fail on sm_120." >&2
    fi
  fi
fi

echo "==> [2/6] Configuring optional AutoDL network acceleration & mirrors"
if [[ -f /etc/network_accelerate ]]; then
  echo "  Sourcing /etc/network_accelerate"
  # shellcheck disable=SC1091
  source /etc/network_accelerate || true
fi

export HF_HOME="${DATA_ROOT}/hf_cache"
export HF_HUB_CACHE="${DATA_ROOT}/hf_cache/hub"
export VLLM_CACHE_ROOT="${DATA_ROOT}/vllm_cache"
export UV_CACHE_DIR="${DATA_ROOT}/uv_cache"
export PIP_CACHE_DIR="${DATA_ROOT}/pip_cache"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER}"

if [[ "${USE_HF_MIRROR}" == "1" ]]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  echo "  Hugging Face mirror enabled: HF_ENDPOINT=${HF_ENDPOINT}"
fi

if [[ "${VLLM_USE_MODELSCOPE}" == "1" ]]; then
  export VLLM_USE_MODELSCOPE="True"
  echo "  ModelScope integration enabled: VLLM_USE_MODELSCOPE=True"
fi

echo "==> [3/6] Creating persistent cache & venv directories under ${DATA_ROOT}"
mkdir -p \
  "${HF_HOME}" \
  "${HF_HUB_CACHE}" \
  "${VLLM_CACHE_ROOT}" \
  "${UV_CACHE_DIR}" \
  "${PIP_CACHE_DIR}" \
  "${DATA_ROOT}/venvs"

echo "==> [4/6] Ensuring uv is installed and creating Python ${PYTHON_VERSION} venv at ${VENV_DIR}"
export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi
uv --version

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
fi

PKGS=(
  "vllm>=0.8.5"
  "huggingface_hub[cli]"
  "hf_transfer"
  "openai"
)
if [[ "${VLLM_USE_MODELSCOPE}" == "True" || "${VLLM_USE_MODELSCOPE}" == "1" ]]; then
  PKGS+=("modelscope")
fi

echo "  Installing packages into ${VENV_DIR}: ${PKGS[*]}"
uv pip install --python "${VENV_DIR}/bin/python" --upgrade "${PKGS[@]}"

echo "==> [5/6] Writing persistent environment script ${ENV_FILE}"
cat > "${ENV_FILE}" <<EOF
# Generated by infra/setup_autodl_5090.sh
export DATA_ROOT="${DATA_ROOT}"
export HF_HOME="${HF_HOME}"
export HF_HUB_CACHE="${HF_HUB_CACHE}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT}"
export UV_CACHE_DIR="${UV_CACHE_DIR}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER}"
EOF

if [[ "${USE_HF_MIRROR}" == "1" ]]; then
  echo "export HF_ENDPOINT=\"${HF_ENDPOINT}\"" >> "${ENV_FILE}"
fi
if [[ "${VLLM_USE_MODELSCOPE}" == "True" || "${VLLM_USE_MODELSCOPE}" == "1" ]]; then
  echo "export VLLM_USE_MODELSCOPE=\"True\"" >> "${ENV_FILE}"
fi
echo "export PATH=\"${VENV_DIR}/bin:\${PATH}\"" >> "${ENV_FILE}"

echo "==> [6/6] Verifying PyTorch, CUDA, compute capability, and vLLM"
"${VENV_DIR}/bin/python" - <<'PY'
import sys
import torch
import vllm

print(f"  Python          : {sys.version.split()[0]}")
print(f"  PyTorch         : {torch.__version__}")
print(f"  Torch CUDA      : {torch.version.cuda}")
print(f"  CUDA available  : {torch.cuda.is_available()}")
print(f"  vLLM            : {vllm.__version__}")
if torch.cuda.is_available():
    idx = 0
    props = torch.cuda.get_device_properties(idx)
    cc = f"sm_{props.major}{props.minor}"
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"  Device 0        : {props.name} ({vram_gb:.1f} GB, {cc})")
    arches = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
    print(f"  Torch arch list : {' '.join(arches) if arches else 'n/a'}")
    if props.major >= 12 and arches and not any("120" in a for a in arches):
        print("  WARNING: PyTorch build does not list sm_120; upgrade to a CUDA 12.8+ PyTorch/vLLM wheel.", file=sys.stderr)
PY

if [[ "${PREFETCH_14B}" == "1" ]]; then
  echo "==> Prefetching Qwen/Qwen3-14B-FP8 into ${HF_HOME}"
  "${VENV_DIR}/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-14B-FP8'))"
fi

if [[ "${PREFETCH_32B}" == "1" ]]; then
  echo "==> Prefetching Qwen/Qwen3-32B-AWQ into ${HF_HOME}"
  "${VENV_DIR}/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-32B-AWQ'))"
fi

if [[ -n "${SMOKE_URL}" ]]; then
  run_smoke_check "${SMOKE_URL}"
fi

echo "==> Setup complete. Source ${ENV_FILE} or launch:"
echo "    bash infra/rtx5090_vllm_14b_fp8.sh"
echo "    bash infra/rtx5090_vllm_32b.sh"
