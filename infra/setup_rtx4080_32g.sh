#!/usr/bin/env bash
# One-shot vLLM serving environment setup for RTX 4080 32 GB (Ada Lovelace, sm_89)
# or any Linux GPU host with a 32 GB Ada GPU and a persistent data volume.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
USE_HF_MIRROR="${USE_HF_MIRROR:-1}"
VLLM_USE_MODELSCOPE="${VLLM_USE_MODELSCOPE:-0}"
HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
PREFETCH_14B="${PREFETCH_14B:-0}"
PREFETCH_32B="${PREFETCH_32B:-0}"
SMOKE_URL="${SMOKE_URL:-}"
SMOKE_ONLY=0
STRESS_COUNT="${STRESS_COUNT:-1}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

usage() {
  cat <<'EOF'
Usage: bash infra/setup_rtx4080_32g.sh [OPTIONS]

Options:
  --prefetch-14b          Download Qwen/Qwen3-14B-FP8 weights (~15.2 GiB) into ${DATA_ROOT}/hf_cache
  --prefetch-32b          Download Qwen/Qwen3-32B-AWQ weights (~18.0 GiB) into ${DATA_ROOT}/hf_cache
  --smoke-url URL         Run /models + non-greedy enable_thinking=false check against URL
                          (e.g. http://127.0.0.1:8000/v1)
  --smoke-only            Skip installation and run only the --smoke-url check
  --stress-count N        Number of sequential requests during --smoke-url check (default: 1;
                          use e.g. 10 to burn-in check 32 GB expanded-VRAM stability)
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
    --stress-count)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --stress-count requires an integer argument." >&2
        exit 2
      fi
      STRESS_COUNT="$2"
      shift 2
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
  local stress_n="$2"
  local py_bin="${VENV_DIR}/bin/python"
  if [[ ! -x "${py_bin}" ]]; then
    py_bin="$(command -v python3 || command -v python)"
  fi
  echo "==> Running vLLM smoke check against ${base_url} (requests=${stress_n})"
  SMOKE_BASE_URL="${base_url}" SMOKE_STRESS_N="${stress_n}" "${py_bin}" - <<'PY'
import json
import os
import sys
import time
import urllib.request

base_url = os.environ["SMOKE_BASE_URL"].rstrip("/")
stress_n = max(1, int(os.environ.get("SMOKE_STRESS_N", "1")))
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
t0 = time.monotonic()
for idx in range(stress_n):
    prompt = "Reply with exactly OK." if idx == 0 else (
        f"Check #{idx + 1}: Summarize in one short sentence that team meeting notes "
        f"record a proposal, not an approved decision. End with OK."
    )
    completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        top_p=0.8,
        max_tokens=48,
        seed=42 + idx,
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    choice = completion.choices[0]
    content = (choice.message.content or "").strip()
    if not content:
        print(f"ERROR: Empty completion at request #{idx + 1}.", file=sys.stderr)
        sys.exit(1)
    if "<think>" in content.lower():
        print(f"ERROR: Thinking tags appeared at request #{idx + 1} despite enable_thinking=False!", file=sys.stderr)
        sys.exit(1)
    if idx == 0 or idx == stress_n - 1:
        print(f"  req {idx + 1}/{stress_n} OK -> content={content!r}, usage={completion.usage}")

elapsed = time.monotonic() - t0
print(f"  Smoke check PASSED ({stress_n} request(s) in {elapsed:.1f}s; non-greedy sampling + enable_thinking=False).")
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
  run_smoke_check "${SMOKE_URL}" "${STRESS_COUNT}"
  exit 0
fi

echo "==> [1/6] Checking RTX 4080 32 GB GPU, VRAM, compute capability & CUDA driver"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. This script requires an NVIDIA GPU host." >&2
  exit 1
fi

nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
CUDA_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs || true)"
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | xargs || true)"
COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | xargs || true)"
echo "  Detected GPU: ${GPU_NAME:-unknown} | VRAM: ${VRAM_MIB:-unknown} MiB | CC: ${COMPUTE_CAP:-unknown} | Driver CUDA: ${CUDA_VER:-unknown}"

if [[ "${VRAM_MIB}" =~ ^[0-9]+$ ]] && (( VRAM_MIB < 30000 )); then
  echo "WARNING: Detected ${VRAM_MIB} MiB VRAM (< 30,000 MiB). Stock RTX 4080 is 16 GB;" >&2
  echo "WARNING: Qwen3-32B-AWQ (~18.0 GiB weights) + 16k KV cache requires a 32 GB card." >&2
fi

if [[ -n "${CUDA_VER}" ]]; then
  CUDA_MAJOR="${CUDA_VER%%.*}"
  CUDA_MINOR="${CUDA_VER#*.}"
  if (( CUDA_MAJOR < 12 || (CUDA_MAJOR == 12 && CUDA_MINOR < 4) )); then
    echo "WARNING: Ada Lovelace (sm_89) with vLLM >= 0.8.5 recommends CUDA >= 12.4; detected CUDA ${CUDA_VER}." >&2
  fi
fi

echo "==> [2/6] Configuring optional AutoDL network acceleration, mirrors & checking disk space"
if [[ -f /etc/network_accelerate ]]; then
  echo "  Sourcing /etc/network_accelerate"
  # shellcheck disable=SC1091
  source /etc/network_accelerate || true
fi

mkdir -p "${DATA_ROOT}"
AVAIL_GB="$(df -BG --output=avail "${DATA_ROOT}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || true)"
if [[ "${AVAIL_GB}" =~ ^[0-9]+$ ]]; then
  echo "  Available space under ${DATA_ROOT}: ${AVAIL_GB} GiB"
  if [[ "${PREFETCH_14B}" == "1" && "${PREFETCH_32B}" == "1" ]] && (( AVAIL_GB < 70 )); then
    echo "WARNING: Prefetching BOTH Qwen3-14B-FP8 (15.2 GiB) and Qwen3-32B-AWQ (18.0 GiB)" >&2
    echo "WARNING: plus venv/caches needs ~70-100 GiB. On a 50 GB data disk, prefetch ONE model at a time." >&2
  elif (( AVAIL_GB < 35 )); then
    echo "WARNING: Less than 35 GiB free under ${DATA_ROOT}; model download or venv install may fail." >&2
  fi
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
# Generated by infra/setup_rtx4080_32g.sh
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

echo "==> [6/6] Verifying PyTorch, CUDA, compute capability (sm_89), and vLLM"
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
    print(f"  Device 0        : {props.name} ({vram_gb:.1f} GiB, {cc})")
    arches = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
    print(f"  Torch arch list : {' '.join(arches) if arches else 'n/a'}")
    if props.major == 8 and props.minor == 9:
        print("  Ada Lovelace (sm_89) detected: native FP8 Tensor Cores + mature awq_marlin support.")
    if vram_gb < 30.0:
        print("  WARNING: VRAM < 30 GiB; Qwen3-32B-AWQ with 16k context requires a 32 GB GPU.", file=sys.stderr)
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
  run_smoke_check "${SMOKE_URL}" "${STRESS_COUNT}"
fi

echo "==> Setup complete. Launch one model at a time on RTX 4080 32 GB:"
echo "    bash infra/rtx4080_vllm_14b_fp8.sh   # S1 write backbone (~15.2 GiB weights)"
echo "    bash infra/rtx4080_vllm_32b.sh       # S2 open-weight executor (~18.0 GiB weights)"
echo "    bash infra/setup_rtx4080_32g.sh --smoke-only --smoke-url http://127.0.0.1:8000/v1 --stress-count 10"
