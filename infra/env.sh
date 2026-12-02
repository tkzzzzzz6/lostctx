#!/usr/bin/env bash
# Environment, proxy, cache, and Hugging Face mirror loader for lostctx (Linux / Cloud GPU / WSL).
#
# Usage (must be sourced so variables persist in your current shell):
#   source infra/env.sh [OPTIONS]
#
# Read-only status check can also be run directly:
#   bash infra/env.sh --check

_lostctx_env_sourced=0
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  _lostctx_env_sourced=1
fi

if [[ "${_lostctx_env_sourced}" -eq 0 ]]; then
  set -euo pipefail
fi

_lostctx_env_usage() {
  cat <<'EOF'
Usage: source infra/env.sh [OPTIONS]
       bash infra/env.sh --check [OPTIONS]

Load .env into the current shell and optionally enable proxy, Hugging Face mirror,
AutoDL acceleration, or persistent data-volume caches. Whenever any proxy variable
is active, loopback addresses (127.0.0.1,localhost,::1) are automatically added to
NO_PROXY so local WorkSuite, FalkorDB, and tunneled vLLM bypass the proxy.

Options:
  --env-file PATH       Path to .env file (default: <repo>/.env)
  --override            Overwrite already-set environment variables from .env
  --proxy URL           Enable HTTP/HTTPS/ALL proxy using explicit URL
  --clear-proxy         Unset HTTP_PROXY / HTTPS_PROXY / ALL_PROXY variables
  --hf-mirror [URL]     Set HF_ENDPOINT (default: https://hf-mirror.com) and enable hf_transfer
  --no-hf-mirror        Unset HF_ENDPOINT
  --autodl-accel        Source /etc/network_accelerate if available
  --data-root DIR       Redirect HF/vLLM/uv/pip caches under DIR (creates dirs)
  --vllm-env            Source ${DATA_ROOT:-/root/autodl-tmp}/env_vllm.sh if present
  --check               Print redacted environment status summary
  -h, --help            Show this help message

Examples:
  source infra/env.sh --check
  source infra/env.sh --proxy http://127.0.0.1:8080 --check
  source infra/env.sh --data-root /root/autodl-tmp --vllm-env --hf-mirror --check
  source infra/env.sh --clear-proxy
EOF
}

_lostctx_strip_quotes() {
  local val="$1"
  if [[ "${#val}" -ge 2 ]]; then
    if [[ "${val:0:1}" == '"' && "${val: -1}" == '"' ]]; then
      val="${val:1:${#val}-2}"
    elif [[ "${val:0:1}" == "'" && "${val: -1}" == "'" ]]; then
      val="${val:1:${#val}-2}"
    fi
  fi
  printf '%s' "${val}"
}

_lostctx_trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "${s}"
}

_lostctx_ensure_no_proxy() {
  local current="${NO_PROXY:-${no_proxy:-}}"
  local entry
  for entry in "127.0.0.1" "localhost" "::1"; do
    case ",${current}," in
      *",${entry},"*) ;;
      *)
        if [[ -n "${current}" ]]; then
          current="${current},${entry}"
        else
          current="${entry}"
        fi
        ;;
    esac
  done
  export NO_PROXY="${current}"
  export no_proxy="${current}"
}

_lostctx_sync_proxy_case() {
  local http_val="${HTTP_PROXY:-${http_proxy:-}}"
  local https_val="${HTTPS_PROXY:-${https_proxy:-}}"
  local all_val="${ALL_PROXY:-${all_proxy:-}}"

  if [[ -n "${http_val}" ]]; then
    export HTTP_PROXY="${http_val}"
    export http_proxy="${http_val}"
  fi
  if [[ -n "${https_val}" ]]; then
    export HTTPS_PROXY="${https_val}"
    export https_proxy="${https_val}"
  fi
  if [[ -n "${all_val}" ]]; then
    export ALL_PROXY="${all_val}"
    export all_proxy="${all_val}"
  fi
}

_lostctx_key_status() {
  local name="$1"
  local val="${!name:-}"
  if [[ -n "${val}" ]]; then
    printf 'set (len=%d)' "${#val}"
  else
    printf 'unset'
  fi
}

_lostctx_load_dotenv() {
  local dotenv_path="$1"
  local repo_root="$2"
  local override="$3"
  local raw_line line key val

  if [[ ! -f "${dotenv_path}" ]]; then
    return 0
  fi

  while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
    line="${raw_line%$'\r'}"
    line="$(_lostctx_trim "${line}")"
    if [[ -z "${line}" || "${line:0:1}" == "#" ]]; then
      continue
    fi
    if [[ "${line}" == export[[:space:]]* ]]; then
      line="$(_lostctx_trim "${line#export}")"
    fi
    if [[ "${line}" != *"="* ]]; then
      continue
    fi

    key="$(_lostctx_trim "${line%%=*}")"
    val="$(_lostctx_trim "${line#*=}")"
    val="$(_lostctx_strip_quotes "${val}")"

    if [[ ! "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
      continue
    fi
    if [[ -z "${val}" ]]; then
      continue
    fi
    if [[ "${override}" -eq 0 && -n "${!key:-}" ]]; then
      continue
    fi

    case "${key}" in
      HF_HOME|LOSTCTX_DATA_DIR|LOSTCTX_RAW_DATA)
        if [[ "${val}" != /* ]]; then
          val="${repo_root}/${val#./}"
        fi
        ;;
    esac

    export "${key}=${val}"
  done < "${dotenv_path}"
}

_lostctx_print_check() {
  local repo_root="$1"
  local env_file="$2"
  local env_state="missing"
  if [[ -f "${env_file}" ]]; then
    env_state="present"
  fi

  echo "=== lostctx environment check ==="
  echo "  repo              : $(basename "${repo_root}")"
  echo "  dotenv            : $(basename "${env_file}") (${env_state})"
  echo "  ANTHROPIC_API_KEY : $(_lostctx_key_status ANTHROPIC_API_KEY)"
  echo "  OPENAI_API_KEY    : $(_lostctx_key_status OPENAI_API_KEY)"
  echo "  GEMINI_API_KEY    : $(_lostctx_key_status GEMINI_API_KEY)"
  echo "  DEEPSEEK_API_KEY  : $(_lostctx_key_status DEEPSEEK_API_KEY)"
  echo "  VLLM_BASE_URL     : ${VLLM_BASE_URL:-<unset>}"
  echo "  FALKORDB          : ${FALKORDB_HOST:-127.0.0.1}:${FALKORDB_PORT:-6379}"
  echo "  HTTP_PROXY        : ${HTTP_PROXY:-${http_proxy:-<direct>}}"
  echo "  HTTPS_PROXY       : ${HTTPS_PROXY:-${https_proxy:-<direct>}}"
  echo "  ALL_PROXY         : ${ALL_PROXY:-${all_proxy:-<direct>}}"
  echo "  NO_PROXY          : ${NO_PROXY:-${no_proxy:-<unset>}}"
  echo "  HF_ENDPOINT       : ${HF_ENDPOINT:-<default>}"
  echo "  HF_HOME           : ${HF_HOME:-<unset>}"
  echo "  UV_CACHE_DIR      : ${UV_CACHE_DIR:-<default>}"
}

_lostctx_env_main() {
  local script_dir repo_root env_file
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  repo_root="$(cd "${script_dir}/.." && pwd)"
  env_file="${repo_root}/.env"

  local override=0
  local do_check=0
  local show_help=0
  local clear_proxy=0
  local proxy_req=""
  local hf_mirror_req=""
  local clear_hf_mirror=0
  local use_autodl_accel=0
  local data_root_req=""
  local load_vllm_env=0

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --env-file)
        if [[ $# -lt 2 ]]; then
          echo "ERROR: --env-file requires a path argument." >&2
          return 2
        fi
        env_file="$2"
        shift 2
        ;;
      --override)
        override=1
        shift
        ;;
      --proxy)
        if [[ $# -lt 2 || "${2}" == -* ]]; then
          echo "ERROR: --proxy requires an explicit proxy URL argument." >&2
          return 2
        fi
        proxy_req="$2"
        shift 2
        ;;
      --proxy=*)
        proxy_req="${1#*=}"
        shift
        ;;
      --clear-proxy)
        clear_proxy=1
        shift
        ;;
      --hf-mirror)
        if [[ $# -ge 2 && "${2}" != -* ]]; then
          hf_mirror_req="$2"
          shift 2
        else
          hf_mirror_req="__DEFAULT__"
          shift
        fi
        ;;
      --hf-mirror=*)
        hf_mirror_req="${1#*=}"
        shift
        ;;
      --no-hf-mirror)
        clear_hf_mirror=1
        shift
        ;;
      --autodl-accel)
        use_autodl_accel=1
        shift
        ;;
      --data-root)
        if [[ $# -lt 2 ]]; then
          echo "ERROR: --data-root requires a directory argument." >&2
          return 2
        fi
        data_root_req="$2"
        shift 2
        ;;
      --vllm-env)
        load_vllm_env=1
        shift
        ;;
      --check)
        do_check=1
        shift
        ;;
      -h|--help)
        show_help=1
        shift
        ;;
      *)
        echo "ERROR: Unknown argument: $1" >&2
        _lostctx_env_usage >&2
        return 2
        ;;
    esac
  done

  if [[ "${show_help}" -eq 1 ]]; then
    _lostctx_env_usage
    return 0
  fi

  if [[ "${_lostctx_env_sourced}" -eq 0 && "${do_check}" -eq 0 ]]; then
    echo "NOTE: infra/env.sh was executed in a subshell, so exports will not persist." >&2
    echo "Run with source instead:" >&2
    echo "  source infra/env.sh $*" >&2
    echo "Or run a read-only check:" >&2
    echo "  bash infra/env.sh --check" >&2
    return 1
  fi

  if [[ "${use_autodl_accel}" -eq 1 && -f /etc/network_accelerate ]]; then
    # shellcheck disable=SC1091
    source /etc/network_accelerate || true
  fi

  if [[ -n "${data_root_req}" ]]; then
    export DATA_ROOT="${data_root_req}"
    export HF_HOME="${DATA_ROOT}/hf_cache"
    export HF_HUB_CACHE="${DATA_ROOT}/hf_cache/hub"
    export VLLM_CACHE_ROOT="${DATA_ROOT}/vllm_cache"
    export UV_CACHE_DIR="${DATA_ROOT}/uv_cache"
    export PIP_CACHE_DIR="${DATA_ROOT}/pip_cache"
    mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${VLLM_CACHE_ROOT}" "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}"
  fi

  if [[ "${load_vllm_env}" -eq 1 ]]; then
    local vllm_env_file="${DATA_ROOT:-/root/autodl-tmp}/env_vllm.sh"
    if [[ -f "${vllm_env_file}" ]]; then
      # shellcheck disable=SC1090
      source "${vllm_env_file}"
    fi
  fi

  _lostctx_load_dotenv "${env_file}" "${repo_root}" "${override}"

  if [[ "${clear_proxy}" -eq 1 ]]; then
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
  elif [[ -n "${proxy_req}" ]]; then
    export HTTP_PROXY="${proxy_req}"
    export HTTPS_PROXY="${proxy_req}"
    export ALL_PROXY="${proxy_req}"
    export http_proxy="${proxy_req}"
    export https_proxy="${proxy_req}"
    export all_proxy="${proxy_req}"
  fi

  _lostctx_sync_proxy_case

  if [[ -n "${HTTP_PROXY:-}${HTTPS_PROXY:-}${ALL_PROXY:-}${http_proxy:-}${https_proxy:-}${all_proxy:-}" ]]; then
    _lostctx_ensure_no_proxy
  fi

  if [[ "${clear_hf_mirror}" -eq 1 ]]; then
    unset HF_ENDPOINT
  elif [[ -n "${hf_mirror_req}" ]]; then
    local resolved_hf="${hf_mirror_req}"
    if [[ "${resolved_hf}" == "__DEFAULT__" ]]; then
      resolved_hf="https://hf-mirror.com"
    fi
    export HF_ENDPOINT="${resolved_hf}"
    export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
  fi

  if [[ "${do_check}" -eq 1 ]]; then
    _lostctx_print_check "${repo_root}" "${env_file}"
  fi
}

_lostctx_env_main "$@"
_lostctx_env_rc=$?

unset -f \
  _lostctx_env_usage \
  _lostctx_strip_quotes \
  _lostctx_trim \
  _lostctx_ensure_no_proxy \
  _lostctx_sync_proxy_case \
  _lostctx_key_status \
  _lostctx_load_dotenv \
  _lostctx_print_check \
  _lostctx_env_main

if [[ "${_lostctx_env_sourced}" -eq 1 ]]; then
  unset _lostctx_env_sourced
  return "${_lostctx_env_rc}"
else
  unset _lostctx_env_sourced
  exit "${_lostctx_env_rc}"
fi
