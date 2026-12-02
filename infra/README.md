# Cloud GPU & Local Infrastructure Guide

This directory contains setup and serving scripts for self-hosted open-weight models (`Qwen/Qwen3-14B-FP8` for the S1 write backbone and `Qwen/Qwen3-32B-AWQ` for the S2 open-weight executor) plus local FalkorDB for the Graphiti writer worker.

Default cloud target: **AutoDL RTX 5090 (32 GB, Blackwell `sm_120`, CUDA >= 12.8)**.
Fallback scripts for a single **A100 40 GB** host are kept alongside them (`a100_vllm_14b.sh`, `a100_vllm_32b.sh`).

## 1. One-Shot Server Setup (AutoDL RTX 5090)

Run once on the rented Linux GPU host (uses `/root/autodl-tmp` by default so the 30 GB system disk stays free; override `DATA_ROOT=/path/to/volume` on any other cloud provider):

```bash
bash infra/setup_autodl_5090.sh
```

Optional model prefetch flags:

```bash
# Prefetch S1 write backbone (Qwen/Qwen3-14B-FP8) and/or S2 executor (Qwen/Qwen3-32B-AWQ)
bash infra/setup_autodl_5090.sh --prefetch-14b --prefetch-32b

# Disable the default Hugging Face mirror when running on a host with direct HF access:
USE_HF_MIRROR=0 bash infra/setup_autodl_5090.sh

# Enable ModelScope integration instead of Hugging Face Hub:
VLLM_USE_MODELSCOPE=1 bash infra/setup_autodl_5090.sh
```

The script checks `nvidia-smi` (warning if CUDA < 12.8 on Blackwell `sm_120`), creates caches and a Python 3.12 virtual environment under `${DATA_ROOT}/venvs/vllm`, installs `vllm>=0.8.5`, `huggingface_hub[cli]`, `hf_transfer`, and `openai`, prints a CUDA/Torch/vLLM/compute-capability verification report, and writes `${DATA_ROOT}/env_vllm.sh`.

## 2. Launch vLLM on RTX 5090 (32 GB)

Both serving scripts automatically source `${DATA_ROOT}/env_vllm.sh` if present and bind strictly to `127.0.0.1:8000`.

- **S1 open-weight write backbone (`Qwen/Qwen3-14B-FP8`, native Blackwell FP8, ~15 GB weights + ~14 GB KV cache)**:

  ```bash
  bash infra/rtx5090_vllm_14b_fp8.sh
  ```

- **S2 open-weight executor (`Qwen/Qwen3-32B-AWQ`)**:

  ```bash
  bash infra/rtx5090_vllm_32b.sh
  ```

  Useful runtime overrides for 32B AWQ on Blackwell:

  ```bash
  # Fallback from awq_marlin to standard awq kernel if needed:
  QUANTIZATION=awq bash infra/rtx5090_vllm_32b.sh

  # Double KV cache capacity on Blackwell sm_120 using FP8 KV cache:
  KV_CACHE_DTYPE=fp8 MAX_NUM_SEQS=12 bash infra/rtx5090_vllm_32b.sh
  ```

> **Decoding reminder**: The Qwen3 model card warns against greedy decoding. All callers use fixed-seed sampling (`temperature=0.7`, `top_p=0.8`, `top_k=20`, `seed=42`) with `enable_thinking=false` (see `configs/models.yaml`).

## 3. SSH Port Forwarding to Local Workstation

From your local workstation, forward remote `127.0.0.1:8000` to local `127.0.0.1:8000`:

```bash
ssh -N -L 8000:127.0.0.1:8000 -p <ssh-port> <user>@<cloud-host>
```

Confirm `.env` sets:

```dotenv
VLLM_BASE_URL=http://127.0.0.1:8000/v1
VLLM_API_KEY=EMPTY
```

## 4. Smoke Check

Verify `/v1/models` and a non-greedy `enable_thinking=false` completion (on the cloud box directly or through the local SSH tunnel):

```bash
bash infra/setup_autodl_5090.sh --smoke-only --smoke-url http://127.0.0.1:8000/v1
```

## 5. A100 40 GB Fallback Scripts

If renting an A100 40 GB instance instead of an RTX 5090:

- `infra/a100_vllm_14b.sh` — serves `Qwen/Qwen3-14B` in `bfloat16` (16k context, prefix caching).
- `infra/a100_vllm_32b.sh` — serves `Qwen/Qwen3-32B-AWQ` with `awq_marlin` + `float16` (16k context, prefix caching).

## 6. Local FalkorDB (Graphiti Worker)

Start loopback-only FalkorDB locally for the isolated Graphiti writer worker:

```bash
docker compose -f infra/docker-compose.yml up -d
```
