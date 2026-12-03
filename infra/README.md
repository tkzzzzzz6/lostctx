# Cloud GPU & Local Infrastructure Guide

This directory contains setup and serving scripts for self-hosted open-weight models (`Qwen/Qwen3-14B-FP8` for the S1 write backbone and `Qwen/Qwen3-32B-AWQ` for the S2 open-weight executor) plus local FalkorDB for the Graphiti writer worker.

Default cloud target: **AutoDL RTX 5090 (32 GB, Blackwell `sm_120`, CUDA >= 12.8)**.
Alternative 32 GB Ada target: **RTX 4080 32 GB (Ada Lovelace `sm_89`, CUDA >= 12.4)** (`setup_rtx4080_32g.sh`, `rtx4080_vllm_14b_fp8.sh`, `rtx4080_vllm_32b.sh`).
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

## 3. Environment & Network Activation (`infra/env.sh`, `infra/env.ps1`)

Keep real API keys and optional local proxy URLs exclusively in your local gitignored `.env` (copied from `.env.example`).

- **Linux / Cloud GPU / WSL** (must be `source`d so variables persist in the current shell):

  ```bash
  # Load .env and print a redacted status check
  source infra/env.sh --check

  # Cloud GPU host: redirect caches to persistent data volume + load vLLM venv + HF mirror
  source infra/env.sh --data-root /root/autodl-tmp --vllm-env --hf-mirror --check

  # Optional explicit proxy with automatic loopback NO_PROXY protection
  source infra/env.sh --proxy http://<proxy-host>:<port> --check
  source infra/env.sh --clear-proxy
  ```

- **Windows PowerShell** (must be dot-sourced so variables persist in the current shell):

  ```powershell
  # Load .env and print a redacted status check
  . .\infra\env.ps1 -Check

  # Optional explicit proxy with automatic loopback NO_PROXY protection
  . .\infra\env.ps1 -ProxyUrl http://<proxy-host>:<port> -Check
  . .\infra\env.ps1 -ClearProxy
  ```

Whenever `HTTP_PROXY`, `HTTPS_PROXY`, or `ALL_PROXY` is active, both scripts automatically merge `127.0.0.1,localhost,::1` into `NO_PROXY` so local WorkSuite, FalkorDB (`127.0.0.1:6379`), and tunneled vLLM (`127.0.0.1:8000`) always bypass the proxy.

## 4. SSH Port Forwarding to Local Workstation

From your local workstation, forward remote `127.0.0.1:8000` to local `127.0.0.1:8000`:

```bash
ssh -N -L 8000:127.0.0.1:8000 -p <ssh-port> <user>@<cloud-host>
```

Confirm `.env` sets:

```dotenv
VLLM_BASE_URL=http://127.0.0.1:8000/v1
VLLM_API_KEY=EMPTY
```

## 5. Smoke Check

Verify `/v1/models` and a non-greedy `enable_thinking=false` completion (on the cloud box directly or through the local SSH tunnel):

```bash
bash infra/setup_autodl_5090.sh --smoke-only --smoke-url http://127.0.0.1:8000/v1
```

## 6. RTX 4080 32 GB (Ada Lovelace `sm_89`) Setup & Serving

A single 32 GB RTX 4080 (`sm_89`, CUDA >= 12.4, PyTorch >= 2.6, `vllm>=0.8.5`) supports both `Qwen/Qwen3-14B-FP8` (Triton W8A8 block-FP8) and `Qwen/Qwen3-32B-AWQ` (`awq_marlin`), serving one model at a time on `127.0.0.1:8000`:

```bash
# 1. One-shot setup (verifies VRAM >= 30 GiB, CUDA >= 12.4, free space under DATA_ROOT)
# On a 50 GB data disk, prefetch ONE model at a time; on >=100 GB, both flags fit together.
bash infra/setup_rtx4080_32g.sh --prefetch-14b

# 2. Launch S1 write backbone OR S2 open-weight executor
bash infra/rtx4080_vllm_14b_fp8.sh   # ~15.2 GiB weights, default util=0.88, max_num_seqs=12
bash infra/rtx4080_vllm_32b.sh       # ~18.0 GiB weights, default util=0.88, max_num_seqs=6

# Optional overrides for higher concurrency or expanded-VRAM stability:
KV_CACHE_DTYPE=fp8 MAX_NUM_SEQS=10 bash infra/rtx4080_vllm_32b.sh
GPU_MEMORY_UTILIZATION=0.85 KV_CACHE_DTYPE=fp8 bash infra/rtx4080_vllm_32b.sh

# 3. Smoke & expanded-VRAM stability burn-in check (10 sequential requests)
bash infra/setup_rtx4080_32g.sh --smoke-only --smoke-url http://127.0.0.1:8000/v1 --stress-count 10
```

## 7. A100 40 GB Fallback Scripts

If renting an A100 40 GB instance instead of an RTX 5090 or RTX 4080 32 GB:

- `infra/a100_vllm_14b.sh` — serves `Qwen/Qwen3-14B` in `bfloat16` (16k context, prefix caching).
- `infra/a100_vllm_32b.sh` — serves `Qwen/Qwen3-32B-AWQ` with `awq_marlin` + `float16` (16k context, prefix caching).

## 8. Shared GPU Embedding Service (`BAAI/bge-m3`, FP16)

Memory writers backed by `BAAI/bge-m3` (`mem0`, `graphiti`, `memoryos`) can offload embedding computation from local CPU to a shared OpenAI-compatible FP16 GPU service (`~1.2 GiB` VRAM, CLS pooling + L2 normalization, 1024-dim, `max_length=8192`) running inside the existing `${DATA_ROOT}/venvs/vllm` environment alongside vLLM:

```bash
# 1. Start vLLM with ~1.5-2.0 GiB VRAM headroom for BAAI/bge-m3 on a 32 GB GPU:
GPU_MEMORY_UTILIZATION=0.78 bash infra/rtx4080_32g_vllm_14b_fp8.sh   # 14B-FP8 box
# or
GPU_MEMORY_UTILIZATION=0.80 bash infra/rtx4080_vllm_32b.sh          # 32B-AWQ box

# 2. Launch the loopback-only GPU embedding server on 127.0.0.1:8001:
bash infra/serve_bge_m3_gpu.sh

# 3. Verify /health and /v1/embeddings locally on the cloud host:
curl -s http://127.0.0.1:8001/health
curl -s http://127.0.0.1:8001/v1/embeddings \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer EMPTY' \
  -d '{"model":"BAAI/bge-m3","input":["hello world"]}'
```

To consume the GPU embedding service from a local workstation, forward remote `127.0.0.1:8001` over SSH (using the same SSH connection or a dedicated tunnel):

```bash
ssh -N -L 8000:127.0.0.1:8000 -L <local-emb-port>:127.0.0.1:8001 -p <ssh-port> <user>@<cloud-host>
```

Then either pass `--embedding-url http://127.0.0.1:<local-emb-port>/v1` to `scripts/run_s0_pilot.py`, or set `LOSTCTX_EMBEDDING_BASE_URL=http://127.0.0.1:<local-emb-port>/v1` (or `EMBEDDING_BASE_URL`) in `.env`. When set, `mem0`, `graphiti`, and `memoryos` route all `BAAI/bge-m3` embeddings over HTTP with zero local CPU PyTorch / `sentence-transformers` load; when unset, all workers seamlessly fall back to local CPU/GPU `SentenceTransformer`.

## 9. Local FalkorDB (Graphiti Worker)

Start loopback-only FalkorDB locally for the isolated Graphiti writer worker:

```bash
docker compose -f infra/docker-compose.yml up -d
```
