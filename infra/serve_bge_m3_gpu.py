"""Shared OpenAI-compatible FP16 GPU embedding server for BAAI/bge-m3.

Serves CLS-pooled, L2-normalized 1024-dim dense embeddings using `transformers`
(`AutoTokenizer`, `AutoModel`) + PyTorch CUDA FP16 so it runs directly inside
the existing vLLM virtual environment with zero extra ML dependencies.

Endpoints (bound strictly to 127.0.0.1 by default):
  - POST /v1/embeddings  (OpenAI Embeddings API schema: str or list[str])
  - GET  /v1/models      (OpenAI Models API schema)
  - GET  /health         (device, dtype, dim, model_id, model_path, revision, VRAM)

Environment variables:
  HOST            Bind host (default: 127.0.0.1)
  PORT            Bind port (default: 8001)
  MODEL_ID        Served model identifier (default: BAAI/bge-m3)
  MODEL_PATH      Optional local directory containing model weights/tokenizer
  MODEL_REVISION  Optional pinned HuggingFace commit SHA
  DTYPE           float16 (default on CUDA), bfloat16, or float32
  DEVICE          auto (default: cuda if available else cpu), cuda, cuda:0, cpu
  BATCH_SIZE      Micro-batch size for forward passes (default: 64)
  MAX_LENGTH      Max sequence length for truncation (default: 8192)
  EMBEDDING_DIM   Expected dense embedding dimension (default: 1024)
"""

from __future__ import annotations

import base64
import math
import os
import re
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001
DEFAULT_MODEL_ID = "BAAI/bge-m3"
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "auto"
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_LENGTH = 8192
DEFAULT_EMBEDDING_DIM = 1024

_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass(frozen=True)
class ServerConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    model_id: str = DEFAULT_MODEL_ID
    model_path: str = ""
    model_revision: str = ""
    dtype: str = DEFAULT_DTYPE
    device: str = DEFAULT_DEVICE
    batch_size: int = DEFAULT_BATCH_SIZE
    max_length: int = DEFAULT_MAX_LENGTH
    embedding_dim: int = DEFAULT_EMBEDDING_DIM

    @classmethod
    def from_env(cls) -> ServerConfig:
        raw_path = os.environ.get("MODEL_PATH", "").strip()
        return cls(
            host=os.environ.get("HOST", DEFAULT_HOST).strip() or DEFAULT_HOST,
            port=int(os.environ.get("PORT", str(DEFAULT_PORT))),
            model_id=os.environ.get("MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID,
            model_path=raw_path,
            model_revision=os.environ.get("MODEL_REVISION", "").strip(),
            dtype=os.environ.get("DTYPE", DEFAULT_DTYPE).strip().lower() or DEFAULT_DTYPE,
            device=os.environ.get("DEVICE", DEFAULT_DEVICE).strip().lower() or DEFAULT_DEVICE,
            batch_size=max(1, int(os.environ.get("BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))),
            max_length=max(8, int(os.environ.get("MAX_LENGTH", str(DEFAULT_MAX_LENGTH)))),
            embedding_dim=max(1, int(os.environ.get("EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIM)))),
        )


def resolve_model_revision(model_path: str | None, explicit_revision: str | None = None) -> str:
    """Resolve a pinned HuggingFace commit SHA from env or local snapshot layout."""
    if explicit_revision and explicit_revision.strip():
        return explicit_revision.strip()
    if not model_path:
        return "unknown"
    path = Path(model_path)
    # HF hub cache snapshot directory: .../models--BAAI--bge-m3/snapshots/<40-hex-sha>
    if _HEX40_RE.match(path.name):
        return path.name
    # Check common metadata files written by prefetch scripts or HF hub cache.
    for candidate in (
        path / ".hf_revision",
        path / "refs" / "main",
        path.parent / "refs" / "main",
        path.parent.parent / "refs" / "main",
    ):
        if candidate.is_file():
            try:
                text = candidate.read_text(encoding="utf-8").strip()
                if text:
                    return text
            except OSError:
                continue
    # Check snapshots/ child inside a repo cache folder.
    snaps = path / "snapshots"
    if snaps.is_dir():
        for child in sorted(snaps.iterdir()):
            if child.is_dir() and _HEX40_RE.match(child.name):
                return child.name
    return "local" if path.is_dir() else "unknown"


def normalize_embedding_inputs(raw_input: str | Sequence[str]) -> list[str]:
    """Normalize OpenAI `input` payload (str or list[str]) into a list of strings.

    Empty or whitespace-only inputs are replaced with a single space `" "` so the
    tokenizer always produces valid CLS/EOS tokens without NaN norms while keeping
    exact 1-to-1 length and ordering parity with the caller's list.
    """
    if isinstance(raw_input, str):
        items = [raw_input]
    elif isinstance(raw_input, Sequence) and not isinstance(raw_input, (bytes, bytearray)):
        items = list(raw_input)
    else:
        raise ValueError("`input` must be a string or a list of strings.")

    normalized: list[str] = []
    for idx, item in enumerate(items):
        if not isinstance(item, str):
            raise ValueError(f"`input[{idx}]` must be a string, got {type(item).__name__}.")
        normalized.append(item if item.strip() else " ")
    return normalized


def l2_normalize_vectors(vectors: Sequence[Sequence[float]], expected_dim: int | None = None) -> list[list[float]]:
    """L2-normalize 2D embedding rows in float64 precision with zero-norm / NaN guards."""
    out: list[list[float]] = []
    for row_idx, row in enumerate(vectors):
        vals = [float(x) if math.isfinite(float(x)) else 0.0 for x in row]
        if expected_dim is not None and len(vals) != expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch at index {row_idx}: expected {expected_dim}, got {len(vals)}."
            )
        norm = math.sqrt(sum(v * v for v in vals))
        if norm > 1e-12:
            out.append([v / norm for v in vals])
        else:
            out.append([0.0] * len(vals))
    return out


def encode_embedding_value(vec: Sequence[float], encoding_format: str = "float") -> list[float] | str:
    """Format an embedding vector as OpenAI `float` list or `base64` little-endian float32."""
    fmt = str(encoding_format or "float").strip().lower()
    if fmt == "float":
        return [float(x) for x in vec]
    if fmt == "base64":
        packed = struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))
        return base64.b64encode(packed).decode("ascii")
    raise ValueError(f"Unsupported encoding_format: {encoding_format!r} (expected 'float' or 'base64').")


def build_embeddings_response(
    vectors: Sequence[Sequence[float]],
    *,
    model_id: str,
    prompt_tokens: int,
    encoding_format: str = "float",
) -> dict[str, Any]:
    """Assemble an OpenAI-compatible POST /v1/embeddings JSON response."""
    data = [
        {
            "object": "embedding",
            "index": idx,
            "embedding": encode_embedding_value(vec, encoding_format=encoding_format),
        }
        for idx, vec in enumerate(vectors)
    ]
    return {
        "object": "list",
        "data": data,
        "model": model_id,
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "total_tokens": int(prompt_tokens),
        },
    }


def build_models_response(config: ServerConfig, created_ts: int | None = None) -> dict[str, Any]:
    """Assemble an OpenAI-compatible GET /v1/models JSON response."""
    owned_by = config.model_id.split("/", 1)[0] if "/" in config.model_id else "local"
    return {
        "object": "list",
        "data": [
            {
                "id": config.model_id,
                "object": "model",
                "created": int(created_ts if created_ts is not None else time.time()),
                "owned_by": owned_by,
                "root": config.model_id,
                "max_model_len": int(config.max_length),
                "embedding_dim": int(config.embedding_dim),
            }
        ],
    }


class BGEM3Encoder:
    """CLS-pooling + L2-normalizing BAAI/bge-m3 encoder using transformers + PyTorch."""

    def __init__(
        self,
        config: ServerConfig,
        *,
        tokenizer: Any | None = None,
        model: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._torch = torch_module
        self._tokenizer = tokenizer
        self._model = model
        self._resolved_source = self._resolve_load_source(config)
        self.revision = resolve_model_revision(
            config.model_path or self._resolved_source,
            explicit_revision=config.model_revision,
        )
        self.device_str = config.device
        self.dtype_str = config.dtype
        self._amp_dtype: Any = None
        self.dim = config.embedding_dim

        if self._tokenizer is None or self._model is None:
            self._load_real_model()
        else:
            self._configure_injected_runtime()

    @staticmethod
    def _resolve_load_source(config: ServerConfig) -> str:
        if config.model_path and Path(config.model_path).is_dir():
            return str(Path(config.model_path))
        return config.model_id

    def _configure_injected_runtime(self) -> None:
        if self.device_str == "auto":
            self.device_str = "cpu"
        if self.device_str == "cpu" and self.dtype_str in {"float16", "fp16"}:
            self.dtype_str = "float32"

    def _load_real_model(self) -> None:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

        self._torch = torch
        use_cuda = (
            torch.cuda.is_available()
            if self.config.device == "auto"
            else self.config.device.startswith("cuda")
        )
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError(f"Requested DEVICE={self.config.device!r} but CUDA is unavailable.")

        if use_cuda:
            self.device_str = "cuda:0" if self.config.device in {"auto", "cuda"} else self.config.device
            if self.config.dtype in {"bfloat16", "bf16"}:
                torch_dtype = torch.bfloat16
                self.dtype_str = "bfloat16"
            elif self.config.dtype in {"float32", "fp32"}:
                torch_dtype = torch.float32
                self.dtype_str = "float32"
            else:
                torch_dtype = torch.float16
                self.dtype_str = "float16"
            self._amp_dtype = torch_dtype if torch_dtype in (torch.float16, torch.bfloat16) else None
        else:
            self.device_str = "cpu"
            torch_dtype = torch.float32
            self.dtype_str = "float32"
            self._amp_dtype = None

        source = self._resolved_source
        local_only = Path(source).is_dir()
        load_kwargs: dict[str, Any] = {"local_files_only": local_only}
        if not local_only and self.config.model_revision:
            load_kwargs["revision"] = self.config.model_revision

        self._tokenizer = AutoTokenizer.from_pretrained(source, **load_kwargs)
        self._model = AutoModel.from_pretrained(source, torch_dtype=torch_dtype, **load_kwargs)
        self._model.to(self.device_str)
        self._model.eval()

        hidden_size = getattr(getattr(self._model, "config", None), "hidden_size", None)
        if isinstance(hidden_size, int) and hidden_size > 0:
            self.dim = hidden_size
        if self.dim != self.config.embedding_dim:
            raise RuntimeError(
                f"Loaded model hidden_size={self.dim} does not match EMBEDDING_DIM={self.config.embedding_dim}."
            )

        # Warm up one tiny pass to prime CUDA kernels & allocator.
        self.encode(["warmup"])

    def _encode_batch_torch(self, batch: list[str]) -> tuple[list[list[float]], int]:
        torch = self._torch
        assert torch is not None
        encoded = self._tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        attn_mask = encoded.get("attention_mask")
        prompt_tokens = int(attn_mask.sum().item()) if attn_mask is not None else len(batch)
        encoded = {k: v.to(self.device_str) if hasattr(v, "to") else v for k, v in encoded.items()}

        use_autocast = self.device_str.startswith("cuda") and self._amp_dtype is not None
        with self._lock, torch.inference_mode():
            if use_autocast:
                with torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    outputs = self._model(**encoded)
            else:
                outputs = self._model(**encoded)
            # Exact BAAI/bge-m3 dense representation: CLS token (index 0) + L2 normalization in fp32.
            cls_vecs = outputs.last_hidden_state[:, 0].float()
            cls_vecs = torch.nan_to_num(cls_vecs, nan=0.0, posinf=0.0, neginf=0.0)
            norms = torch.linalg.norm(cls_vecs, dim=-1, keepdim=True).clamp(min=1e-12)
            normed = cls_vecs / norms
            rows = normed.detach().cpu().tolist()
        return rows, prompt_tokens

    def _encode_batch_generic(self, batch: list[str]) -> tuple[list[list[float]], int]:
        """Backend-agnostic path for pure-Python mocked tokenizer/model in unit tests."""
        encoded = self._tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
        )
        attn_mask = encoded.get("attention_mask")
        if attn_mask is not None:
            prompt_tokens = int(sum(sum(int(x) for x in row) for row in attn_mask))
        else:
            prompt_tokens = len(batch)
        with self._lock:
            outputs = self._model(**encoded)
        last_hidden = outputs.last_hidden_state
        cls_rows = [seq[0] for seq in last_hidden]
        normed = l2_normalize_vectors(cls_rows, expected_dim=self.dim)
        return normed, prompt_tokens

    def encode(self, texts: Sequence[str]) -> tuple[list[list[float]], int]:
        """Encode texts in micro-batches, returning `(vectors, prompt_tokens)`."""
        if not texts:
            return [], 0
        all_vecs: list[list[float]] = []
        total_tokens = 0
        bs = self.config.batch_size
        for start in range(0, len(texts), bs):
            chunk = list(texts[start : start + bs])
            if self._torch is not None:
                rows, tok_count = self._encode_batch_torch(chunk)
            else:
                rows, tok_count = self._encode_batch_generic(chunk)
            if len(rows) != len(chunk):
                raise RuntimeError(
                    f"Encoder returned {len(rows)} vectors for batch size {len(chunk)}."
                )
            for row in rows:
                if len(row) != self.dim:
                    raise RuntimeError(
                        f"Encoder returned vector of dim {len(row)}, expected {self.dim}."
                    )
            all_vecs.extend(rows)
            total_tokens += tok_count
        return all_vecs, total_tokens

    def health_info(self) -> dict[str, Any]:
        """Return runtime diagnostics for GET /health."""
        vram_allocated_mb: float | None = None
        vram_reserved_mb: float | None = None
        if (
            self._torch is not None
            and self.device_str.startswith("cuda")
            and hasattr(self._torch, "cuda")
            and self._torch.cuda.is_available()
        ):
            dev_idx = 0
            if ":" in self.device_str:
                try:
                    dev_idx = int(self.device_str.split(":", 1)[1])
                except ValueError:
                    dev_idx = 0
            vram_allocated_mb = round(self._torch.cuda.memory_allocated(dev_idx) / (1024 * 1024), 2)
            vram_reserved_mb = round(self._torch.cuda.memory_reserved(dev_idx) / (1024 * 1024), 2)

        return {
            "status": "ok",
            "model_id": self.config.model_id,
            "model_path": self._resolved_source,
            "revision": self.revision,
            "device": self.device_str,
            "dtype": self.dtype_str,
            "dim": int(self.dim),
            "max_length": int(self.config.max_length),
            "batch_size": int(self.config.batch_size),
            "vram_allocated_mb": vram_allocated_mb,
            "vram_reserved_mb": vram_reserved_mb,
        }


def handle_embeddings_request(
    encoder: BGEM3Encoder,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Validate and serve a POST /v1/embeddings payload."""
    if "input" not in payload:
        raise ValueError("Missing required field: `input`.")
    dimensions = payload.get("dimensions")
    if dimensions is not None:
        dim_int = int(dimensions)
        if dim_int != encoder.dim:
            raise ValueError(
                f"Requested dimensions={dim_int} does not match served model dim={encoder.dim}."
            )
    encoding_format = str(payload.get("encoding_format") or "float")
    # Validate format before running GPU forward pass.
    if encoding_format.strip().lower() not in {"float", "base64"}:
        raise ValueError(f"Unsupported encoding_format: {encoding_format!r}.")

    texts = normalize_embedding_inputs(payload["input"])
    vectors, prompt_tokens = encoder.encode(texts)
    return build_embeddings_response(
        vectors,
        model_id=encoder.config.model_id,
        prompt_tokens=prompt_tokens,
        encoding_format=encoding_format,
    )


def create_app(encoder: BGEM3Encoder, config: ServerConfig | None = None) -> Any:
    """Create the FastAPI application exposing /v1/embeddings, /v1/models, and /health."""
    from fastapi import Body, FastAPI, HTTPException  # type: ignore[import-not-found]

    cfg = config or encoder.config
    created_ts = int(time.time())
    app = FastAPI(title="lostctx BAAI/bge-m3 GPU Embedding Server", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return encoder.health_info()

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return build_models_response(cfg, created_ts=created_ts)

    @app.post("/v1/embeddings")
    def create_embeddings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        # Note: uses module-global `dict[str, Any]` + `Body(...)` rather than a locally-scoped
        # Pydantic class so `from __future__ import annotations` never produces an unresolvable
        # forward reference in FastAPI's signature inspection (which would turn it into a query param).
        try:
            return handle_embeddings_request(encoder, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def main() -> int:
    import uvicorn  # type: ignore[import-not-found]

    cfg = ServerConfig.from_env()
    encoder = BGEM3Encoder(cfg)
    app = create_app(encoder, cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
