"""Isolated worker CLI for Graphiti (graphiti-core==0.31.1 @417c3a1)."""

from __future__ import annotations

import argparse
import asyncio
import copy
import ctypes
import datetime as dt
import gc
import hashlib
import json
import logging
import math
import os
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_HF_MIRROR = "https://hf-mirror.com"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_EMBEDDING_DIM = 1024
DEFAULT_DEEPSEEK_MAX_TOKENS = 8192
DEFAULT_VLLM_MAX_TOKENS = 4096

_EMBEDDER_CACHE: dict[tuple[str, int], Any] = {}
_REMOTE_EMBEDDER_CACHE: dict[tuple[str, str, int, str], Any] = {}
_EMBEDDER_LOCK = threading.Lock()


def _load_dotenv(dotenv_path: Path) -> None:
    """Load key=value pairs from .env without overwriting already-set env vars."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if not key or not val or os.environ.get(key):
            continue
        if key == "HF_HOME" and not Path(val).is_absolute():
            val = str((dotenv_path.parent / val).resolve())
        os.environ[key] = val


def _bootstrap_env() -> None:
    """Prepare isolated worker env vars before importing graphiti_core."""
    os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")
    os.environ.setdefault("EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIM))
    _load_dotenv(REPO_ROOT / ".env")
    if not os.environ.get("HF_HOME"):
        default_hf = REPO_ROOT / ".cache" / "huggingface"
        if default_hf.exists():
            os.environ["HF_HOME"] = str(default_hf.resolve())
    if os.environ.get("DEEPSEEK_BASE_URL") and not os.environ.get("DEEPSEEK_API_BASE"):
        os.environ["DEEPSEEK_API_BASE"] = os.environ["DEEPSEEK_BASE_URL"]


def _hf_cache_roots() -> list[Path]:
    roots: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def _safe_path_present(p: Path) -> bool:
    """Check file/symlink existence safely even when Windows SMB R2L symlink policy raises WinError 1463."""
    try:
        return p.exists()
    except OSError:
        try:
            p.lstat()
            return True
        except OSError:
            return False


def _is_hf_model_cached(model_id: str) -> bool:
    """Return True if a local path or complete HF hub snapshot exists for `model_id`."""
    if not model_id:
        return False
    try:
        if Path(model_id).is_dir():
            return True
    except OSError:
        pass
    repo_dir_name = f"models--{model_id.replace('/', '--')}"
    for root in _hf_cache_roots():
        try:
            snap_root = root / repo_dir_name / "snapshots"
            if not snap_root.is_dir():
                continue
            for snap in snap_root.iterdir():
                if not snap.is_dir():
                    continue
                has_cfg = _safe_path_present(snap / "config.json")
                has_weights = any(
                    _safe_path_present(snap / fname)
                    for fname in (
                        "model.safetensors",
                        "pytorch_model.bin",
                        "model.safetensors.index.json",
                    )
                )
                if has_cfg and has_weights:
                    return True
        except OSError:
            continue
    return False


def _ensure_hf_endpoint(timeout_sec: float = 2.5) -> None:
    """Respect user HF_ENDPOINT; fall back to hf-mirror only if huggingface.co is unreachable."""
    if os.environ.get("HF_ENDPOINT", "").strip():
        return
    req = urllib.request.Request("https://huggingface.co", method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if getattr(resp, "status", 200) < 400:
                return
    except Exception:  # noqa: BLE001
        pass
    os.environ["HF_ENDPOINT"] = DEFAULT_HF_MIRROR


def _load_payload(input_path: str | None) -> dict[str, Any]:
    if input_path:
        return json.loads(Path(input_path).read_text(encoding="utf-8"))
    raw = sys.stdin.read()
    return json.loads(raw) if raw.strip() else {}


def _write_response(response: dict[str, Any], output_path: str | None) -> None:
    serialized = json.dumps(response, ensure_ascii=False)
    if output_path:
        Path(output_path).write_text(serialized, encoding="utf-8")
    else:
        sys.stdout.write(serialized + "\n")


def _parse_ts(ts_value: Any) -> dt.datetime:
    if isinstance(ts_value, dt.datetime):
        return ts_value if ts_value.tzinfo is not None else ts_value.replace(tzinfo=dt.timezone.utc)
    text = str(ts_value or "").strip()
    if not text:
        return dt.datetime.now(dt.timezone.utc)
    try:
        parsed = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed
    except ValueError:
        return dt.datetime.now(dt.timezone.utc)


def _sanitize_group_id(namespace: str) -> str:
    """Graphiti requires ASCII alphanumeric, hyphens, and underscores only."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", str(namespace or "default").strip())
    return cleaned or "default"


def _resolve_state_dir(cfg: dict[str, Any]) -> Path:
    driver_cfg = dict(cfg.get("driver") or {})
    raw = cfg.get("state_dir") or driver_cfg.get("state_dir")
    if raw:
        p = Path(str(raw))
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()
    return (REPO_ROOT / "stores" / "graphiti").resolve()


def _sidecar_path(cfg: dict[str, Any], namespace: str) -> Path:
    state_dir = _resolve_state_dir(cfg)
    safe_ns = _sanitize_group_id(namespace)
    p = state_dir / f"graphiti_{safe_ns}_episodes.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_episode_map(cfg: dict[str, Any], namespace: str) -> dict[str, str]:
    path = _sidecar_path(cfg, namespace)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_episode_map(cfg: dict[str, Any], namespace: str, mapping: dict[str, str]) -> None:
    path = _sidecar_path(cfg, namespace)
    path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")


def _tcp_reachable(host: str, port: int, timeout: float = 1.0) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, int(port)))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _cuda_fp16_model_kwargs() -> dict[str, Any]:
    """Return HF AutoModel kwargs enabling FP16 when CUDA is available (CPU-safe)."""
    try:
        import torch

        if torch.cuda.is_available():
            return {"dtype": "float16"}
    except Exception:  # noqa: BLE001
        pass
    return {}


def _get_sentence_transformer(model_name: str, embedding_dim: int) -> Any:
    key = (model_name, embedding_dim)
    if key in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[key]

    from sentence_transformers import SentenceTransformer

    st_kwargs: dict[str, Any] = {}
    fp16_kwargs = _cuda_fp16_model_kwargs()
    if fp16_kwargs:
        st_kwargs["model_kwargs"] = fp16_kwargs

    cached = _is_hf_model_cached(model_name)
    if cached:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        try:
            model = SentenceTransformer(model_name, local_files_only=True, **st_kwargs)
            _EMBEDDER_CACHE[key] = model
            return model
        except Exception:  # noqa: BLE001
            os.environ.pop("HF_HUB_OFFLINE", None)

    _ensure_hf_endpoint()
    model = SentenceTransformer(model_name, **st_kwargs)
    _EMBEDDER_CACHE[key] = model
    return model


def _is_loopback_url(base_url: str | None) -> bool:
    url = str(base_url or "").strip().lower()
    return (
        url.startswith("http://127.0.0.1")
        or url.startswith("http://localhost")
        or url.startswith("http://[::1]")
        or url.startswith("https://127.0.0.1")
        or url.startswith("https://localhost")
        or url.startswith("https://[::1]")
    )


def _normalize_embedding_base_url(raw_url: str | None) -> str | None:
    cleaned = str(raw_url or "").strip().rstrip("/")
    if not cleaned:
        return None
    if cleaned.lower().endswith("/embeddings"):
        cleaned = cleaned[: -len("/embeddings")].rstrip("/")
    return cleaned or None


def _embeddings_endpoint_url(base_url: str) -> str:
    cleaned = str(base_url).strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    path = parsed.path.rstrip("/")
    if path.lower().endswith("/embeddings"):
        return cleaned
    if not path:
        return f"{cleaned}/v1/embeddings"
    return f"{cleaned}/embeddings"


def _resolve_embedding_base_url(cfg: dict[str, Any] | None = None) -> str | None:
    """Resolve optional remote OpenAI-compatible GPU embedding server base URL."""
    cfg_dict = cfg or {}
    emb_cfg = cfg_dict.get("embedder") if isinstance(cfg_dict.get("embedder"), dict) else {}
    for candidate in (
        cfg_dict.get("embedding_base_url"),
        emb_cfg.get("base_url") if isinstance(emb_cfg, dict) else None,
        emb_cfg.get("openai_base_url") if isinstance(emb_cfg, dict) else None,
        os.environ.get("LOSTCTX_EMBEDDING_BASE_URL"),
        os.environ.get("EMBEDDING_BASE_URL"),
    ):
        norm = _normalize_embedding_base_url(candidate)
        if norm:
            return norm
    return None


class _RemoteOpenAIEmbeddingClient:
    """Thread-safe pooled HTTP client for OpenAI-compatible /v1/embeddings endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        api_key: str | None = None,
        batch_size: int | None = None,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = _normalize_embedding_base_url(base_url) or base_url.rstrip("/")
        self.endpoint = _embeddings_endpoint_url(self.base_url)
        self.model_id = model_id or DEFAULT_EMBEDDING_MODEL
        self.dim = int(embedding_dim)
        self.api_key = (
            api_key
            or os.environ.get("LOSTCTX_EMBEDDING_API_KEY")
            or os.environ.get("EMBEDDING_API_KEY")
            or "EMPTY"
        )
        self.batch_size = max(
            1,
            int(batch_size or os.environ.get("LOSTCTX_EMBEDDING_BATCH_SIZE") or 64),
        )
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(1, int(max_retries))
        self.is_loopback = _is_loopback_url(self.base_url)
        _ensure_loopback_no_proxy(self.base_url)
        self._httpx_client: Any = None
        try:
            import httpx  # type: ignore[import-not-found]

            self._httpx_client = httpx.Client(
                timeout=httpx.Timeout(self.timeout_sec),
                trust_env=not self.is_loopback,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        except Exception:  # noqa: BLE001
            self._httpx_client = None

    def _post_chunk(self, chunk: list[str]) -> dict[str, Any]:
        payload = {
            "model": self.model_id,
            "input": chunk,
            "encoding_format": "float",
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if self._httpx_client is not None:
                    resp = self._httpx_client.post(self.endpoint, json=payload, headers=headers)
                    if resp.status_code in {429, 500, 502, 503, 504}:
                        raise RuntimeError(f"Transient HTTP {resp.status_code} from {self.endpoint}: {resp.text[:200]}")
                    resp.raise_for_status()
                    data = resp.json()
                else:
                    body = json.dumps(payload).encode("utf-8")
                    req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
                    opener = (
                        urllib.request.build_opener(urllib.request.ProxyHandler({}))
                        if self.is_loopback
                        else urllib.request.build_opener()
                    )
                    try:
                        with opener.open(req, timeout=self.timeout_sec) as resp_obj:
                            data = json.loads(resp_obj.read().decode("utf-8"))
                    except urllib.error.HTTPError as exc:
                        if exc.code in {429, 500, 502, 503, 504}:
                            raise RuntimeError(f"Transient HTTP {exc.code} from {self.endpoint}") from exc
                        raise
                if not isinstance(data, dict) or not isinstance(data.get("data"), list):
                    raise ValueError(f"Malformed embedding response from {self.endpoint}: missing `data` list")
                return data
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                is_client_4xx = False
                if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                    is_client_4xx = True
                status_obj = getattr(getattr(exc, "response", None), "status_code", None)
                if isinstance(status_obj, int) and 400 <= status_obj < 500 and status_obj != 429:
                    is_client_4xx = True
                if isinstance(exc, ValueError) or is_client_4xx or attempt + 1 >= self.max_retries:
                    raise
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"Remote embedding request failed after retries: {last_exc}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            body = self._post_chunk(chunk)
            rows = sorted(body["data"], key=lambda item: int(item.get("index", 0)))
            if len(rows) != len(chunk):
                raise ValueError(
                    f"Remote embedder returned {len(rows)} embeddings for {len(chunk)} inputs from {self.endpoint}"
                )
            for row_idx, item in enumerate(rows):
                raw_vec = item.get("embedding")
                if not isinstance(raw_vec, list) or len(raw_vec) != self.dim:
                    got_len = len(raw_vec) if isinstance(raw_vec, list) else type(raw_vec).__name__
                    raise ValueError(
                        f"Remote embedder dim mismatch at index {row_idx}: expected {self.dim}, got {got_len}"
                    )
                vec = [float(x) for x in raw_vec]
                if not all(math.isfinite(x) for x in vec):
                    raise ValueError(f"Remote embedder returned non-finite float at index {row_idx}")
                all_vecs.append(vec)
        return all_vecs


def _get_remote_embedding_client(
    base_url: str,
    model_name: str,
    embedding_dim: int,
    api_key: str | None = None,
) -> _RemoteOpenAIEmbeddingClient:
    eff_key = (
        api_key
        or os.environ.get("LOSTCTX_EMBEDDING_API_KEY")
        or os.environ.get("EMBEDDING_API_KEY")
        or "EMPTY"
    )
    key = (base_url, model_name, int(embedding_dim), str(eff_key))
    with _EMBEDDER_LOCK:
        client = _REMOTE_EMBEDDER_CACHE.get(key)
        if client is None:
            client = _RemoteOpenAIEmbeddingClient(
                base_url=base_url,
                model_id=model_name,
                embedding_dim=embedding_dim,
                api_key=eff_key,
            )
            _REMOTE_EMBEDDER_CACHE[key] = client
        return client


def _build_local_embedder(cfg: dict[str, Any]) -> Any:
    from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig

    emb_cfg = dict(cfg.get("embedder") or {})
    model_name = str(emb_cfg.get("model") or DEFAULT_EMBEDDING_MODEL)
    embedding_dim = int(emb_cfg.get("embedding_dim") or emb_cfg.get("embedding_dims") or DEFAULT_EMBEDDING_DIM)
    remote_url = _resolve_embedding_base_url(cfg)

    if remote_url:
        _ensure_loopback_no_proxy(remote_url)
        remote_client = _get_remote_embedding_client(
            remote_url,
            model_name,
            embedding_dim,
            api_key=emb_cfg.get("api_key"),
        )

        class RemoteOpenAIEmbedder(EmbedderClient):
            def __init__(self, client: _RemoteOpenAIEmbeddingClient, model_id: str, dim: int) -> None:
                self.config = EmbedderConfig(embedding_dim=dim)
                self.model_id = model_id
                self.dim = dim
                self.base_url = client.base_url
                self._client = client

            async def create(
                self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
            ) -> list[float]:
                if isinstance(input_data, str):
                    text = input_data
                elif isinstance(input_data, (list, tuple)):
                    if not input_data:
                        return [0.0] * self.dim
                    text = str(input_data[0])
                else:
                    text = str(input_data)
                if not text.strip():
                    return [0.0] * self.dim
                vecs = await asyncio.to_thread(self._client.embed_texts, [text])
                return vecs[0]

            async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
                if not input_data_list:
                    return []
                cleaned = [str(t) if str(t).strip() else " " for t in input_data_list]
                return await asyncio.to_thread(self._client.embed_texts, cleaned)

        return RemoteOpenAIEmbedder(remote_client, model_name, embedding_dim)

    class SentenceTransformerEmbedder(EmbedderClient):
        def __init__(self, model_id: str, dim: int) -> None:
            self.config = EmbedderConfig(embedding_dim=dim)
            self.model_id = model_id
            self.dim = dim
            self._model = _get_sentence_transformer(model_id, dim)

        def _encode_sync(self, texts: list[str]) -> list[list[float]]:
            with _EMBEDDER_LOCK:
                vecs = self._model.encode(
                    texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            result: list[list[float]] = []
            for row in vecs:
                as_list = [float(x) for x in row.tolist()]
                result.append(as_list[: self.dim])
            return result

        async def create(
            self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
        ) -> list[float]:
            if isinstance(input_data, str):
                text = input_data
            elif isinstance(input_data, (list, tuple)):
                if not input_data:
                    return [0.0] * self.dim
                text = str(input_data[0])
            else:
                text = str(input_data)
            if not text.strip():
                return [0.0] * self.dim
            loop = asyncio.get_running_loop()
            vecs = await loop.run_in_executor(None, self._encode_sync, [text])
            return vecs[0]

        async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
            if not input_data_list:
                return []
            cleaned = [str(t) if str(t).strip() else " " for t in input_data_list]
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._encode_sync, cleaned)

    return SentenceTransformerEmbedder(model_name, embedding_dim)


def _build_local_cross_encoder(embedder: Any) -> Any:
    import numpy as np
    from graphiti_core.cross_encoder.client import CrossEncoderClient

    class CosineCrossEncoder(CrossEncoderClient):
        def __init__(self, emb: Any) -> None:
            self._embedder = emb

        async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
            if not passages:
                return []
            q_vec = np.asarray(await self._embedder.create(query), dtype=np.float32)
            p_vecs = np.asarray(await self._embedder.create_batch(passages), dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec)) or 1.0
            p_norms = np.linalg.norm(p_vecs, axis=1)
            p_norms = np.where(p_norms == 0, 1.0, p_norms)
            scores = (p_vecs @ q_vec) / (p_norms * q_norm)
            ranked = sorted(
                [(passage, float(score)) for passage, score in zip(passages, scores, strict=False)],
                key=lambda item: item[1],
                reverse=True,
            )
            return ranked

    return CosineCrossEncoder(embedder)


def _build_noop_clients() -> tuple[Any, Any, Any]:
    """Lightweight stub clients for read-only export (avoids loading BAAI/bge-m3 or API keys)."""
    from graphiti_core.cross_encoder.client import CrossEncoderClient
    from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig
    from graphiti_core.llm_client.client import LLMClient
    from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize

    class _NoOpLLMClient(LLMClient):
        def __init__(self) -> None:
            super().__init__(LLMConfig(api_key="noop", model="noop"), cache=False)

        async def _generate_response(
            self,
            messages: list[Any],
            response_model: Any = None,
            max_tokens: int = DEFAULT_MAX_TOKENS,
            model_size: ModelSize = ModelSize.medium,
            *,
            model: str | None = None,
        ) -> dict[str, Any]:
            raise RuntimeError("Read-only Graphiti export does not invoke the LLM")

    class _NoOpEmbedder(EmbedderClient):
        def __init__(self) -> None:
            self.config = EmbedderConfig(embedding_dim=DEFAULT_EMBEDDING_DIM)

        async def create(self, input_data: Any) -> list[float]:
            return [0.0] * DEFAULT_EMBEDDING_DIM

        async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
            return [[0.0] * DEFAULT_EMBEDDING_DIM for _ in input_data_list]

    class _NoOpCrossEncoder(CrossEncoderClient):
        async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
            return [(p, 0.0) for p in passages]

    return _NoOpLLMClient(), _NoOpEmbedder(), _NoOpCrossEncoder()


def _ensure_loopback_no_proxy(base_url: str | None) -> None:
    """Bypass HTTP proxies for local loopback endpoints (e.g., tunneled/local vLLM)."""
    if not base_url:
        return
    low = base_url.strip().lower()
    if not (
        low.startswith("http://127.0.0.1")
        or low.startswith("http://localhost")
        or low.startswith("http://[::1]")
    ):
        return
    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    parts = [p.strip() for p in no_proxy.split(",") if p.strip()]
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in parts:
            parts.append(host)
    joined = ",".join(parts)
    os.environ["NO_PROXY"] = joined
    os.environ["no_proxy"] = joined


def _resolve_llm_max_tokens(cfg: dict[str, Any], *, is_deepseek: bool) -> int:
    """Resolve effective max_tokens ceiling for DeepSeek vs non-DeepSeek/vLLM endpoints."""
    llm_cfg = dict(cfg.get("llm") or {})
    if is_deepseek:
        raw = llm_cfg.get("max_tokens") or cfg.get("max_tokens") or cfg.get("llm_max_tokens")
        return min(int(raw or DEFAULT_DEEPSEEK_MAX_TOKENS), DEFAULT_DEEPSEEK_MAX_TOKENS)
    # Non-DeepSeek (e.g., 16k vLLM Qwen3-14B-FP8): prefer explicit llm_max_tokens/max_tokens,
    # strictly capped at <= DEFAULT_VLLM_MAX_TOKENS (4096) so graphiti-core's 16384 default
    # or an 8192 DeepSeek preset never overflows a 16k vLLM context window (HTTP 400).
    for candidate in (
        cfg.get("llm_max_tokens"),
        llm_cfg.get("llm_max_tokens"),
        cfg.get("max_tokens"),
        llm_cfg.get("max_tokens"),
    ):
        if candidate is not None and str(candidate).strip() != "":
            return min(int(candidate), DEFAULT_VLLM_MAX_TOKENS)
    return DEFAULT_VLLM_MAX_TOKENS


def _build_llm_client(cfg: dict[str, Any], llm_backbone: str) -> Any:
    import openai
    from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize
    from graphiti_core.llm_client.errors import EmptyResponseError, RateLimitError
    from graphiti_core.llm_client.openai_generic_client import DEFAULT_MODEL, OpenAIGenericClient

    llm_cfg = dict(cfg.get("llm") or {})
    decoding_cfg = dict(cfg.get("decoding") or {})
    backbone = str(llm_backbone or llm_cfg.get("model") or "deepseek/deepseek-chat").strip()
    provider = str(llm_cfg.get("provider") or "").strip().lower()
    base_url = str(llm_cfg.get("base_url") or llm_cfg.get("api_base") or cfg.get("base_url") or "").strip()

    is_deepseek = (
        provider == "deepseek"
        or backbone.startswith("deepseek/")
        or backbone.startswith("deepseek-")
        or "deepseek" in base_url.lower()
    )
    max_tokens = _resolve_llm_max_tokens(cfg, is_deepseek=is_deepseek)

    if is_deepseek:
        model_name = backbone.removeprefix("deepseek/") or "deepseek-chat"
        base_url = (
            base_url
            or os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("DEEPSEEK_API_BASE")
            or DEFAULT_DEEPSEEK_BASE_URL
        )
        api_key = str(llm_cfg.get("api_key") or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set for Graphiti DeepSeek LLM client")
        structured_output_mode = str(llm_cfg.get("structured_output_mode") or "json_object")
        is_qwen = False
    else:
        model_name = backbone.removeprefix("openai/") or DEFAULT_MODEL
        is_qwen = "qwen" in backbone.lower() or "qwen" in model_name.lower()
        is_vllm = provider == "vllm" or is_qwen
        base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or (os.environ.get("VLLM_BASE_URL") if is_vllm else "")
            or None  # type: ignore[assignment]
        )
        api_key = str(
            llm_cfg.get("api_key")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("VLLM_API_KEY")
            or ("EMPTY" if is_vllm else "")
        ).strip()
        if not api_key and not is_vllm:
            raise RuntimeError("OPENAI_API_KEY is not set for Graphiti OpenAI LLM client")
        structured_output_mode = str(llm_cfg.get("structured_output_mode") or "json_schema")

    _ensure_loopback_no_proxy(base_url)

    if "temperature" in llm_cfg and llm_cfg["temperature"] is not None:
        temperature = float(llm_cfg["temperature"])
    elif "temperature" in decoding_cfg and decoding_cfg["temperature"] is not None:
        temperature = float(decoding_cfg["temperature"])
    elif "temperature" in cfg and cfg["temperature"] is not None:
        temperature = float(cfg["temperature"])
    else:
        temperature = 0.0

    top_p_raw = llm_cfg.get("top_p", decoding_cfg.get("top_p", cfg.get("top_p")))
    top_k_raw = llm_cfg.get("top_k", decoding_cfg.get("top_k", cfg.get("top_k")))
    seed_raw = llm_cfg.get("seed", decoding_cfg.get("seed", cfg.get("seed")))
    top_p = float(top_p_raw) if top_p_raw is not None else None
    top_k = int(top_k_raw) if top_k_raw is not None else None
    seed = int(seed_raw) if seed_raw is not None else None

    raw_extra = llm_cfg.get("extra_body") or decoding_cfg.get("extra_body") or cfg.get("extra_body")
    base_extra_body: dict[str, Any] = copy.deepcopy(raw_extra) if isinstance(raw_extra, dict) else {}
    if is_deepseek:
        base_extra_body["thinking"] = {"type": "disabled"}
    else:
        if is_qwen or provider == "vllm":
            ctk = dict(base_extra_body.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", False)
            base_extra_body["chat_template_kwargs"] = ctk
        if top_k is not None:
            base_extra_body.setdefault("top_k", top_k)

    config = LLMConfig(
        api_key=api_key,
        model=model_name,
        small_model=str(llm_cfg.get("small_model") or model_name),
        base_url=base_url or None,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    class TrackedOpenAIGenericClient(OpenAIGenericClient):
        def __init__(self) -> None:
            super().__init__(
                config=config,
                cache=False,
                max_tokens=max_tokens,
                structured_output_mode=structured_output_mode,  # type: ignore[arg-type]
            )
            self._is_deepseek = is_deepseek
            self._is_qwen = is_qwen
            self._max_tokens_cap = max_tokens
            self._top_p = top_p
            self._seed = seed
            self._extra_body = base_extra_body
            self.usage_stats: dict[str, Any] = {
                "calls": 0,
                "json_errors": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "llm_latency_sec": 0.0,
                "models_served": [],
            }

        async def _generate_response(
            self,
            messages: list[Any],
            response_model: Any = None,
            max_tokens: int = DEFAULT_MAX_TOKENS,
            model_size: ModelSize = ModelSize.medium,
            *,
            model: str | None = None,
        ) -> dict[str, Any]:
            effective_max_tokens = min(int(max_tokens or self._max_tokens_cap), self._max_tokens_cap)

            openai_messages: list[dict[str, str]] = []
            for m in messages:
                m.content = self._clean_input(m.content)
                if m.role == "user":
                    openai_messages.append({"role": "user", "content": m.content})
                elif m.role == "system":
                    openai_messages.append({"role": "system", "content": m.content})

            chosen_model = model or (self.small_model if model_size == ModelSize.small else self.model) or self.model or DEFAULT_MODEL
            create_kwargs: dict[str, Any] = {
                "model": chosen_model,
                "messages": openai_messages,
                "temperature": self.temperature,
                "max_tokens": effective_max_tokens,
                "response_format": self._build_response_format(response_model),
            }
            if self._top_p is not None:
                create_kwargs["top_p"] = self._top_p
            if self._seed is not None:
                create_kwargs["seed"] = self._seed
            if self._extra_body:
                create_kwargs["extra_body"] = copy.deepcopy(self._extra_body)
            t_llm0 = time.perf_counter()
            try:
                response = await self.client.chat.completions.create(**create_kwargs)
            except openai.RateLimitError as exc:
                raise RateLimitError from exc
            call_lat = time.perf_counter() - t_llm0

            served_model = str(getattr(response, "model", "") or chosen_model)
            if served_model and served_model not in self.usage_stats["models_served"]:
                self.usage_stats["models_served"].append(served_model)

            usage = getattr(response, "usage", None)
            prompt_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_toks = int(getattr(usage, "completion_tokens", 0) or 0)
            prompt_details = getattr(usage, "prompt_tokens_details", None)
            cached_toks = int(
                getattr(prompt_details, "cached_tokens", 0)
                or getattr(usage, "prompt_cache_hit_tokens", 0)
                or 0
            )
            comp_details = getattr(usage, "completion_tokens_details", None)
            reasoning_toks = int(
                getattr(comp_details, "reasoning_tokens", 0)
                or getattr(usage, "reasoning_tokens", 0)
                or 0
            )

            msg_obj = response.choices[0].message if response.choices else None
            reasoning_content = getattr(msg_obj, "reasoning_content", None)
            if reasoning_content and reasoning_toks == 0:
                reasoning_toks = max(1, len(str(reasoning_content).split()))

            self.usage_stats["calls"] += 1
            self.usage_stats["prompt_tokens"] += prompt_toks
            self.usage_stats["completion_tokens"] += completion_toks
            self.usage_stats["cached_tokens"] += cached_toks
            self.usage_stats["reasoning_tokens"] += reasoning_toks
            self.usage_stats["llm_latency_sec"] = round(
                float(self.usage_stats["llm_latency_sec"]) + call_lat, 4
            )

            if self._is_deepseek and (reasoning_toks > 0 or bool(reasoning_content)):
                raise RuntimeError(
                    f"DeepSeek thinking/reasoning guard triggered: reasoning_tokens={reasoning_toks} "
                    f"(model={served_model})"
                )

            result = (getattr(msg_obj, "content", None) or "") if msg_obj is not None else ""
            if self._is_qwen:
                ctk = (self._extra_body or {}).get("chat_template_kwargs")
                if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
                    if reasoning_toks > 0 or bool(reasoning_content) or result.lstrip().startswith("<think>"):
                        raise RuntimeError(
                            f"Qwen3 thinking/reasoning guard triggered: reasoning_tokens={reasoning_toks} "
                            f"(model={served_model})"
                        )
            if not result:
                raise EmptyResponseError("LLM returned an empty response")
            try:
                return json.loads(self._strip_code_fences(result))
            except json.JSONDecodeError:
                self.usage_stats["json_errors"] += 1
                raise

    return TrackedOpenAIGenericClient()


async def _ensure_kuzu_fts_indices(driver: Any) -> None:
    """Create Kuzu FTS indices idempotently (re-opening an existing DB raises 'already exists')."""
    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.graph_queries import get_fulltext_indices

    kuzu_logger = logging.getLogger("graphiti_core.driver.kuzu_driver")
    prev_level = kuzu_logger.level
    kuzu_logger.setLevel(logging.CRITICAL)
    try:
        for query in get_fulltext_indices(GraphProvider.KUZU):
            try:
                await driver.execute_query(query)
            except Exception as exc:  # noqa: BLE001
                if "already exists" in str(exc).lower():
                    continue
                raise
    finally:
        kuzu_logger.setLevel(prev_level)


async def _rebuild_kuzu_fts_indices(driver: Any) -> None:
    """Drop and recreate Kuzu FTS indices so newly inserted nodes/edges are searchable by FTS."""
    from graphiti_core.driver.driver import GraphProvider
    from graphiti_core.graph_queries import get_fulltext_indices

    index_specs = [
        ("Episodic", "episode_content"),
        ("Entity", "node_name_and_summary"),
        ("Community", "community_name"),
        ("RelatesToNode_", "edge_name_and_fact"),
    ]
    for table, idx_name in index_specs:
        try:
            await driver.execute_query(f"CALL DROP_FTS_INDEX('{table}', '{idx_name}');")
        except Exception:  # noqa: BLE001
            pass
    for query in get_fulltext_indices(GraphProvider.KUZU):
        try:
            await driver.execute_query(query)
        except Exception as exc:  # noqa: BLE001
            if "already exists" in str(exc).lower():
                continue
            raise


def _ascii_safe_kuzu_path(raw_path: Path) -> str:
    """Return an ASCII-safe path for Kuzu's narrow-char Windows file API."""
    resolved = raw_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    as_str = str(resolved)
    if os.name != "nt" or as_str.isascii():
        return as_str
    # Try Windows 8.3 short path on the existing parent directory first.
    try:
        parent_str = str(resolved.parent)
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(parent_str, buf, len(buf))
        if n and buf.value.isascii():
            candidate = str(Path(buf.value) / resolved.name)
            if candidate.isascii():
                return candidate
    except Exception:  # noqa: BLE001
        pass
    # Deterministic ASCII mirror under LOCALAPPDATA/TEMP when volume has 8.3 disabled.
    base_root = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "lostctx_kuzu"
    key = hashlib.sha256(str(resolved.parent).encode("utf-8")).hexdigest()[:12]
    mirror_dir = base_root / key
    mirror_dir.mkdir(parents=True, exist_ok=True)
    return str(mirror_dir / resolved.name)


async def _build_driver(
    cfg: dict[str, Any],
    namespace: str,
) -> tuple[Any, str, str | None]:
    driver_cfg = dict(cfg.get("driver") or {})
    backend = str(driver_cfg.get("backend") or "falkordb").strip().lower()
    host = str(driver_cfg.get("host") or os.environ.get("FALKORDB_HOST") or "127.0.0.1")
    port = int(driver_cfg.get("port") or os.environ.get("FALKORDB_PORT") or 6379)
    username = driver_cfg.get("username")
    password = driver_cfg.get("password")
    auto_fallback = bool(driver_cfg.get("auto_fallback", True))
    safe_ns = _sanitize_group_id(namespace)
    state_dir = _resolve_state_dir(cfg)

    fallback_reason: str | None = None

    if backend == "falkordb":
        if _tcp_reachable(host, port):
            from graphiti_core.driver.falkordb_driver import FalkorDriver

            driver = FalkorDriver(
                host=host,
                port=port,
                username=username,
                password=password,
                database=safe_ns,
            )
            if getattr(driver, "_init_task", None) is not None:
                await driver._init_task
            else:
                await driver.build_indices_and_constraints()
            return driver, "falkordb", None
        if not auto_fallback:
            raise ConnectionError(f"FalkorDB is not reachable at {host}:{port} and auto_fallback=False")
        fallback_reason = f"FalkorDB unreachable at {host}:{port}"
        preferred = str(
            driver_cfg.get("fallback_local_backend")
            or driver_cfg.get("fallback_container_backend")
            or "falkordblite"
        ).strip().lower()
        if preferred == "falkordblite":
            try:
                from redislite.falkordb_client import FalkorDB as LiteFalkorDB  # type: ignore[import-not-found]
                from graphiti_core.driver.falkordb_driver import FalkorDriver

                lite_dir = state_dir / "falkordblite"
                lite_dir.mkdir(parents=True, exist_ok=True)
                lite_db = LiteFalkorDB(str(lite_dir / f"{safe_ns}.db"))
                driver = FalkorDriver(falkor_db=lite_db, database=safe_ns)
                if getattr(driver, "_init_task", None) is not None:
                    await driver._init_task
                else:
                    await driver.build_indices_and_constraints()
                return driver, "falkordblite", fallback_reason
            except Exception as exc:  # noqa: BLE001
                fallback_reason = f"{fallback_reason}; falkordblite unavailable ({type(exc).__name__}: {exc})"
        backend = "kuzu"

    if backend == "falkordblite":
        from redislite.falkordb_client import FalkorDB as LiteFalkorDB  # type: ignore[import-not-found]
        from graphiti_core.driver.falkordb_driver import FalkorDriver

        lite_dir = state_dir / "falkordblite"
        lite_dir.mkdir(parents=True, exist_ok=True)
        lite_db = LiteFalkorDB(str(lite_dir / f"{safe_ns}.db"))
        driver = FalkorDriver(falkor_db=lite_db, database=safe_ns)
        if getattr(driver, "_init_task", None) is not None:
            await driver._init_task
        else:
            await driver.build_indices_and_constraints()
        return driver, "falkordblite", fallback_reason

    if backend == "kuzu":
        from graphiti_core.driver.kuzu_driver import KuzuDriver

        kuzu_dir = state_dir / "kuzu"
        kuzu_dir.mkdir(parents=True, exist_ok=True)
        raw_kuzu_path = str(driver_cfg.get("db_path") or (kuzu_dir / f"{safe_ns}.kuzu"))
        if "{ns}" in raw_kuzu_path:
            raw_kuzu_path = raw_kuzu_path.replace("{ns}", safe_ns)
        kuzu_path = _ascii_safe_kuzu_path(Path(raw_kuzu_path))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            driver = KuzuDriver(db=kuzu_path, max_concurrent_queries=1)
        # graphiti-core 0.31.1 KuzuDriver omits `_database`, which Graphiti._resolve_request_scope accesses.
        if not hasattr(driver, "_database"):
            driver._database = ""  # type: ignore[attr-defined]
        await _ensure_kuzu_fts_indices(driver)
        return driver, "kuzu", fallback_reason

    raise ValueError(f"Unsupported Graphiti driver backend: {backend!r}")


async def _build_graphiti(
    cfg: dict[str, Any],
    llm_backbone: str,
    namespace: str,
    *,
    read_only_export: bool = False,
) -> tuple[Any, str, str | None]:
    _bootstrap_env()
    from graphiti_core import Graphiti

    driver, active_backend, fallback_reason = await _build_driver(cfg, namespace)
    if read_only_export:
        llm_client, embedder, cross_encoder = _build_noop_clients()
    else:
        llm_client = _build_llm_client(cfg, llm_backbone)
        embedder = _build_local_embedder(cfg)
        cross_encoder = _build_local_cross_encoder(embedder)

    max_coroutines = int(cfg.get("max_coroutines", 4))
    g = Graphiti(
        graph_driver=driver,
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=cross_encoder,
        max_coroutines=max_coroutines,
    )
    return g, active_backend, fallback_reason


async def _close_graphiti(g: Any) -> None:
    if g is None:
        return
    try:
        close_fn = getattr(g, "close", None)
        if callable(close_fn):
            maybe_coro = close_fn()
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro
    finally:
        driver = getattr(g, "driver", None)
        if driver is not None and getattr(getattr(driver, "provider", None), "value", "") == "kuzu":
            for attr in ("client", "db"):
                obj = getattr(driver, attr, None)
                if obj is not None:
                    close_attr = getattr(obj, "close", None)
                    if callable(close_attr):
                        try:
                            close_attr()
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        delattr(driver, attr)
                    except Exception:  # noqa: BLE001
                        pass
            gc.collect()


def _edge_to_item(
    edge: Any,
    episode_map: dict[str, str],
    node_name_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    raw_eps = list(getattr(edge, "episodes", None) or [])
    window_ids = [episode_map.get(str(ep), str(ep)) for ep in raw_eps if ep]
    valid_at = getattr(edge, "valid_at", None)
    invalid_at = getattr(edge, "invalid_at", None)
    expired_at = getattr(edge, "expired_at", None)
    src_uuid = str(getattr(edge, "source_node_uuid", ""))
    tgt_uuid = str(getattr(edge, "target_node_uuid", ""))
    names = node_name_map or {}
    return {
        "mem_id": str(getattr(edge, "uuid", "")),
        "text": str(getattr(edge, "fact", "")),
        "created_at": str(getattr(edge, "created_at", "")),
        "writer": "graphiti",
        "window_ids": window_ids,
        "meta": {
            "kind": "edge",
            "valid_at": str(valid_at) if valid_at is not None else None,
            "invalid_at": str(invalid_at) if invalid_at is not None else None,
            "expired_at": str(expired_at) if expired_at is not None else None,
            "edge_name": str(getattr(edge, "name", "")),
            "source_node": names.get(src_uuid, src_uuid),
            "target_node": names.get(tgt_uuid, tgt_uuid),
            "episodes": [str(ep) for ep in raw_eps],
        },
        "raw": {
            "uuid": str(getattr(edge, "uuid", "")),
            "name": str(getattr(edge, "name", "")),
            "fact": str(getattr(edge, "fact", "")),
            "source_node_uuid": src_uuid,
            "target_node_uuid": tgt_uuid,
            "source_node_name": names.get(src_uuid, ""),
            "target_node_name": names.get(tgt_uuid, ""),
            "valid_at": str(valid_at) if valid_at is not None else None,
            "invalid_at": str(invalid_at) if invalid_at is not None else None,
            "expired_at": str(expired_at) if expired_at is not None else None,
            "episodes": [str(ep) for ep in raw_eps],
        },
    }


def _node_to_summary_item(node: Any, default_window_ids: list[str]) -> dict[str, Any] | None:
    summary = str(getattr(node, "summary", "") or "").strip()
    if not summary:
        return None
    node_uuid = str(getattr(node, "uuid", ""))
    return {
        "mem_id": f"summary:{node_uuid}",
        "text": summary,
        "created_at": str(getattr(node, "created_at", "")),
        "writer": "graphiti",
        "window_ids": list(default_window_ids),
        "meta": {
            "kind": "summary",
            "entity_name": str(getattr(node, "name", "")),
            "node_uuid": node_uuid,
            "labels": list(getattr(node, "labels", None) or []),
        },
        "raw": {
            "uuid": node_uuid,
            "name": str(getattr(node, "name", "")),
            "summary": summary,
            "labels": list(getattr(node, "labels", None) or []),
        },
    }


async def _aingest(payload: dict[str, Any]) -> dict[str, Any]:
    _bootstrap_env()
    from graphiti_core.nodes import EpisodeType

    cfg = dict(payload.get("cfg") or {})
    ingest_cfg = dict(cfg.get("ingest") or {})
    llm_backbone = str(payload.get("llm_backbone") or cfg.get("llm_backbone") or "deepseek/deepseek-chat")
    namespace = str(payload.get("namespace", "default"))
    safe_ns = _sanitize_group_id(namespace)
    windows = list(payload.get("windows") or [])
    src_prefix = str(ingest_cfg.get("source_description_prefix", "WorkChat "))
    custom_instructions = cfg.get("custom_extraction_instructions") or cfg.get("custom_instructions")

    g, active_backend, fallback_reason = await _build_graphiti(cfg, llm_backbone, safe_ns)
    episode_map = _load_episode_map(cfg, safe_ns)
    ingested = 0
    invalidated_total = 0
    try:
        for window in windows:
            wid = str(window.get("window_id", ""))
            channel = str(window.get("channel", ""))
            body = "\n".join(str(line) for line in (window.get("lines") or []))
            ref_time = _parse_ts(window.get("ts_last"))

            add_kwargs: dict[str, Any] = {
                "name": wid or f"w{ingested + 1}",
                "episode_body": body,
                "source_description": f"{src_prefix}{channel}".strip(),
                "reference_time": ref_time,
                "source": EpisodeType.message,
                "group_id": safe_ns,
            }
            if custom_instructions:
                add_kwargs["custom_extraction_instructions"] = str(custom_instructions)

            result = await g.add_episode(**add_kwargs)
            ep_obj = getattr(result, "episode", None)
            if ep_obj is not None and getattr(ep_obj, "uuid", None):
                episode_map[str(ep_obj.uuid)] = wid
            if wid:
                episode_map[wid] = wid
            for edge in getattr(result, "edges", None) or []:
                if getattr(edge, "invalid_at", None) is not None:
                    invalidated_total += 1
            # Rebuild Kuzu FTS indices after each episode so subsequent episodes' hybrid search
            # sees the newly added nodes and edges for deduplication and contradiction invalidation.
            if active_backend == "kuzu":
                await _rebuild_kuzu_fts_indices(g.driver)
            ingested += 1
        usage_stats = dict(getattr(g.llm_client, "usage_stats", {}) or {})
    finally:
        await _close_graphiti(g)

    _save_episode_map(cfg, safe_ns, episode_map)
    return {
        "ok": True,
        "writer": "graphiti",
        "namespace": safe_ns,
        "graph_backend": active_backend,
        "fallback_reason": fallback_reason,
        "ingested_windows": ingested,
        "invalidated_edges_seen": invalidated_total,
        "llm_usage": usage_stats,
    }


async def _asearch(payload: dict[str, Any]) -> dict[str, Any]:
    _bootstrap_env()
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone") or cfg.get("llm_backbone") or "deepseek/deepseek-chat")
    namespace = str(payload.get("namespace", "default"))
    safe_ns = _sanitize_group_id(namespace)
    query = str(payload.get("query", ""))
    k = int(payload.get("k", 5))

    episode_map = _load_episode_map(cfg, safe_ns)
    g, active_backend, fallback_reason = await _build_graphiti(cfg, llm_backbone, safe_ns)
    try:
        if active_backend == "kuzu":
            await _rebuild_kuzu_fts_indices(g.driver)
        nodes = await g.driver.entity_node_ops.get_by_group_ids(g.driver, [safe_ns])
        node_name_map = {str(n.uuid): str(n.name) for n in nodes}
        edges = await g.search(query, group_ids=[safe_ns], num_results=k)
        items = [_edge_to_item(edge, episode_map, node_name_map) for edge in edges]
    finally:
        await _close_graphiti(g)
    return {
        "ok": True,
        "writer": "graphiti",
        "namespace": safe_ns,
        "graph_backend": active_backend,
        "fallback_reason": fallback_reason,
        "items": items,
    }


async def _aexport(payload: dict[str, Any]) -> dict[str, Any]:
    """Export both temporal edges (`kind=edge`) and entity node summaries (`kind=summary`)."""
    _bootstrap_env()
    from graphiti_core.errors import GroupsEdgesNotFoundError

    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone") or cfg.get("llm_backbone") or "deepseek/deepseek-chat")
    namespace = str(payload.get("namespace", "default"))
    safe_ns = _sanitize_group_id(namespace)

    episode_map = _load_episode_map(cfg, safe_ns)
    all_window_ids = sorted(set(episode_map.values()))
    g, active_backend, fallback_reason = await _build_graphiti(
        cfg, llm_backbone, safe_ns, read_only_export=True
    )
    items: list[dict[str, Any]] = []
    edges_count = 0
    summaries_count = 0
    try:
        nodes = await g.driver.entity_node_ops.get_by_group_ids(g.driver, [safe_ns])
        node_name_map = {str(n.uuid): str(n.name) for n in nodes}

        try:
            edges = await g.driver.entity_edge_ops.get_by_group_ids(g.driver, [safe_ns])
        except GroupsEdgesNotFoundError:
            edges = []

        for edge in edges:
            items.append(_edge_to_item(edge, episode_map, node_name_map))
            edges_count += 1

        for node in nodes:
            summary_item = _node_to_summary_item(node, all_window_ids)
            if summary_item is not None:
                items.append(summary_item)
                summaries_count += 1
    finally:
        await _close_graphiti(g)
    return {
        "ok": True,
        "writer": "graphiti",
        "namespace": safe_ns,
        "graph_backend": active_backend,
        "fallback_reason": fallback_reason,
        "edges_count": edges_count,
        "summaries_count": summaries_count,
        "items": items,
    }


async def _abatch_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    """Ingest, export (edges + summaries), and search multiple seeds in one warm-embedder process."""
    _bootstrap_env()
    base_cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone") or base_cfg.get("llm_backbone") or "deepseek/deepseek-chat")
    checkpoint_dir = Path(str(payload["checkpoint_dir"]))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    jobs = list(payload.get("jobs") or [])
    requested_workers = max(1, int(payload.get("max_workers", 2)))
    force = bool(payload.get("force", False))

    pending = [j for j in jobs if force or not (checkpoint_dir / f"{j['seed_id']}.json").is_file()]
    skipped = len(jobs) - len(pending)
    if not pending:
        return {"ok": True, "writer": "graphiti", "completed": 0, "skipped": skipped, "errors": []}

    # Warm local SentenceTransformer embedder once before concurrent seed tasks start,
    # unless a remote GPU embedding endpoint is configured (zero local torch/ST load).
    emb_cfg = dict(base_cfg.get("embedder") or {})
    remote_emb_url = _resolve_embedding_base_url(base_cfg)
    if remote_emb_url:
        _ensure_loopback_no_proxy(remote_emb_url)
        print(f"[graphiti-batch] using remote GPU embeddings: {remote_emb_url}", file=sys.stderr, flush=True)
    else:
        _get_sentence_transformer(
            str(emb_cfg.get("model") or DEFAULT_EMBEDDING_MODEL),
            int(emb_cfg.get("embedding_dim") or emb_cfg.get("embedding_dims") or DEFAULT_EMBEDDING_DIM),
        )

    driver_cfg = dict(base_cfg.get("driver") or {})
    driver_backend = str(driver_cfg.get("backend") or "falkordb").strip().lower()
    uses_remote_falkor = (
        driver_backend == "falkordb"
        and _tcp_reachable(
            str(driver_cfg.get("host") or os.environ.get("FALKORDB_HOST") or "127.0.0.1"),
            int(driver_cfg.get("port") or os.environ.get("FALKORDB_PORT") or 6379),
        )
    )
    # Cap simultaneous embedded Kuzu DB instances to keep buffer-pool memory stable (env-overridable).
    raw_kuzu_cap = os.environ.get("LOSTCTX_GRAPHITI_KUZU_MAX_WORKERS", "5").strip()
    try:
        kuzu_cap = max(1, int(raw_kuzu_cap))
    except ValueError:
        kuzu_cap = 5
    eff_workers = requested_workers if uses_remote_falkor else min(requested_workers, kuzu_cap)
    print(
        f"[graphiti-batch] backend={'falkordb' if uses_remote_falkor else 'kuzu'} "
        f"eff_workers={eff_workers} (requested={requested_workers}, pending={len(pending)}, skipped={skipped})",
        file=sys.stderr,
        flush=True,
    )
    sem = asyncio.Semaphore(max(1, eff_workers))

    completed = 0
    errors: list[dict[str, str]] = []

    async def _run_one(job: dict[str, Any]) -> None:
        nonlocal completed
        seed_id = str(job["seed_id"])
        ns = str(job["namespace"])
        ckpt = checkpoint_dir / f"{seed_id}.json"
        job_cfg = copy.deepcopy(base_cfg)
        async with sem:
            try:
                t_seed0 = time.perf_counter()
                t_ing0 = time.perf_counter()
                ing_res = await _aingest(
                    {
                        "cfg": job_cfg,
                        "llm_backbone": llm_backbone,
                        "namespace": ns,
                        "windows": job["windows"],
                    }
                )
                ingest_sec = time.perf_counter() - t_ing0
                t_exp0 = time.perf_counter()
                exp_res = await _aexport(
                    {
                        "cfg": job_cfg,
                        "llm_backbone": llm_backbone,
                        "namespace": ns,
                    }
                )
                export_sec = time.perf_counter() - t_exp0
                search_hits: list[dict[str, Any]] = []
                search_sec = 0.0
                if job.get("search_query"):
                    t_s0 = time.perf_counter()
                    s_res = await _asearch(
                        {
                            "cfg": job_cfg,
                            "llm_backbone": llm_backbone,
                            "namespace": ns,
                            "query": str(job["search_query"]),
                            "k": int(job.get("search_k", 5)),
                        }
                    )
                    search_sec = time.perf_counter() - t_s0
                    search_hits = list(s_res.get("items") or [])
                elapsed_sec = time.perf_counter() - t_seed0
                usage_dict = dict(ing_res.get("llm_usage") or {})
                # Note: Graphiti may issue concurrent coroutines within a seed, so summed call time can exceed wall time.
                raw_llm_lat = float(usage_dict.get("llm_latency_sec", 0.0) or 0.0)
                llm_lat = min(raw_llm_lat, ingest_sec)
                record = {
                    "seed_id": seed_id,
                    "namespace": ns,
                    "writer": "graphiti",
                    "llm_backbone": llm_backbone,
                    "graph_backend": ing_res.get("graph_backend"),
                    "fallback_reason": ing_res.get("fallback_reason"),
                    "ingested_windows": ing_res.get("ingested_windows", 0),
                    "invalidated_edges_seen": ing_res.get("invalidated_edges_seen", 0),
                    "edges_count": exp_res.get("edges_count", 0),
                    "summaries_count": exp_res.get("summaries_count", 0),
                    "usage": usage_dict,
                    "elapsed_sec": round(elapsed_sec, 4),
                    "llm_latency_sec": round(llm_lat, 4),
                    "local_overhead_sec": round(max(0.0, elapsed_sec - llm_lat), 4),
                    "timing": {
                        "ingest_sec": round(ingest_sec, 4),
                        "export_sec": round(export_sec, 4),
                        "search_sec": round(search_sec, 4),
                        "summed_llm_call_sec": round(raw_llm_lat, 4),
                        "ingest_local_sec": round(max(0.0, ingest_sec - llm_lat), 4),
                    },
                    "items": exp_res.get("items") or [],
                    "search_query": job.get("search_query"),
                    "search_top_k": search_hits,
                }
                ckpt.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                completed += 1
                print(
                    f"[graphiti-batch] {skipped + completed}/{len(jobs)} {seed_id}: "
                    f"{len(record['items'])} items ({record['edges_count']}e/{record['summaries_count']}s), "
                    f"{len(search_hits)} hits",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                errors.append({"seed_id": seed_id, "error": err})
                print(f"[graphiti-batch] ERROR {seed_id}: {err}", file=sys.stderr, flush=True)

    await asyncio.gather(*(_run_one(j) for j in pending))

    return {
        "ok": len(errors) == 0,
        "writer": "graphiti",
        "completed": completed,
        "skipped": skipped,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    # Keep noisy graphiti INFO logs off stdout (stdout is reserved for JSON when --output is omitted)
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    parser = argparse.ArgumentParser(description="Isolated Graphiti worker (graphiti-core==0.31.1)")
    parser.add_argument("command", choices=["ingest", "search", "export", "batch_ingest"])
    parser.add_argument("--input", dest="input_path", default=None)
    parser.add_argument("--output", dest="output_path", default=None)
    args = parser.parse_args(argv)

    try:
        payload = _load_payload(args.input_path)
        handlers = {
            "ingest": _aingest,
            "search": _asearch,
            "export": _aexport,
            "batch_ingest": _abatch_ingest,
        }
        response = asyncio.run(handlers[args.command](payload))
        _write_response(response, args.output_path)
        return 0
    except Exception as exc:  # noqa: BLE001
        err_msg = f"{type(exc).__name__}: {exc}"
        sys.stderr.write(f"[graphiti-worker] {err_msg}\n")
        _write_response({"ok": False, "error": err_msg}, args.output_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
