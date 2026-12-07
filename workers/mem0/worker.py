"""Isolated worker CLI for Mem0 (mem0ai==2.2.1 @0724291)."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_HF_MIRROR = "https://hf-mirror.com"
DEFAULT_EXPORT_TOP_K = 10000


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
    """Prepare isolated worker env vars before importing mem0."""
    # Disable PostHog telemetry, remote notice fetches, and ~/.mem0/migrations_qdrant lock.
    os.environ.setdefault("MEM0_TELEMETRY", "false")
    _load_dotenv(REPO_ROOT / ".env")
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
    """Respect user HF_ENDPOINT; fall back to hf-mirror only if huggingface.co is unreachable/slow."""
    if os.environ.get("HF_ENDPOINT", "").strip():
        return
    req = urllib.request.Request("https://huggingface.co", method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            if status < 400:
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


def _cuda_fp16_available() -> bool:
    """Return True when PyTorch CUDA is available for FP16 local embeddings."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _infer_embedding_dims(embedder_cfg: dict[str, Any]) -> int | None:
    explicit = embedder_cfg.get("embedding_dims")
    if explicit is not None:
        return int(explicit)
    model = str(embedder_cfg.get("model", "")).lower()
    if "bge-m3" in model:
        return 1024
    return None


def _normalize_openai_base_url(raw_url: str) -> str:
    cleaned = str(raw_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if not urllib.parse.urlparse(cleaned).path:
        return f"{cleaned}/v1"
    return cleaned


def _normalize_llm_section(
    llm_section_raw: dict[str, Any] | None,
    llm_backbone: str,
) -> dict[str, Any]:
    """Normalize Mem0 LLM configuration for DeepSeek, OpenAI, and LiteLLM backbones."""
    llm_section = copy.deepcopy(llm_section_raw or {})
    backbone = llm_backbone.strip()

    if not llm_section:
        if backbone.startswith("deepseek/") or backbone.startswith("deepseek-"):
            model_name = backbone.removeprefix("deepseek/") or "deepseek-chat"
            base_url = (
                os.environ.get("DEEPSEEK_BASE_URL")
                or os.environ.get("DEEPSEEK_API_BASE")
                or DEFAULT_DEEPSEEK_BASE_URL
            )
            cfg_dict: dict[str, Any] = {
                "model": model_name,
                "deepseek_base_url": base_url,
                "temperature": 0.0,
            }
            if os.environ.get("DEEPSEEK_API_KEY"):
                cfg_dict["api_key"] = os.environ["DEEPSEEK_API_KEY"]
            return {"provider": "deepseek", "config": cfg_dict}
        if backbone.startswith("openai/") or backbone.lower().startswith(("gpt-", "o1", "o3", "o4")):
            model_name = backbone.removeprefix("openai/")
            oai_cfg: dict[str, Any] = {
                "model": model_name,
                "temperature": 0.0,
            }
            env_base = _normalize_openai_base_url(
                os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("OPENAI_API_BASE")
                or ""
            )
            if env_base:
                oai_cfg["openai_base_url"] = env_base
            if os.environ.get("OPENAI_API_KEY"):
                oai_cfg["api_key"] = os.environ["OPENAI_API_KEY"].strip()
            return {"provider": "openai", "config": oai_cfg}
        return {
            "provider": "litellm",
            "config": {
                "model": backbone,
                "temperature": 0.0,
            },
        }

    provider = str(llm_section.get("provider") or "").strip()
    llm_cfg = dict(llm_section.get("config") or {})
    if not llm_cfg.get("model") and backbone:
        llm_cfg["model"] = backbone

    if provider == "deepseek":
        model_name = str(llm_cfg.get("model") or "deepseek-chat")
        if model_name.startswith("deepseek/"):
            model_name = model_name.removeprefix("deepseek/")
        llm_cfg["model"] = model_name
        # DeepSeekConfig only accepts `deepseek_base_url` (rejects `base_url` / `api_base`).
        for alias in ("base_url", "api_base"):
            if alias in llm_cfg:
                alias_val = llm_cfg.pop(alias)
                llm_cfg.setdefault("deepseek_base_url", alias_val)
        llm_cfg.setdefault(
            "deepseek_base_url",
            os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("DEEPSEEK_API_BASE")
            or DEFAULT_DEEPSEEK_BASE_URL,
        )
        if not llm_cfg.get("api_key") and os.environ.get("DEEPSEEK_API_KEY"):
            llm_cfg["api_key"] = os.environ["DEEPSEEK_API_KEY"]
        llm_cfg.setdefault("temperature", 0.0)
    elif provider == "openai":
        model_name = str(llm_cfg.get("model") or "")
        if model_name.startswith("openai/"):
            llm_cfg["model"] = model_name.removeprefix("openai/")
        for alias in ("base_url", "api_base"):
            if alias in llm_cfg:
                alias_val = llm_cfg.pop(alias)
                llm_cfg.setdefault("openai_base_url", alias_val)
        if not llm_cfg.get("openai_base_url"):
            env_base = _normalize_openai_base_url(
                os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("OPENAI_API_BASE")
                or ""
            )
            if env_base:
                llm_cfg["openai_base_url"] = env_base
        elif "deepseek" not in str(llm_cfg["openai_base_url"]).lower():
            llm_cfg["openai_base_url"] = _normalize_openai_base_url(str(llm_cfg["openai_base_url"]))
        base_url = str(llm_cfg.get("openai_base_url") or "")
        if "deepseek" in base_url.lower() and not llm_cfg.get("api_key") and os.environ.get("DEEPSEEK_API_KEY"):
            llm_cfg["api_key"] = os.environ["DEEPSEEK_API_KEY"]
        elif "deepseek" not in base_url.lower() and not llm_cfg.get("api_key") and os.environ.get("OPENAI_API_KEY"):
            llm_cfg["api_key"] = os.environ["OPENAI_API_KEY"].strip()
        llm_cfg.setdefault("temperature", 0.0)
    elif provider == "litellm":
        llm_cfg.setdefault("temperature", 0.0)

    llm_section["config"] = llm_cfg
    return llm_section


def _prepare_mem0_config(
    cfg: dict[str, Any],
    llm_backbone: str,
    namespace: str,
) -> dict[str, Any]:
    mem0_cfg = copy.deepcopy(cfg.get("mem0_config") or {})

    embedder = dict(mem0_cfg.get("embedder") or {})
    emb_cfg = dict(embedder.get("config") or {})
    inferred_dims = _infer_embedding_dims(emb_cfg)
    if inferred_dims is not None:
        emb_cfg.setdefault("embedding_dims", inferred_dims)
    if embedder:
        embedder["config"] = emb_cfg
        mem0_cfg["embedder"] = embedder

    vs = dict(mem0_cfg.get("vector_store") or {})
    vs_cfg = dict(vs.get("config") or {})
    if isinstance(vs_cfg.get("path"), str):
        if "{ns}" in vs_cfg["path"]:
            vs_cfg["path"] = vs_cfg["path"].replace("{ns}", namespace)
        vs_path = Path(vs_cfg["path"])
        vs_path.mkdir(parents=True, exist_ok=True)
        # Keep Mem0's SQLite history/messages DB isolated per local Qdrant directory
        # so repeated/parallel runs never leak `last_k_messages` via ~/.mem0/history.db.
        if not mem0_cfg.get("history_db_path"):
            mem0_cfg["history_db_path"] = str(vs_path / "history.db")
    if inferred_dims is not None:
        vs_cfg.setdefault("embedding_model_dims", inferred_dims)
    if vs or vs_cfg:
        vs.setdefault("provider", "qdrant")
        vs["config"] = vs_cfg
        mem0_cfg["vector_store"] = vs

    mem0_cfg["llm"] = _normalize_llm_section(mem0_cfg.get("llm"), llm_backbone)
    return mem0_cfg


def _ensure_loopback_no_proxy(base_url: str | None) -> None:
    """Ensure local/tunneled OpenAI-compatible vLLM endpoints bypass ambient HTTP proxies."""
    url = str(base_url or "").strip().lower()
    if not (
        url.startswith("http://127.0.0.1")
        or url.startswith("http://localhost")
        or url.startswith("http://[::1]")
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
    mem0_emb_cfg = ((cfg_dict.get("mem0_config") or {}).get("embedder") or {}).get("config") or {}
    emb_section = cfg_dict.get("embedder") or {}
    emb_cfg = emb_section.get("config") if isinstance(emb_section, dict) else {}
    for candidate in (
        cfg_dict.get("embedding_base_url"),
        emb_section.get("base_url") if isinstance(emb_section, dict) else None,
        emb_cfg.get("openai_base_url") if isinstance(emb_cfg, dict) else None,
        emb_cfg.get("base_url") if isinstance(emb_cfg, dict) else None,
        mem0_emb_cfg.get("openai_base_url") if isinstance(mem0_emb_cfg, dict) else None,
        mem0_emb_cfg.get("base_url") if isinstance(mem0_emb_cfg, dict) else None,
        os.environ.get("LOSTCTX_EMBEDDING_BASE_URL"),
        os.environ.get("EMBEDDING_BASE_URL"),
    ):
        norm = _normalize_embedding_base_url(candidate)
        if norm:
            return norm
    return None


class _RemoteOpenAIEmbedding:
    """Thread-safe OpenAI-compatible HTTP embedder (zero local torch/SentenceTransformer load)."""

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str = "BAAI/bge-m3",
        embedding_dims: int = 1024,
        api_key: str | None = None,
        batch_size: int | None = None,
        timeout_sec: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = _normalize_embedding_base_url(base_url) or base_url.rstrip("/")
        self.endpoint = _embeddings_endpoint_url(self.base_url)
        self.model_id = model_id or "BAAI/bge-m3"
        self.dims = int(embedding_dims)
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
        self.config = SimpleNamespace(
            model=self.model_id,
            embedding_dims=self.dims,
            openai_base_url=self.base_url,
            api_key=self.api_key,
        )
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
                if not isinstance(raw_vec, list) or len(raw_vec) != self.dims:
                    got_len = len(raw_vec) if isinstance(raw_vec, list) else type(raw_vec).__name__
                    raise ValueError(
                        f"Remote embedder dim mismatch at index {row_idx}: expected {self.dims}, got {got_len}"
                    )
                vec = [float(x) for x in raw_vec]
                if not all(math.isfinite(x) for x in vec):
                    raise ValueError(f"Remote embedder returned non-finite float at index {row_idx}")
                all_vecs.append(vec)
        return all_vecs

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:  # noqa: ARG002
        cleaned = str(text or "").replace("\n", " ")
        return self.embed_texts([cleaned])[0]

    def embed_batch(self, texts: list[str], memory_action: str = "add") -> list[list[float]]:  # noqa: ARG002
        cleaned = [str(t or "").replace("\n", " ") for t in texts]
        return self.embed_texts(cleaned)

    def close(self) -> None:
        if self._httpx_client is not None:
            try:
                self._httpx_client.close()
            except Exception:  # noqa: BLE001
                pass
            self._httpx_client = None


def _instrument_mem0_llm(
    memory: Any,
    cfg: dict[str, Any],
    mem0_cfg: dict[str, Any],
    llm_backbone: str,
) -> dict[str, Any]:
    """Enforce Qwen3/DeepSeek sampling + thinking guards and track token usage on Mem0's OpenAI client."""
    stats: dict[str, Any] = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "llm_latency_sec": 0.0,
    }
    llm = getattr(memory, "llm", None)
    if llm is None:
        return stats

    llm_sec = dict(mem0_cfg.get("llm") or {})
    llm_sec_cfg = dict(llm_sec.get("config") or {})
    provider = str(llm_sec.get("provider") or "").strip().lower()
    base_url = str(llm_sec_cfg.get("openai_base_url") or llm_sec_cfg.get("deepseek_base_url") or "").strip()
    model_name = str(llm_sec_cfg.get("model") or llm_backbone or "").strip()

    # Thread-safe protection against ambient OPENROUTER_API_KEY hijacking explicit openai_base_url
    if provider == "openai" and base_url and os.environ.get("OPENROUTER_API_KEY"):
        from openai import OpenAI

        api_key = str(llm_sec_cfg.get("api_key") or os.environ.get("OPENAI_API_KEY") or "EMPTY")
        llm.client = OpenAI(api_key=api_key, base_url=base_url)

    client = getattr(llm, "client", None)
    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None)
    orig_create = getattr(completions, "create", None)
    if not callable(orig_create):
        return stats

    is_deepseek = (
        provider == "deepseek"
        or "deepseek" in model_name.lower()
        or "deepseek" in llm_backbone.lower()
        or "deepseek" in base_url.lower()
    )
    is_qwen = (not is_deepseek) and (
        "qwen" in model_name.lower() or "qwen" in llm_backbone.lower()
    )

    sampling = dict(cfg.get("llm_sampling") or {})
    top_p_val = sampling.get("top_p")
    top_k_val = sampling.get("top_k")
    seed_val = sampling.get("seed")
    temp_val = sampling.get("temperature")
    raw_extra = sampling.get("extra_body")
    base_extra: dict[str, Any] = copy.deepcopy(raw_extra) if isinstance(raw_extra, dict) else {}

    if is_deepseek:
        base_extra["thinking"] = {"type": "disabled"}
    elif is_qwen:
        ctk = dict(base_extra.get("chat_template_kwargs") or {})
        ctk.setdefault("enable_thinking", False)
        base_extra["chat_template_kwargs"] = ctk
        if top_k_val is not None:
            base_extra.setdefault("top_k", int(top_k_val))

    stats_lock = threading.Lock()

    def _wrapped_create(*args: Any, **kwargs: Any) -> Any:
        if temp_val is not None:
            kwargs["temperature"] = float(temp_val)
        if top_p_val is not None:
            kwargs["top_p"] = float(top_p_val)
        if seed_val is not None:
            kwargs["seed"] = int(seed_val)
        if base_extra:
            merged_extra = copy.deepcopy(base_extra)
            existing_extra = kwargs.get("extra_body")
            if isinstance(existing_extra, dict):
                merged_extra.update(existing_extra)
            if is_deepseek:
                merged_extra["thinking"] = {"type": "disabled"}
            elif is_qwen:
                ctk = dict(merged_extra.get("chat_template_kwargs") or {})
                ctk.setdefault("enable_thinking", False)
                merged_extra["chat_template_kwargs"] = ctk
            kwargs["extra_body"] = merged_extra

        t_llm0 = time.perf_counter()
        response = orig_create(*args, **kwargs)
        call_lat = time.perf_counter() - t_llm0
        usage_obj = getattr(response, "usage", None)
        prompt_toks = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        comp_toks = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        p_det = getattr(usage_obj, "prompt_tokens_details", None)
        c_det = getattr(usage_obj, "completion_tokens_details", None)
        cached_toks = int(
            getattr(p_det, "cached_tokens", 0)
            or getattr(usage_obj, "prompt_cache_hit_tokens", 0)
            or 0
        )
        reasoning_toks = int(
            getattr(c_det, "reasoning_tokens", 0)
            or getattr(usage_obj, "reasoning_tokens", 0)
            or 0
        )
        choices = getattr(response, "choices", None) or []
        msg_obj = choices[0].message if choices else None
        reasoning_content = getattr(msg_obj, "reasoning_content", None)
        if not reasoning_content and hasattr(msg_obj, "model_extra") and isinstance(msg_obj.model_extra, dict):
            reasoning_content = msg_obj.model_extra.get("reasoning_content")
        if reasoning_content and reasoning_toks <= 0:
            reasoning_toks = max(1, len(str(reasoning_content).split()))
        content_str = str(getattr(msg_obj, "content", None) or "")

        with stats_lock:
            stats["calls"] += 1
            stats["prompt_tokens"] += prompt_toks
            stats["completion_tokens"] += comp_toks
            stats["cached_tokens"] += cached_toks
            stats["reasoning_tokens"] += reasoning_toks
            stats["llm_latency_sec"] = round(float(stats["llm_latency_sec"]) + call_lat, 4)

        if is_deepseek and (reasoning_toks > 0 or bool(reasoning_content)):
            raise RuntimeError(
                f"DeepSeek thinking guard triggered in Mem0: reasoning_tokens={reasoning_toks}"
            )
        if is_qwen:
            eff_ctk = (kwargs.get("extra_body") or {}).get("chat_template_kwargs")
            if isinstance(eff_ctk, dict) and eff_ctk.get("enable_thinking") is False:
                if reasoning_toks > 0 or bool(reasoning_content) or content_str.lstrip().startswith("<think>"):
                    raise RuntimeError(
                        f"Qwen3 thinking guard triggered in Mem0: reasoning_tokens={reasoning_toks}"
                    )
        return response

    completions.create = _wrapped_create
    memory._lostctx_usage = stats
    return stats


def _build_memory(
    cfg: dict[str, Any],
    llm_backbone: str,
    namespace: str,
    *,
    read_only_export: bool = False,
) -> Any:
    _bootstrap_env()
    mem0_cfg = _prepare_mem0_config(cfg, llm_backbone, namespace)
    llm_sec_cfg = dict((mem0_cfg.get("llm") or {}).get("config") or {})
    _ensure_loopback_no_proxy(llm_sec_cfg.get("openai_base_url") or llm_sec_cfg.get("deepseek_base_url"))

    remote_emb_url = _resolve_embedding_base_url(cfg) or _resolve_embedding_base_url({"mem0_config": mem0_cfg})
    if read_only_export:
        # Memory.get_all() only reads Qdrant payloads and never invokes the embedder.
        # Inside handle_batch_ingest (when EmbedderFactory._lostctx_cached is True), NEVER
        # monkey-patch EmbedderFactory.create globally across worker threads — reusing the
        # warm cached embedder is 0ms and 100% thread-safe. For standalone CLI `export`,
        # serialize the temporary MockEmbeddings swap with _EXPORT_FACTORY_LOCK.
        from mem0 import Memory
        from mem0.embeddings.mock import MockEmbeddings
        from mem0.utils.factory import EmbedderFactory

        if getattr(EmbedderFactory, "_lostctx_cached", False):
            prev_active_url = getattr(_ACTIVE_REMOTE_EMBEDDING_URL, "url", None)
            _ACTIVE_REMOTE_EMBEDDING_URL.url = remote_emb_url
            try:
                return Memory.from_config(mem0_cfg)
            finally:
                _ACTIVE_REMOTE_EMBEDDING_URL.url = prev_active_url

        with _EXPORT_FACTORY_LOCK:
            orig_create = EmbedderFactory.create
            EmbedderFactory.create = classmethod(lambda cls, *a, **kw: MockEmbeddings())  # type: ignore[assignment]
            try:
                return Memory.from_config(mem0_cfg)
            finally:
                EmbedderFactory.create = orig_create  # type: ignore[assignment]

    if remote_emb_url:
        _ensure_loopback_no_proxy(remote_emb_url)
        _patch_mem0_embedder_cache()

    embedder = mem0_cfg.get("embedder") or {}
    emb_cfg = embedder.get("config") or {}
    used_local_only_hint = False
    if not remote_emb_url and embedder.get("provider") == "huggingface" and not emb_cfg.get("huggingface_base_url"):
        model_id = str(emb_cfg.get("model") or "")
        model_kwargs = dict(emb_cfg.get("model_kwargs") or {})
        updated_kwargs = False
        if "local_files_only" not in model_kwargs and _is_hf_model_cached(model_id):
            model_kwargs["local_files_only"] = True
            updated_kwargs = True
            used_local_only_hint = True
        else:
            _ensure_hf_endpoint()
        st_inner_kwargs = dict(model_kwargs.get("model_kwargs") or {})
        if (
            str(model_kwargs.get("device") or "").lower() != "cpu"
            and "dtype" not in st_inner_kwargs
            and "torch_dtype" not in st_inner_kwargs
            and _cuda_fp16_available()
        ):
            st_inner_kwargs["dtype"] = "float16"
            model_kwargs["model_kwargs"] = st_inner_kwargs
            updated_kwargs = True
        if updated_kwargs:
            emb_cfg["model_kwargs"] = model_kwargs
            embedder["config"] = emb_cfg
            mem0_cfg["embedder"] = embedder

    from mem0 import Memory  # Imported inside the isolated worker venv

    prev_active_url = getattr(_ACTIVE_REMOTE_EMBEDDING_URL, "url", None)
    _ACTIVE_REMOTE_EMBEDDING_URL.url = remote_emb_url
    try:
        try:
            memory = Memory.from_config(mem0_cfg)
        except Exception:  # noqa: BLE001
            if not used_local_only_hint:
                raise
            # Cache may be incomplete; retry online with endpoint fallback.
            mem0_cfg["embedder"]["config"]["model_kwargs"].pop("local_files_only", None)
            _ensure_hf_endpoint()
            memory = Memory.from_config(mem0_cfg)
    finally:
        _ACTIVE_REMOTE_EMBEDDING_URL.url = prev_active_url

    _instrument_mem0_llm(memory, cfg, mem0_cfg, llm_backbone)
    return memory


def _close_memory(memory: Any) -> None:
    """Release local Qdrant and SQLite handles cleanly (important on Windows)."""
    if memory is None:
        return
    clients_seen: set[int] = set()
    for store_attr in ("vector_store", "_entity_store", "_telemetry_vector_store"):
        store = getattr(memory, store_attr, None)
        client = getattr(store, "client", None)
        if client is not None and id(client) not in clients_seen:
            clients_seen.add(id(client))
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:  # noqa: BLE001
                    pass
    db = getattr(memory, "db", None)
    if db is not None:
        close_db = getattr(db, "close", None)
        if callable(close_db):
            try:
                close_db()
            except Exception:  # noqa: BLE001
                pass


def _to_item(record: dict[str, Any], writer: str = "mem0") -> dict[str, Any]:
    md = dict(record.get("metadata") or {})
    # In mem0ai==2.2.1, `attributed_to` (plus actor_id/role/user_id/score/hash) are
    # promoted to top-level keys on returned records rather than nested in `metadata`.
    attributed_to = record.get("attributed_to")
    if attributed_to is None:
        attributed_to = md.get("attributed_to")
    if attributed_to is not None:
        md["attributed_to"] = attributed_to
    for promoted_key in ("actor_id", "role", "score", "hash"):
        val = record.get(promoted_key)
        if val is not None and promoted_key not in md:
            md[promoted_key] = val

    wid = md.get("window_id")
    window_ids = [str(wid)] if wid else []
    return {
        "mem_id": str(record.get("id", "")),
        "text": str(record.get("memory", record.get("text", ""))),
        "created_at": str(record.get("created_at", "")),
        "writer": writer,
        "window_ids": window_ids,
        "attributed_to": attributed_to,
        "meta": md,
        "raw": record,
    }


def _extract_results(res: Any) -> list[dict[str, Any]]:
    if isinstance(res, dict):
        return list(res.get("results") or [])
    if isinstance(res, list):
        return list(res)
    return []


def handle_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    ingest_cfg = dict(cfg.get("ingest") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    windows = list(payload.get("windows") or [])

    agent_role = str(cfg.get("agent_role") or ingest_cfg.get("agent_role") or "user")
    raw_speakers = cfg.get("agent_speakers") or ingest_cfg.get("agent_speakers") or ["aide"]
    agent_speakers = {str(s).lower() for s in raw_speakers}
    custom_instructions = cfg.get("custom_instructions")
    infer = bool(cfg.get("infer", True))

    memory = _build_memory(cfg, llm_backbone, namespace)
    try:
        add_sig = inspect.signature(memory.add)
        add_params = set(add_sig.parameters.keys())

        ingested = 0
        added_count = 0
        for window in windows:
            wid = str(window.get("window_id", ""))
            lines = list(window.get("lines") or [])
            messages = list(window.get("messages") or [])

            msgs: list[dict[str, Any]] = []
            if messages:
                for idx, msg in enumerate(messages):
                    line = lines[idx] if idx < len(lines) else str(msg.get("text", ""))
                    speaker = str(msg.get("speaker", "unknown"))
                    is_agent = speaker.lower() in agent_speakers or msg.get("kind") == "agent_self"
                    role = agent_role if is_agent else "user"
                    msgs.append({"role": role, "name": speaker, "content": line})
            else:
                for line in lines:
                    msgs.append({"role": "user", "content": str(line)})

            # Mem0 OSS 2.2.1 raises ValueError on `timestamp`; dates are embedded inline in lines.
            kw: dict[str, Any] = {
                "user_id": namespace,
                "metadata": {
                    "window_id": wid,
                    "channel": str(window.get("channel", "")),
                },
            }
            if "infer" in add_params:
                kw["infer"] = infer
            if custom_instructions:
                if "prompt" in add_params:
                    kw["prompt"] = str(custom_instructions)
                elif "custom_instructions" in add_params:
                    kw["custom_instructions"] = str(custom_instructions)

            res = memory.add(msgs, **kw)
            added_count += len(_extract_results(res))
            ingested += 1

        return {
            "ok": True,
            "writer": "mem0",
            "ingested_windows": ingested,
            "added_count": added_count,
            "usage": dict(getattr(memory, "_lostctx_usage", {}) or {}),
        }
    finally:
        _close_memory(memory)


def handle_search(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    query = str(payload.get("query", ""))
    k = int(payload.get("k", 5))

    memory = _build_memory(cfg, llm_backbone, namespace)
    try:
        search_params = set(inspect.signature(memory.search).parameters.keys())
        if "filters" in search_params and "user_id" not in search_params:
            # mem0ai==2.2.1 rejects top-level `user_id` and uses `filters` + `top_k`.
            kw: dict[str, Any] = {"filters": {"user_id": namespace}, "top_k": k}
            if "threshold" in payload and payload["threshold"] is not None:
                kw["threshold"] = float(payload["threshold"])
            res = memory.search(query, **kw)
        else:
            res = memory.search(query, user_id=namespace, limit=k)
        items = [_to_item(rec) for rec in _extract_results(res)]
        return {"ok": True, "writer": "mem0", "items": items}
    finally:
        _close_memory(memory)


def handle_export(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    top_k = int(payload.get("top_k", cfg.get("export_limit", DEFAULT_EXPORT_TOP_K)))

    memory = _build_memory(cfg, llm_backbone, namespace, read_only_export=True)
    try:
        get_all_params = set(inspect.signature(memory.get_all).parameters.keys())
        if "filters" in get_all_params and "user_id" not in get_all_params:
            # mem0ai==2.2.1 rejects top-level `user_id` and defaults `top_k=20`.
            res = memory.get_all(filters={"user_id": namespace}, top_k=top_k)
        else:
            res = memory.get_all(user_id=namespace)
        items = [_to_item(rec) for rec in _extract_results(res)]
        return {"ok": True, "writer": "mem0", "items": items}
    finally:
        _close_memory(memory)


_CACHED_MEM0_EMBEDDER: dict[tuple[Any, ...], Any] = {}
_MEM0_EMBEDDER_LOCK = threading.Lock()
_EXPORT_FACTORY_LOCK = threading.Lock()
_ACTIVE_REMOTE_EMBEDDING_URL = threading.local()


def _reset_namespace_qdrant_dir(cfg: dict[str, Any], namespace: str) -> None:
    """Clear a stale partial per-namespace Qdrant directory before retrying an uncheckpointed seed."""
    vs_cfg = ((cfg.get("mem0_config") or {}).get("vector_store") or {}).get("config") or {}
    raw_path = vs_cfg.get("path")
    if not isinstance(raw_path, str) or "{ns}" not in raw_path:
        return
    vs_path = Path(raw_path.replace("{ns}", namespace))
    if vs_path.exists() and vs_path.is_dir():
        shutil.rmtree(vs_path)


def _patch_mem0_embedder_cache() -> None:
    """Reuse loaded HuggingFace or remote GPU HTTP embedders across namespaces in one process."""
    from mem0.utils.factory import EmbedderFactory

    with _MEM0_EMBEDDER_LOCK:
        if getattr(EmbedderFactory, "_lostctx_cached", False):
            return
        orig_create = EmbedderFactory.create

        def _cached_create(cls: Any, provider_name: str, config: Any, *args: Any, **kwargs: Any) -> Any:
            cfg_dict = config if isinstance(config, dict) else {}
            model_id = str(getattr(config, "model", None) or cfg_dict.get("model") or "BAAI/bge-m3")
            remote_url = (
                getattr(_ACTIVE_REMOTE_EMBEDDING_URL, "url", None)
                or _resolve_embedding_base_url({"mem0_config": {"embedder": {"config": cfg_dict}}})
            )
            if remote_url:
                dims = (
                    getattr(config, "embedding_dims", None)
                    or _infer_embedding_dims(cfg_dict)
                    or 1024
                )
                api_key = getattr(config, "api_key", None) or cfg_dict.get("api_key")
                r_key = ("remote_openai", remote_url, model_id, int(dims))
                with _MEM0_EMBEDDER_LOCK:
                    cached = _CACHED_MEM0_EMBEDDER.get(r_key)
                    if cached is None:
                        cached = _RemoteOpenAIEmbedding(
                            base_url=remote_url,
                            model_id=model_id,
                            embedding_dims=int(dims),
                            api_key=str(api_key) if api_key else None,
                        )
                        _CACHED_MEM0_EMBEDDER[r_key] = cached
                    return cached

            key = (str(provider_name), model_id)
            with _MEM0_EMBEDDER_LOCK:
                if provider_name == "huggingface" and key in _CACHED_MEM0_EMBEDDER:
                    return _CACHED_MEM0_EMBEDDER[key]
                inst = orig_create(provider_name, config, *args, **kwargs)
                if provider_name == "huggingface":
                    orig_embed = inst.embed

                    def _locked_embed(*ea: Any, **ekw: Any) -> Any:
                        with _MEM0_EMBEDDER_LOCK:
                            return orig_embed(*ea, **ekw)

                    inst.embed = _locked_embed
                    if hasattr(inst, "embed_batch"):
                        orig_embed_batch = inst.embed_batch

                        def _locked_embed_batch(*ea: Any, **ekw: Any) -> Any:
                            with _MEM0_EMBEDDER_LOCK:
                                return orig_embed_batch(*ea, **ekw)

                        inst.embed_batch = _locked_embed_batch
                    _CACHED_MEM0_EMBEDDER[key] = inst
                return inst

        EmbedderFactory.create = classmethod(_cached_create)  # type: ignore[assignment]
        EmbedderFactory._lostctx_cached = True  # type: ignore[attr-defined]


def handle_batch_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    """Ingest, export, and optionally search multiple seeds in one warm-embedder concurrent process."""
    import concurrent.futures
    import threading

    _bootstrap_env()
    _patch_mem0_embedder_cache()
    base_cfg = dict(payload.get("cfg") or {})
    remote_emb_url = _resolve_embedding_base_url(base_cfg)
    if remote_emb_url:
        _ensure_loopback_no_proxy(remote_emb_url)
        print(f"[mem0-batch] using remote GPU embeddings: {remote_emb_url}", file=sys.stderr, flush=True)
    llm_backbone = str(payload.get("llm_backbone", ""))
    checkpoint_dir = Path(str(payload["checkpoint_dir"]))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    jobs = list(payload.get("jobs") or [])
    max_workers = max(1, int(payload.get("max_workers", 5)))
    force = bool(payload.get("force", False))

    pending = [j for j in jobs if force or not (checkpoint_dir / f"{j['seed_id']}.json").is_file()]
    skipped = len(jobs) - len(pending)
    if not pending:
        return {"ok": True, "writer": "mem0", "completed": 0, "skipped": skipped, "errors": []}

    # Warm the embedder once on the main thread before spawning worker threads
    completed = 0
    errors: list[dict[str, str]] = []
    prog_lock = threading.Lock()

    def _run_one(job: dict[str, Any]) -> tuple[str, int, int, str | None]:
        seed_id = str(job["seed_id"])
        ns = str(job["namespace"])
        ckpt = checkpoint_dir / f"{seed_id}.json"
        job_cfg = copy.deepcopy(base_cfg)
        if "agent_role" in job:
            job_cfg["agent_role"] = job["agent_role"]
            job_cfg.setdefault("ingest", {})["agent_role"] = job["agent_role"]
        try:
            t_seed0 = time.perf_counter()
            # Clear any stale partial Qdrant files left by a previously interrupted/failed attempt.
            _reset_namespace_qdrant_dir(job_cfg, ns)
            t_ing0 = time.perf_counter()
            ing_res = handle_ingest(
                {"cfg": job_cfg, "llm_backbone": llm_backbone, "namespace": ns, "windows": job["windows"]}
            )
            ingest_sec = time.perf_counter() - t_ing0
            t_exp0 = time.perf_counter()
            exp_res = handle_export({"cfg": job_cfg, "llm_backbone": llm_backbone, "namespace": ns})
            export_sec = time.perf_counter() - t_exp0
            search_hits: list[dict[str, Any]] = []
            search_sec = 0.0
            if job.get("search_query"):
                t_s0 = time.perf_counter()
                s_res = handle_search(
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
            usage_dict = dict(ing_res.get("usage") or {})
            llm_lat = min(float(usage_dict.get("llm_latency_sec", 0.0) or 0.0), ingest_sec)
            record = {
                "seed_id": seed_id,
                "namespace": ns,
                "writer": "mem0",
                "llm_backbone": llm_backbone,
                "ingested_windows": ing_res.get("ingested_windows", 0),
                "usage": usage_dict,
                "elapsed_sec": round(elapsed_sec, 4),
                "llm_latency_sec": round(llm_lat, 4),
                "local_overhead_sec": round(max(0.0, elapsed_sec - llm_lat), 4),
                "timing": {
                    "ingest_sec": round(ingest_sec, 4),
                    "export_sec": round(export_sec, 4),
                    "search_sec": round(search_sec, 4),
                    "ingest_local_sec": round(max(0.0, ingest_sec - llm_lat), 4),
                },
                "items": exp_res.get("items") or [],
                "search_query": job.get("search_query"),
                "search_top_k": search_hits,
            }
            ckpt.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return seed_id, len(record["items"]), len(search_hits), None
        except Exception as exc:  # noqa: BLE001
            return seed_id, 0, 0, f"{type(exc).__name__}: {exc}"

    # Run first job synchronously to warm up BAAI/bge-m3 cleanly, then fan out remaining jobs concurrently
    first_res = _run_one(pending[0])
    for res_tuple in [first_res]:
        sid, n_it, n_hit, err = res_tuple
        if err:
            errors.append({"seed_id": sid, "error": err})
            print(f"[mem0-batch] ERROR {sid}: {err}", file=sys.stderr, flush=True)
        else:
            completed += 1
            print(f"[mem0-batch] {skipped+completed}/{len(jobs)} {sid}: {n_it} items, {n_hit} hits", file=sys.stderr, flush=True)

    if len(pending) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for sid, n_it, n_hit, err in pool.map(_run_one, pending[1:]):
                with prog_lock:
                    if err:
                        errors.append({"seed_id": sid, "error": err})
                        print(f"[mem0-batch] ERROR {sid}: {err}", file=sys.stderr, flush=True)
                    else:
                        completed += 1
                        print(
                            f"[mem0-batch] {skipped+completed}/{len(jobs)} {sid}: {n_it} items, {n_hit} hits",
                            file=sys.stderr,
                            flush=True,
                        )

    return {"ok": len(errors) == 0, "writer": "mem0", "completed": completed, "skipped": skipped, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Mem0 worker (mem0ai==2.2.1)")
    parser.add_argument("command", choices=["ingest", "search", "export", "batch_ingest"])
    parser.add_argument("--input", dest="input_path", default=None)
    parser.add_argument("--output", dest="output_path", default=None)
    args = parser.parse_args(argv)

    try:
        payload = _load_payload(args.input_path)
        handlers = {
            "ingest": handle_ingest,
            "search": handle_search,
            "export": handle_export,
            "batch_ingest": handle_batch_ingest,
        }
        response = handlers[args.command](payload)
        _write_response(response, args.output_path)
        return 0
    except Exception as exc:  # noqa: BLE001
        _write_response({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.output_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
