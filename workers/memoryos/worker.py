"""Isolated worker CLI for MemoryOS (BAI-LAB/MemoryOS @587ed77)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import re
import sys
import sysconfig
import threading
import time
import types
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_HF_MIRROR = "https://hf-mirror.com"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"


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
    """Prepare isolated worker env vars before importing memoryos."""
    _load_dotenv(REPO_ROOT / ".env")
    if os.environ.get("DEEPSEEK_BASE_URL") and not os.environ.get("DEEPSEEK_API_BASE"):
        os.environ["DEEPSEEK_API_BASE"] = os.environ["DEEPSEEK_BASE_URL"]
    if not os.environ.get("HF_HOME"):
        default_hf = (REPO_ROOT / ".cache" / "huggingface").resolve()
        os.environ["HF_HOME"] = str(default_hf)


def _hf_cache_roots() -> list[Path]:
    roots: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def _is_hf_model_cached(model_id: str) -> bool:
    """Return True if a local path or complete HF hub snapshot exists for `model_id`."""
    if not model_id:
        return False
    local_dir = Path(model_id)
    if local_dir.is_dir():
        return True
    repo_dir_name = f"models--{model_id.replace('/', '--')}"
    for root in _hf_cache_roots():
        snap_root = root / repo_dir_name / "snapshots"
        if not snap_root.is_dir():
            continue
        for snap in snap_root.iterdir():
            if not snap.is_dir():
                continue
            has_cfg = (snap / "config.json").exists()
            has_weights = any(
                (snap / fname).exists()
                for fname in (
                    "model.safetensors",
                    "pytorch_model.bin",
                    "model.safetensors.index.json",
                )
            )
            if has_cfg and has_weights:
                return True
    return False


def _ensure_hf_endpoint(timeout_sec: float = 2.5) -> None:
    """Respect user HF_ENDPOINT; fall back to hf-mirror only if huggingface.co is unreachable."""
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


def _install_flagembedding_shim_if_needed(embedding_model_name: str) -> None:
    """Provide a SentenceTransformer-backed BGEM3FlagModel shim when FlagEmbedding is absent.

    Upstream MemoryOS@587ed77 only reads `result['dense_vecs'][0]` from BGEM3FlagModel,
    which matches SentenceTransformer dense CLS embeddings for BAAI/bge-m3 while avoiding
    heavy optional training dependencies (peft/datasets/accelerate).
    """
    if "bge-m3" not in embedding_model_name.lower():
        return
    try:
        import FlagEmbedding  # type: ignore[import-not-found]  # noqa: F401

        return
    except ImportError:
        pass

    from sentence_transformers import SentenceTransformer

    class _SentenceTransformerBGEM3Adapter:
        def __init__(self, model_name_or_path: str, use_fp16: bool = True, **kwargs: Any) -> None:  # noqa: ARG002
            cached = _is_hf_model_cached(model_name_or_path)
            if not cached:
                _ensure_hf_endpoint()
            try:
                self._model = SentenceTransformer(
                    model_name_or_path,
                    local_files_only=cached,
                )
            except Exception:  # noqa: BLE001
                if not cached:
                    raise
                _ensure_hf_endpoint()
                self._model = SentenceTransformer(model_name_or_path)

        def encode(
            self,
            sentences: list[str] | str,
            batch_size: int = 12,
            max_length: int = 8192,  # noqa: ARG002
            **kwargs: Any,  # noqa: ARG002
        ) -> dict[str, Any]:
            if isinstance(sentences, str):
                sentences = [sentences]
            vecs = self._model.encode(
                sentences,
                batch_size=batch_size,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
            return {"dense_vecs": vecs}

    shim = types.ModuleType("FlagEmbedding")
    shim.BGEM3FlagModel = _SentenceTransformerBGEM3Adapter  # type: ignore[attr-defined]
    sys.modules["FlagEmbedding"] = shim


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


def _memoryos_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("memoryos_config") or {})


def _storage_dir(cfg: dict[str, Any], namespace: str) -> Path:
    mos_cfg = _memoryos_cfg(cfg)
    base = str(
        cfg.get("data_storage_path")
        or mos_cfg.get("store_path")
        or "stores/memoryos/{ns}"
    )
    p = Path(base.replace("{ns}", namespace))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _provenance_path(storage: Path) -> Path:
    return storage / "_window_provenance.json"


def _usage_path(storage: Path) -> Path:
    return storage / "_llm_usage.json"


def _load_provenance(storage: Path) -> list[dict[str, str]]:
    p = _provenance_path(storage)
    if p.exists():
        return list(json.loads(p.read_text(encoding="utf-8")))
    return []


def _save_provenance(storage: Path, records: list[dict[str, str]]) -> None:
    _provenance_path(storage).write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _save_usage(storage: Path, usage: dict[str, Any]) -> None:
    _usage_path(storage).write_text(
        json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _resolve_llm_settings(
    cfg: dict[str, Any],
    llm_backbone: str,
    *,
    read_only: bool = False,
) -> tuple[str, str, str | None, float | None]:
    """Resolve (model_name, api_key, base_url, temperature_override) for MemoryOS."""
    mos_cfg = _memoryos_cfg(cfg)
    raw_model = (
        llm_backbone.strip()
        or str(cfg.get("llm_model") or "").strip()
        or str(mos_cfg.get("llm_model") or "").strip()
        or "deepseek-chat"
    )
    base_url = (
        cfg.get("openai_base_url")
        or mos_cfg.get("openai_base_url")
        or None
    )
    api_key = str(cfg.get("openai_api_key") or mos_cfg.get("openai_api_key") or "").strip()

    is_deepseek = (
        raw_model.lower().startswith("deepseek/")
        or raw_model.lower().startswith("deepseek-")
        or (base_url is not None and "deepseek" in str(base_url).lower())
    )

    if raw_model.lower().startswith("deepseek/"):
        model_name = raw_model.split("/", 1)[1] or "deepseek-chat"
    elif raw_model.lower().startswith("openai/"):
        model_name = raw_model.split("/", 1)[1]
    else:
        model_name = raw_model

    if is_deepseek:
        if not base_url:
            base_url = (
                os.environ.get("DEEPSEEK_BASE_URL")
                or os.environ.get("DEEPSEEK_API_BASE")
                or DEFAULT_DEEPSEEK_BASE_URL
            )
        if not api_key:
            api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    else:
        if not base_url:
            base_url = os.environ.get("OPENAI_BASE_URL") or None
        if not api_key:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()

    if not api_key and read_only:
        api_key = "dummy-read-only-export-key"

    temp_val = cfg.get("temperature", mos_cfg.get("temperature", 0.0))
    temperature_override = None if temp_val is None else float(temp_val)
    return model_name, api_key, str(base_url) if base_url else None, temperature_override


def _load_upstream_pin_info() -> dict[str, Any]:
    try:
        pin_file = Path(sysconfig.get_paths()["purelib"]) / "memoryos" / "_upstream_pin.json"
        if pin_file.is_file():
            return dict(json.loads(pin_file.read_text(encoding="utf-8")))
    except Exception:  # noqa: BLE001
        pass
    return {"package": "memoryos", "version": "0.0.0+587ed77", "commit_short": "587ed77"}


def _instrument_memoryos_client(
    mos: Any,
    *,
    temperature_override: float | None,
    is_deepseek: bool = False,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Wrap `mos.client.chat_completion` for exact usage accounting & DeepSeek no-thinking guard."""
    stats: dict[str, Any] = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "model_versions": [],
        "errors": [],
    }
    lock = threading.Lock()
    oai_wrapper = getattr(mos, "client", None)
    raw_openai_client = getattr(oai_wrapper, "client", None)
    if oai_wrapper is None or raw_openai_client is None:
        return stats

    from memoryos.utils import clean_reasoning_model_output  # type: ignore[import-not-found]

    def _tracked_chat_completion(
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> str:
        eff_temp = temperature if temperature_override is None else temperature_override
        req_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": eff_temp,
            "max_tokens": max_tokens,
        }
        if is_deepseek or "deepseek" in str(model).lower():
            req_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = raw_openai_client.chat.completions.create(**req_kwargs)
                choice = response.choices[0]
                msg = choice.message
                reasoning_content = getattr(msg, "reasoning_content", None)
                if not reasoning_content and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
                    reasoning_content = msg.model_extra.get("reasoning_content")

                usage_obj = getattr(response, "usage", None)
                prompt_toks = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
                comp_toks = int(getattr(usage_obj, "completion_tokens", 0) or 0)
                cached_toks = 0
                reasoning_toks = 0
                if usage_obj is not None:
                    p_details = getattr(usage_obj, "prompt_tokens_details", None)
                    if p_details is not None:
                        cached_toks = int(getattr(p_details, "cached_tokens", 0) or 0)
                    elif hasattr(usage_obj, "prompt_cache_hit_tokens"):
                        cached_toks = int(getattr(usage_obj, "prompt_cache_hit_tokens", 0) or 0)
                    c_details = getattr(usage_obj, "completion_tokens_details", None)
                    if c_details is not None:
                        reasoning_toks = int(getattr(c_details, "reasoning_tokens", 0) or 0)
                    if not reasoning_toks and hasattr(usage_obj, "reasoning_tokens"):
                        reasoning_toks = int(getattr(usage_obj, "reasoning_tokens", 0) or 0)

                if reasoning_content and reasoning_toks <= 0:
                    reasoning_toks = max(1, len(str(reasoning_content).split()))

                if reasoning_toks > 0:
                    raise RuntimeError(
                        f"DeepSeek thinking mode must be disabled "
                        f"(observed reasoning_tokens={reasoning_toks}, model={getattr(response, 'model', model)})."
                    )

                model_ver = str(getattr(response, "model", model) or model)
                with lock:
                    stats["calls"] += 1
                    stats["prompt_tokens"] += prompt_toks
                    stats["completion_tokens"] += comp_toks
                    stats["cached_tokens"] += cached_toks
                    stats["reasoning_tokens"] += reasoning_toks
                    if model_ver not in stats["model_versions"]:
                        stats["model_versions"].append(model_ver)

                raw_content = (msg.content or "").strip()
                return clean_reasoning_model_output(raw_content)
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                with lock:
                    stats["errors"].append(f"{type(exc).__name__}: {exc}")
                raise last_exc
        raise RuntimeError(f"Unreachable retry loop failure: {last_exc}")

    oai_wrapper.chat_completion = _tracked_chat_completion
    return stats


def _build_memoryos(
    cfg: dict[str, Any],
    llm_backbone: str,
    namespace: str,
    *,
    read_only: bool = False,
) -> tuple[Any, dict[str, Any]]:
    _bootstrap_env()
    mos_cfg = _memoryos_cfg(cfg)
    embedding_model_name = str(
        cfg.get("embedding_model_name")
        or mos_cfg.get("embedder")
        or DEFAULT_EMBEDDING_MODEL
    )

    if not read_only:
        _install_flagembedding_shim_if_needed(embedding_model_name)
        if "bge-m3" not in embedding_model_name.lower() and not _is_hf_model_cached(embedding_model_name):
            _ensure_hf_endpoint()

    try:
        from memoryos import Memoryos  # type: ignore[import-not-found]
    except ImportError:
        from memoryos.memoryos import Memoryos  # type: ignore[import-not-found]

    storage = _storage_dir(cfg, namespace)
    model_name, api_key, base_url, temperature_override = _resolve_llm_settings(
        cfg, llm_backbone, read_only=read_only
    )

    short_term_capacity = int(
        cfg.get("short_term_capacity", mos_cfg.get("short_term_capacity", 1))
    )
    mid_term_heat_threshold = float(
        cfg.get("mid_term_heat_threshold", mos_cfg.get("mid_term_heat_threshold", 1.5))
    )
    mid_term_similarity_threshold = float(
        cfg.get("mid_term_similarity_threshold", mos_cfg.get("mid_term_similarity_threshold", 0.6))
    )
    assistant_id = str(cfg.get("assistant_id") or mos_cfg.get("assistant_id") or "aide")

    embedding_model_kwargs = cfg.get("embedding_model_kwargs") or mos_cfg.get("embedding_model_kwargs")
    if (
        embedding_model_kwargs is None
        and "bge-m3" not in embedding_model_name.lower()
        and _is_hf_model_cached(embedding_model_name)
    ):
        embedding_model_kwargs = {"local_files_only": True}

    sig = inspect.signature(Memoryos.__init__)
    params = set(sig.parameters.keys())
    kwargs: dict[str, Any] = {}
    candidate_args: dict[str, Any] = {
        "user_id": namespace,
        "assistant_id": assistant_id,
        "openai_api_key": api_key,
        "openai_base_url": base_url,
        "data_storage_path": str(storage),
        "llm_model": model_name,
        "embedding_model_name": embedding_model_name,
        "embedding_model_kwargs": embedding_model_kwargs,
        "short_term_capacity": short_term_capacity,
        "mid_term_heat_threshold": mid_term_heat_threshold,
        "mid_term_similarity_threshold": mid_term_similarity_threshold,
    }
    for key, value in candidate_args.items():
        if key in params and value is not None:
            kwargs[key] = value

    with contextlib.redirect_stdout(sys.stderr):
        mos = Memoryos(**kwargs)

    is_ds = bool(
        (base_url and "deepseek" in base_url.lower())
        or "deepseek" in model_name.lower()
        or "deepseek" in llm_backbone.lower()
    )
    usage_stats = _instrument_memoryos_client(
        mos,
        temperature_override=temperature_override,
        is_deepseek=is_ds,
    )
    return mos, usage_stats


def _build_read_only_store(cfg: dict[str, Any], namespace: str) -> Any:
    """Load persisted MemoryOS JSON files directly without importing torch/sentence_transformers."""
    storage = _storage_dir(cfg, namespace)
    mos_cfg = _memoryos_cfg(cfg)
    assistant_id = str(cfg.get("assistant_id") or mos_cfg.get("assistant_id") or "aide")

    user_dir = storage / "users" / namespace
    asst_dir = storage / "assistants" / assistant_id

    def _read_json(path: Path, default: Any) -> Any:
        if not path.is_file():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return default

    stm_data = _read_json(user_dir / "short_term.json", [])
    mtm_data = _read_json(user_dir / "mid_term.json", {})
    user_ltm_data = _read_json(user_dir / "long_term_user.json", {})
    asst_ltm_data = _read_json(asst_dir / "long_term_assistant.json", {})

    stm_ns = types.SimpleNamespace(
        memory=stm_data if isinstance(stm_data, list) else [],
        get_all=lambda: list(stm_data) if isinstance(stm_data, list) else [],
    )
    mtm_ns = types.SimpleNamespace(
        sessions=mtm_data.get("sessions", {}) if isinstance(mtm_data, dict) else {},
    )
    user_profiles = user_ltm_data.get("user_profiles", {}) if isinstance(user_ltm_data, dict) else {}
    user_kb = user_ltm_data.get("knowledge_base", []) if isinstance(user_ltm_data, dict) else []
    user_ltm_ns = types.SimpleNamespace(
        user_profiles=user_profiles,
        knowledge_base=user_kb,
        get_user_profile_data=lambda uid: user_profiles.get(uid, {}),
        get_user_knowledge=lambda: list(user_kb),
    )
    asst_kb = asst_ltm_data.get("assistant_knowledge", []) if isinstance(asst_ltm_data, dict) else []
    asst_ltm_ns = types.SimpleNamespace(
        assistant_knowledge=asst_kb,
        get_assistant_knowledge=lambda: list(asst_kb),
    )
    return types.SimpleNamespace(
        short_term_memory=stm_ns,
        mid_term_memory=mtm_ns,
        user_long_term_memory=user_ltm_ns,
        assistant_long_term_memory=asst_ltm_ns,
    )


def _deterministic_id(namespace: str, tier: str, text: str, idx: int) -> str:
    digest = hashlib.sha256(f"{namespace}:{tier}:{idx}:{text}".encode("utf-8")).hexdigest()[:10]
    return f"memoryos:{tier}:{digest}"


def _strip_embeddings(obj: Any) -> Any:
    """Recursively drop dense float embedding vectors before JSON serialization."""
    if isinstance(obj, dict):
        return {
            k: _strip_embeddings(v)
            for k, v in obj.items()
            if not k.endswith("_embedding")
        }
    if isinstance(obj, list):
        return [_strip_embeddings(v) for v in obj]
    return obj


def _extract_tier_items(
    mos: Any,
    namespace: str,
    provenance: list[dict[str, str]],
) -> list[dict[str, Any]]:
    all_wids = [rec["window_id"] for rec in provenance if rec.get("window_id")]
    wids_by_ts: dict[str, list[str]] = {}
    for rec in provenance:
        ts = rec.get("ts_last", "")
        wid = rec.get("window_id", "")
        if ts and wid:
            wids_by_ts.setdefault(ts, []).append(wid)
    default_ts = provenance[-1].get("ts_last", "") if provenance else ""

    items: list[dict[str, Any]] = []

    # 1. Short-term memory entries
    stm = getattr(mos, "short_term_memory", None)
    stm_entries = (
        stm.get_all()
        if stm is not None and hasattr(stm, "get_all")
        else (getattr(stm, "memory", None) or getattr(stm, "memories", None) or [])
    )
    for idx, entry in enumerate(stm_entries):
        if isinstance(entry, dict):
            text = str(entry.get("user_input", "") or entry.get("content", "")).strip()
            ts = str(entry.get("timestamp", default_ts))
            matched_wids = list(wids_by_ts.get(ts, [])) or (all_wids[-1:] if all_wids else [])
            if text:
                items.append(
                    {
                        "mem_id": _deterministic_id(namespace, "stm", text, idx),
                        "text": text,
                        "created_at": ts,
                        "writer": "memoryos",
                        "window_ids": matched_wids,
                        "meta": {"tier": "short_term", "bucket": "qa_pair"},
                        "raw": _strip_embeddings(entry),
                    }
                )

    # 2. Mid-term memory sessions (LLM multi-topic summaries + page meta_info chain summaries)
    mtm = getattr(mos, "mid_term_memory", None)
    sessions = getattr(mtm, "sessions", None) or {}
    session_iter = sessions.values() if isinstance(sessions, dict) else (sessions or [])
    seen_meta_infos: set[str] = set()
    meta_idx = 0

    for idx, session in enumerate(session_iter):
        if not isinstance(session, dict):
            continue
        sid = str(session.get("id", f"session_{idx}"))
        details = list(session.get("details") or [])
        session_wids: list[str] = []
        for page in details:
            if not isinstance(page, dict):
                continue
            pts = str(page.get("timestamp", ""))
            for wid in wids_by_ts.get(pts, []):
                if wid not in session_wids:
                    session_wids.append(wid)
        if not session_wids:
            session_wids = list(all_wids)

        summary = str(session.get("summary", "") or "").strip()
        ts = str(session.get("last_visit_time", "") or session.get("timestamp", default_ts))
        if summary:
            items.append(
                {
                    "mem_id": _deterministic_id(namespace, "mtm_summary", summary, idx),
                    "text": summary,
                    "created_at": ts,
                    "writer": "memoryos",
                    "window_ids": session_wids,
                    "meta": {
                        "tier": "mid_term",
                        "bucket": "session_summary",
                        "session_id": sid,
                        "keywords": list(session.get("summary_keywords") or []),
                        "heat": session.get("H_segment"),
                        "page_count": len(details),
                    },
                    "raw": _strip_embeddings(
                        {
                            "id": sid,
                            "summary": summary,
                            "summary_keywords": session.get("summary_keywords", []),
                            "H_segment": session.get("H_segment"),
                            "L_interaction": session.get("L_interaction"),
                            "N_visit": session.get("N_visit"),
                            "timestamp": session.get("timestamp", ""),
                            "last_visit_time": session.get("last_visit_time", ""),
                            "page_ids": [p.get("page_id") for p in details if isinstance(p, dict)],
                        }
                    ),
                }
            )

        for page in details:
            if not isinstance(page, dict):
                continue
            meta_info = str(page.get("meta_info") or "").strip()
            if not meta_info or meta_info.lower() == "none":
                continue
            if meta_info in seen_meta_infos:
                continue
            seen_meta_infos.add(meta_info)
            pts = str(page.get("timestamp", ts))
            page_wids = list(wids_by_ts.get(pts, [])) or session_wids
            items.append(
                {
                    "mem_id": _deterministic_id(namespace, "mtm_meta", meta_info, meta_idx),
                    "text": meta_info,
                    "created_at": pts,
                    "writer": "memoryos",
                    "window_ids": page_wids,
                    "meta": {
                        "tier": "mid_term",
                        "bucket": "page_meta_info",
                        "session_id": sid,
                        "page_id": str(page.get("page_id", "")),
                        "analyzed": bool(page.get("analyzed", False)),
                    },
                    "raw": _strip_embeddings(
                        {
                            "page_id": page.get("page_id"),
                            "timestamp": page.get("timestamp"),
                            "pre_page": page.get("pre_page"),
                            "next_page": page.get("next_page"),
                            "meta_info": meta_info,
                            "analyzed": page.get("analyzed", False),
                        }
                    ),
                }
            )
            meta_idx += 1

    # 3. Long-term user memory (profile + extracted user private knowledge)
    user_ltm = getattr(mos, "user_long_term_memory", None)
    if user_ltm is not None:
        profile_data = (
            user_ltm.get_user_profile_data(namespace)
            if hasattr(user_ltm, "get_user_profile_data")
            else (getattr(user_ltm, "user_profiles", {}) or {}).get(namespace, {})
        )
        profile_text = str(profile_data.get("data", "") if isinstance(profile_data, dict) else "").strip()
        if profile_text and profile_text.lower() != "none":
            profile_ts = str(profile_data.get("last_updated", default_ts))
            items.append(
                {
                    "mem_id": _deterministic_id(namespace, "ltm_user_profile", profile_text, 0),
                    "text": profile_text,
                    "created_at": profile_ts,
                    "writer": "memoryos",
                    "window_ids": list(all_wids),
                    "meta": {"tier": "long_term", "bucket": "user_profile"},
                    "raw": _strip_embeddings(profile_data),
                }
            )

        user_kn = (
            user_ltm.get_user_knowledge()
            if hasattr(user_ltm, "get_user_knowledge")
            else list(getattr(user_ltm, "knowledge_base", None) or [])
        )
        for idx, entry in enumerate(user_kn):
            text = (
                str(entry.get("knowledge", "") or entry.get("content", ""))
                if isinstance(entry, dict)
                else str(entry)
            ).strip()
            if not text or text.lower() in {"none", "- none", "- none."}:
                continue
            ts = str(entry.get("timestamp", default_ts)) if isinstance(entry, dict) else default_ts
            items.append(
                {
                    "mem_id": _deterministic_id(namespace, "ltm_user_knowledge", text, idx),
                    "text": text,
                    "created_at": ts,
                    "writer": "memoryos",
                    "window_ids": list(all_wids),
                    "meta": {"tier": "long_term", "bucket": "user_knowledge"},
                    "raw": _strip_embeddings(entry if isinstance(entry, dict) else {"text": text}),
                }
            )

    # 4. Long-term assistant memory (assistant knowledge)
    asst_ltm = getattr(mos, "assistant_long_term_memory", None)
    if asst_ltm is not None:
        asst_kn = (
            asst_ltm.get_assistant_knowledge()
            if hasattr(asst_ltm, "get_assistant_knowledge")
            else list(getattr(asst_ltm, "assistant_knowledge", None) or [])
        )
        for idx, entry in enumerate(asst_kn):
            text = (
                str(entry.get("knowledge", "") or entry.get("content", ""))
                if isinstance(entry, dict)
                else str(entry)
            ).strip()
            if not text or text.lower() in {"none", "- none", "- none."}:
                continue
            ts = str(entry.get("timestamp", default_ts)) if isinstance(entry, dict) else default_ts
            items.append(
                {
                    "mem_id": _deterministic_id(namespace, "ltm_assistant_knowledge", text, idx),
                    "text": text,
                    "created_at": ts,
                    "writer": "memoryos",
                    "window_ids": list(all_wids),
                    "meta": {"tier": "long_term", "bucket": "assistant_knowledge"},
                    "raw": _strip_embeddings(entry if isinstance(entry, dict) else {"text": text}),
                }
            )

    # 5. Compatibility fallback if a test mock exposes `mos.long_term_memory`
    legacy_ltm = getattr(mos, "long_term_memory", None)
    if legacy_ltm is not None and user_ltm is None and asst_ltm is None:
        for attr_name in ("user_knowledge", "assistant_knowledge", "knowledge", "knowledge_base"):
            entries = getattr(legacy_ltm, attr_name, None) or []
            for idx, entry in enumerate(entries):
                text = (
                    str(entry.get("knowledge", "") or entry.get("content", ""))
                    if isinstance(entry, dict)
                    else str(entry)
                ).strip()
                if not text:
                    continue
                ts = str(entry.get("timestamp", default_ts)) if isinstance(entry, dict) else default_ts
                items.append(
                    {
                        "mem_id": _deterministic_id(namespace, f"ltm_{attr_name}", text, idx),
                        "text": text,
                        "created_at": ts,
                        "writer": "memoryos",
                        "window_ids": list(all_wids),
                        "meta": {"tier": "long_term", "bucket": attr_name},
                        "raw": _strip_embeddings(entry if isinstance(entry, dict) else {"text": text}),
                    }
                )

    return items


_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def _tokenize(text: str) -> list[str]:
    lowered = text.lower()
    toks = _TOKEN_RE.findall(lowered)
    for span in _CJK_RE.findall(lowered):
        toks.extend(list(span))
        if len(span) > 1:
            toks.extend(span[i : i + 2] for i in range(len(span) - 1))
    return toks


def _bm25_search(query: str, items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if not items or k <= 0:
        return []
    q_toks = _tokenize(query)
    docs = [_tokenize(str(it.get("text", ""))) for it in items]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n_docs, 1)
    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for doc in docs:
        tf = Counter(doc)
        tfs.append(tf)
        for term in tf:
            df[term] += 1

    scored: list[tuple[float, str, int, dict[str, Any]]] = []
    for idx, (item, doc, tf) in enumerate(zip(items, docs, tfs)):
        score = 0.0
        dl = len(doc)
        if q_toks and dl > 0:
            norm = 1.0 - 0.75 + 0.75 * (dl / max(avgdl, 1e-9))
            for term in q_toks:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * (freq * 2.5) / (freq + 1.5 * norm)
        scored.append((score, str(item.get("mem_id", "")), idx, item))
    scored.sort(key=lambda r: (-r[0], r[1], r[2]))
    return [row[3] for row in scored[:k]]


def _flush_remaining_tiers(mos: Any) -> None:
    """Flush remaining short-term windows into mid-term and analyze unanalyzed mid-term sessions."""
    stm = getattr(mos, "short_term_memory", None)
    updater = getattr(mos, "updater", None)
    if stm is not None and updater is not None and hasattr(updater, "process_short_term_to_mid_term"):
        orig_cap = getattr(stm, "max_capacity", 1)
        try:
            # Upstream Updater.process_short_term_to_mid_term() pops while len >= max_capacity.
            # Drain remaining QA pairs 1-by-1 faithfully to upstream eviction semantics.
            while len(stm.get_all()) > 0:
                stm.max_capacity = len(stm.get_all())
                updater.process_short_term_to_mid_term()
        finally:
            stm.max_capacity = orig_cap

    # Consolidate every mid-term session that still has unanalyzed pages into LTM.
    mtm = getattr(mos, "mid_term_memory", None)
    if mtm is not None and hasattr(mos, "force_mid_term_analysis"):
        max_rounds = max(1, len(getattr(mtm, "sessions", {}) or {}) + 1)
        for _ in range(max_rounds):
            has_unanalyzed = any(
                not p.get("analyzed", False)
                for sess in (getattr(mtm, "sessions", {}) or {}).values()
                for p in sess.get("details", [])
            )
            if not has_unanalyzed:
                break
            mos.force_mid_term_analysis()
            # Ensure heap stays ordered with any remaining unanalyzed session on top.
            mtm.rebuild_heap()


def handle_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    mos_cfg = _memoryos_cfg(cfg)
    ingest_cfg = dict(cfg.get("ingest") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    windows = list(payload.get("windows") or [])

    agent_response_stub = str(
        cfg.get("agent_response_stub")
        or ingest_cfg.get("agent_response_stub")
        or "(noted)"
    )
    flush_on_ingest = bool(
        cfg.get("flush_on_ingest", mos_cfg.get("flush_on_ingest", True))
    )

    storage = _storage_dir(cfg, namespace)
    provenance = _load_provenance(storage)
    mos, usage_stats = _build_memoryos(cfg, llm_backbone, namespace, read_only=False)

    add_sig = inspect.signature(mos.add_memory)
    add_params = set(add_sig.parameters.keys())
    ingested = 0
    with contextlib.redirect_stdout(sys.stderr):
        for window in windows:
            wid = str(window.get("window_id", ""))
            ts_last = str(window.get("ts_last", ""))
            window_text = "\n".join(str(line) for line in (window.get("lines") or []))

            kw: dict[str, Any] = {
                "user_input": window_text,
                "agent_response": agent_response_stub,
            }
            if "timestamp" in add_params and ts_last:
                kw["timestamp"] = ts_last
            mos.add_memory(**kw)
            provenance.append({"window_id": wid, "ts_last": ts_last})
            ingested += 1

        if flush_on_ingest and ingested > 0:
            _flush_remaining_tiers(mos)

    _save_provenance(storage, provenance)
    _save_usage(storage, usage_stats)
    return {
        "ok": True,
        "writer": "memoryos",
        "ingested_windows": ingested,
        "usage": usage_stats,
        "upstream_pin": _load_upstream_pin_info(),
    }


def handle_search(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    query = str(payload.get("query", ""))
    k = int(payload.get("k", 5))

    storage = _storage_dir(cfg, namespace)
    provenance = _load_provenance(storage)
    mos, _ = _build_memoryos(cfg, llm_backbone, namespace, read_only=False)

    retriever = getattr(mos, "retriever", None)
    if retriever is not None and hasattr(retriever, "retrieve_context"):
        with contextlib.redirect_stdout(sys.stderr):
            ctx = retriever.retrieve_context(user_query=query, user_id=namespace)
        if isinstance(ctx, dict):
            raw_hits: list[dict[str, Any]] = []
            seen_texts: set[str] = set()
            all_wids = [rec["window_id"] for rec in provenance if rec.get("window_id")]
            for bucket, entries in ctx.items():
                if not isinstance(entries, list):
                    continue
                for idx, entry in enumerate(entries):
                    text = (
                        str(
                            entry.get("knowledge")
                            or entry.get("meta_info")
                            or entry.get("summary")
                            or entry.get("user_input")
                            or entry
                        )
                        if isinstance(entry, dict)
                        else str(entry)
                    ).strip()
                    if text and text not in seen_texts:
                        seen_texts.add(text)
                        raw_hits.append(
                            {
                                "mem_id": _deterministic_id(namespace, f"ret_{bucket}", text, idx),
                                "text": text,
                                "created_at": str(entry.get("timestamp", "")) if isinstance(entry, dict) else "",
                                "writer": "memoryos",
                                "window_ids": all_wids,
                                "meta": {"tier": str(bucket), "via": "native_retriever"},
                                "raw": _strip_embeddings(entry if isinstance(entry, dict) else {"text": text}),
                            }
                        )
            if raw_hits:
                return {"ok": True, "writer": "memoryos", "items": raw_hits[:k]}

    items = _extract_tier_items(mos, namespace, provenance)
    return {"ok": True, "writer": "memoryos", "items": _bm25_search(query, items, k)}


def handle_export(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    namespace = str(payload.get("namespace", "default"))

    storage = _storage_dir(cfg, namespace)
    provenance = _load_provenance(storage)
    mos = _build_read_only_store(cfg, namespace)
    items = _extract_tier_items(mos, namespace, provenance)
    return {
        "ok": True,
        "writer": "memoryos",
        "items": items,
        "upstream_pin": _load_upstream_pin_info(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated MemoryOS worker (commit 587ed77)")
    parser.add_argument("command", choices=["ingest", "search", "export"])
    parser.add_argument("--input", dest="input_path", default=None)
    parser.add_argument("--output", dest="output_path", default=None)
    args = parser.parse_args(argv)

    try:
        payload = _load_payload(args.input_path)
        handlers = {
            "ingest": handle_ingest,
            "search": handle_search,
            "export": handle_export,
        }
        response = handlers[args.command](payload)
        _write_response(response, args.output_path)
        return 0
    except Exception as exc:  # noqa: BLE001
        _write_response({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.output_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
