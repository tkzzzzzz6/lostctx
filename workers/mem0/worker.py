"""Isolated worker CLI for Mem0 (mem0ai==2.2.1 @0724291)."""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import sys
import urllib.request
from pathlib import Path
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


def _infer_embedding_dims(embedder_cfg: dict[str, Any]) -> int | None:
    explicit = embedder_cfg.get("embedding_dims")
    if explicit is not None:
        return int(explicit)
    model = str(embedder_cfg.get("model", "")).lower()
    if "bge-m3" in model:
        return 1024
    return None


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
        base_url = str(llm_cfg.get("openai_base_url") or "")
        if "deepseek" in base_url.lower() and not llm_cfg.get("api_key") and os.environ.get("DEEPSEEK_API_KEY"):
            llm_cfg["api_key"] = os.environ["DEEPSEEK_API_KEY"]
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


def _build_memory(
    cfg: dict[str, Any],
    llm_backbone: str,
    namespace: str,
    *,
    read_only_export: bool = False,
) -> Any:
    _bootstrap_env()
    mem0_cfg = _prepare_mem0_config(cfg, llm_backbone, namespace)

    if read_only_export:
        # Memory.get_all() only reads Qdrant payloads and never invokes the embedder;
        # avoid loading multi-GB sentence-transformer weights on read-only export calls.
        from mem0 import Memory
        from mem0.embeddings.mock import MockEmbeddings
        from mem0.utils.factory import EmbedderFactory

        orig_create = EmbedderFactory.create
        EmbedderFactory.create = classmethod(lambda cls, *a, **kw: MockEmbeddings())  # type: ignore[assignment]
        try:
            return Memory.from_config(mem0_cfg)
        finally:
            EmbedderFactory.create = orig_create  # type: ignore[assignment]

    embedder = mem0_cfg.get("embedder") or {}
    emb_cfg = embedder.get("config") or {}
    used_local_only_hint = False
    if embedder.get("provider") == "huggingface" and not emb_cfg.get("huggingface_base_url"):
        model_id = str(emb_cfg.get("model") or "")
        model_kwargs = dict(emb_cfg.get("model_kwargs") or {})
        if "local_files_only" not in model_kwargs and _is_hf_model_cached(model_id):
            model_kwargs["local_files_only"] = True
            emb_cfg["model_kwargs"] = model_kwargs
            embedder["config"] = emb_cfg
            mem0_cfg["embedder"] = embedder
            used_local_only_hint = True
        else:
            _ensure_hf_endpoint()

    from mem0 import Memory  # Imported inside the isolated worker venv

    try:
        return Memory.from_config(mem0_cfg)
    except Exception:  # noqa: BLE001
        if not used_local_only_hint:
            raise
        # Cache may be incomplete; retry online with endpoint fallback.
        mem0_cfg["embedder"]["config"]["model_kwargs"].pop("local_files_only", None)
        _ensure_hf_endpoint()
        return Memory.from_config(mem0_cfg)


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Mem0 worker (mem0ai==2.2.1)")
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
