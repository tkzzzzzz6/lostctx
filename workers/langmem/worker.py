"""Isolated worker CLI for LangMem (langmem==0.0.30 @48e3c11)."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any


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


def _store_path(cfg: dict[str, Any], namespace: str) -> Path:
    explicit = cfg.get("store_path")
    if explicit:
        p = Path(str(explicit).replace("{ns}", namespace))
    else:
        store_dir = Path(str(cfg.get("store_dir") or "stores/langmem"))
        p = store_dir / f"{namespace}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_store(path: Path) -> list[dict[str, Any]]:
    if path.exists():
        return list(json.loads(path.read_text(encoding="utf-8")))
    return []


def _save_store(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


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


def _extract_memory_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if hasattr(content, "content"):
        return str(getattr(content, "content"))
    if hasattr(content, "model_dump"):
        dumped = content.model_dump()
        if isinstance(dumped, dict) and "content" in dumped:
            return str(dumped["content"])
        return json.dumps(dumped, ensure_ascii=False)
    if isinstance(content, dict):
        if "content" in content:
            return str(content["content"])
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _is_remove_doc(content: Any) -> bool:
    if hasattr(content, "__repr_name__") and content.__repr_name__() == "RemoveDoc":
        return True
    return type(content).__name__ == "RemoveDoc"


def _extract_raw(content: Any) -> dict[str, Any]:
    if hasattr(content, "model_dump"):
        dumped = content.model_dump()
        return dumped if isinstance(dumped, dict) else {"content": dumped}
    if isinstance(content, dict):
        return dict(content)
    return {"content": str(content)}


def _extract_result_pair(entry: Any) -> tuple[str, str, dict[str, Any], bool]:
    if isinstance(entry, tuple) and len(entry) == 2:
        mem_id, content = entry
        return (
            str(mem_id),
            _extract_memory_text(content),
            _extract_raw(content),
            _is_remove_doc(content),
        )
    mem_id = str(getattr(entry, "id", "") or uuid.uuid4().hex[:12])
    content = getattr(entry, "content", entry)
    return (
        mem_id,
        _extract_memory_text(content),
        _extract_raw(content),
        _is_remove_doc(content),
    )


_INIT_MODEL_PROVIDERS = {
    "anthropic",
    "bedrock",
    "cohere",
    "fireworks",
    "google_genai",
    "google_vertexai",
    "groq",
    "mistralai",
    "together",
}


def _parse_backbone(llm_backbone: str) -> tuple[str | None, str]:
    raw = llm_backbone.strip()
    if not raw:
        return None, ""
    if ":" in raw and not raw.startswith(("http://", "https://")):
        provider, model = raw.split(":", 1)
        return provider.strip().lower(), model.strip()
    if "/" in raw:
        prefix, rest = raw.split("/", 1)
        pref_low = prefix.strip().lower()
        if pref_low in {"openai", "deepseek", *_INIT_MODEL_PROVIDERS}:
            return pref_low, rest.strip()
    return None, raw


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


def _build_chat_model(cfg: dict[str, Any], llm_backbone: str) -> Any:
    """Construct a BaseChatModel (or LangChain model string) compatible with create_memory_manager.

    Supports DeepSeek OpenAI-compatible API (`base_url="https://api.deepseek.com/v1"`,
    `model="deepseek-chat"`, `api_key=os.environ["DEEPSEEK_API_KEY"]`), generic
    OpenAI-compatible endpoints (including vLLM), OpenAI native models, and
    LangChain `provider:model` strings (e.g. Anthropic).
    """
    llm_cfg = dict(cfg.get("llm") or {})
    decoding_cfg = dict(cfg.get("decoding") or {})

    provider, stripped_model = _parse_backbone(llm_backbone)
    model_override = (
        llm_cfg.get("api_model")
        or llm_cfg.get("model")
        or cfg.get("api_model")
        or cfg.get("model")
    )
    model_name = str(model_override).strip() if model_override else stripped_model

    base_url = (
        llm_cfg.get("base_url")
        or llm_cfg.get("api_base")
        or cfg.get("base_url")
        or cfg.get("api_base")
    )
    api_base_env = llm_cfg.get("api_base_env") or cfg.get("api_base_env")
    if not base_url and api_base_env:
        base_url = os.environ.get(str(api_base_env), "").strip() or None

    api_key = llm_cfg.get("api_key") or cfg.get("api_key")
    api_key_env = llm_cfg.get("api_key_env") or cfg.get("api_key_env")
    if not api_key and api_key_env:
        api_key = os.environ.get(str(api_key_env), "").strip() or None

    if "temperature" in llm_cfg:
        temperature = llm_cfg["temperature"]
    elif "temperature" in cfg:
        temperature = cfg["temperature"]
    elif "temperature" in decoding_cfg:
        temperature = decoding_cfg["temperature"]
    else:
        temperature = 0.0

    extra_body = llm_cfg.get("extra_body") or cfg.get("extra_body")
    timeout = llm_cfg.get("timeout") if "timeout" in llm_cfg else cfg.get("timeout")
    max_retries = (
        llm_cfg.get("max_retries") if "max_retries" in llm_cfg else cfg.get("max_retries")
    )

    is_deepseek = (
        provider == "deepseek"
        or model_name.lower().startswith("deepseek")
        or (isinstance(base_url, str) and "deepseek" in base_url.lower())
    )
    is_openai_compat = (
        is_deepseek
        or bool(base_url)
        or provider == "openai"
        or model_name.lower().startswith(("gpt-", "o1", "o3", "o4"))
    )

    if is_openai_compat:
        from langchain_openai import ChatOpenAI  # Imported inside the isolated worker venv

        if is_deepseek:
            eff_model = model_name or os.environ.get("DEEPSEEK_MODEL", "").strip() or "deepseek-chat"
            eff_base_url = (
                str(base_url).strip()
                if base_url
                else (os.environ.get("DEEPSEEK_BASE_URL", "").strip() or "https://api.deepseek.com/v1")
            )
            eff_api_key = (
                str(api_key).strip()
                if api_key
                else os.environ.get("DEEPSEEK_API_KEY", "").strip()
            )
            if not eff_api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY is required when using a DeepSeek backbone with LangMem."
                )
        else:
            eff_model = model_name
            eff_base_url = (
                str(base_url).strip()
                if base_url
                else (
                    os.environ.get("OPENAI_BASE_URL", "").strip()
                    or os.environ.get("OPENAI_API_BASE", "").strip()
                    or None
                )
            )
            eff_api_key = (
                str(api_key).strip()
                if api_key
                else (
                    os.environ.get("OPENAI_API_KEY", "").strip()
                    or (
                        (os.environ.get("VLLM_API_KEY", "").strip() or "EMPTY")
                        if eff_base_url
                        else None
                    )
                )
            )

        _ensure_loopback_no_proxy(eff_base_url)
        kwargs: dict[str, Any] = {"model": eff_model}
        if eff_base_url:
            kwargs["base_url"] = eff_base_url
            kwargs["use_responses_api"] = False
        if eff_api_key:
            kwargs["api_key"] = eff_api_key
        if temperature is not None and not eff_model.lower().startswith(("o1", "o3", "o4")):
            kwargs["temperature"] = float(temperature)
        eff_extra_body = dict(extra_body) if isinstance(extra_body, dict) else {}
        if is_deepseek:
            eff_extra_body.setdefault("thinking", {"type": "disabled"})
        elif "qwen" in eff_model.lower():
            ctk = dict(eff_extra_body.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", False)
            eff_extra_body["chat_template_kwargs"] = ctk
        if eff_extra_body:
            kwargs["extra_body"] = eff_extra_body
        if timeout is not None:
            kwargs["timeout"] = float(timeout)
        if max_retries is not None:
            kwargs["max_retries"] = int(max_retries)
        for opt_key in ("top_p", "seed"):
            val = llm_cfg.get(opt_key, decoding_cfg.get(opt_key))
            if val is not None:
                kwargs[opt_key] = val
        return ChatOpenAI(**kwargs)

    if provider in _INIT_MODEL_PROVIDERS:
        return f"{provider}:{model_name}"
    return model_name or llm_backbone


def handle_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    from langchain_core.callbacks import BaseCallbackHandler  # Imported inside the isolated worker venv
    from langmem import create_memory_manager  # Imported inside the isolated worker venv

    class _UsageTracker(BaseCallbackHandler):
        def __init__(self) -> None:
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.cached_tokens = 0
            self.reasoning_tokens = 0
            self.llm_calls = 0
            self.llm_latency_sec = 0.0
            self._call_starts: dict[str, float] = {}
            self.model_versions: list[str] = []

        def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: Any = None, **kwargs: Any) -> None:  # noqa: ARG002
            key = str(run_id) if run_id is not None else "__default__"
            self._call_starts[key] = time.perf_counter()

        def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: Any = None, **kwargs: Any) -> None:  # noqa: ARG002
            key = str(run_id) if run_id is not None else "__default__"
            self._call_starts[key] = time.perf_counter()

        def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:  # noqa: ARG002
            key = str(run_id) if run_id is not None else "__default__"
            t_start = self._call_starts.pop(key, None)
            if t_start is not None:
                self.llm_latency_sec += max(0.0, time.perf_counter() - t_start)
            self.llm_calls += 1
            llm_out = getattr(response, "llm_output", None) or {}
            model_name = llm_out.get("model_name") or llm_out.get("model")
            if model_name and str(model_name) not in self.model_versions:
                self.model_versions.append(str(model_name))
            token_usage = llm_out.get("token_usage") or {}
            p_tok = int(token_usage.get("prompt_tokens", 0) or 0)
            c_tok = int(token_usage.get("completion_tokens", 0) or 0)
            p_det = token_usage.get("prompt_tokens_details") or {}
            c_det = token_usage.get("completion_tokens_details") or {}
            cached = int(token_usage.get("cached_tokens") or p_det.get("cached_tokens") or 0)
            reas = int(token_usage.get("reasoning_tokens") or c_det.get("reasoning_tokens") or 0)
            if p_tok == 0 and c_tok == 0:
                for gen_list in getattr(response, "generations", None) or []:
                    for gen in gen_list or []:
                        msg = getattr(gen, "message", None)
                        meta = getattr(msg, "usage_metadata", None) or {}
                        resp_meta = getattr(msg, "response_metadata", None) or {}
                        mn = resp_meta.get("model_name") or resp_meta.get("model")
                        if mn and str(mn) not in self.model_versions:
                            self.model_versions.append(str(mn))
                        p_tok += int(meta.get("input_tokens", 0) or 0)
                        c_tok += int(meta.get("output_tokens", 0) or 0)
                        in_det = meta.get("input_token_details") or {}
                        out_det = meta.get("output_token_details") or {}
                        cached += int(in_det.get("cache_read", 0) or 0)
                        reas += int(out_det.get("reasoning", 0) or 0)
            self.prompt_tokens += p_tok
            self.completion_tokens += c_tok
            self.cached_tokens += cached
            self.reasoning_tokens += reas

        def to_dict(self) -> dict[str, Any]:
            return {
                "llm_calls": self.llm_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "llm_latency_sec": round(self.llm_latency_sec, 4),
                "model_versions": list(self.model_versions),
            }

    cfg = dict(payload.get("cfg") or {})
    mgr_cfg = dict(cfg.get("manager_config") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    windows = list(payload.get("windows") or [])

    enable_updates = bool(cfg.get("enable_updates", mgr_cfg.get("enable_updates", True)))
    enable_inserts = bool(cfg.get("enable_inserts", mgr_cfg.get("enable_inserts", True)))
    enable_deletes = bool(cfg.get("enable_deletes", mgr_cfg.get("enable_deletes", False)))
    custom_instructions = cfg.get("custom_instructions")

    mgr_sig = inspect.signature(create_memory_manager)
    mgr_kwargs: dict[str, Any] = {}
    if "enable_updates" in mgr_sig.parameters:
        mgr_kwargs["enable_updates"] = enable_updates
    if "enable_inserts" in mgr_sig.parameters:
        mgr_kwargs["enable_inserts"] = enable_inserts
    if "enable_deletes" in mgr_sig.parameters:
        mgr_kwargs["enable_deletes"] = enable_deletes
    if custom_instructions and "instructions" in mgr_sig.parameters:
        default_inst = mgr_sig.parameters["instructions"].default
        if isinstance(default_inst, str) and default_inst.strip():
            mgr_kwargs["instructions"] = f"{default_inst}\n\n{str(custom_instructions).strip()}"
        else:
            mgr_kwargs["instructions"] = str(custom_instructions)

    model = _build_chat_model(cfg, llm_backbone)
    manager = create_memory_manager(model, **mgr_kwargs)
    store_file = _store_path(cfg, namespace)
    existing_items = _load_store(store_file)
    by_id: dict[str, dict[str, Any]] = {str(it["mem_id"]): it for it in existing_items}

    usage_tracker = _UsageTracker()
    ingested = 0
    for window in windows:
        wid = str(window.get("window_id", ""))
        ts_last = str(window.get("ts_last", ""))
        lines = list(window.get("lines") or [])
        messages = [{"role": "user", "content": str(line)} for line in lines]

        # Pass existing memories as 3-tuples matching langmem's Memory schema so
        # trustcall PatchDoc updates work across multi-window ingestion.
        existing_tuples = [
            (mid, "Memory", {"content": str(it["text"])}) for mid, it in by_id.items()
        ]
        invoke_payload: dict[str, Any] = {"messages": messages}
        if existing_tuples:
            invoke_payload["existing"] = existing_tuples

        results = manager.invoke(invoke_payload, config={"callbacks": [usage_tracker]})
        for entry in results or []:
            mem_id, text, raw_obj, is_removed = _extract_result_pair(entry)
            if is_removed:
                by_id.pop(mem_id, None)
                continue
            prev = by_id.get(mem_id)
            if prev is not None and text == str(prev.get("text", "")):
                # MemoryManager.invoke retains untouched existing memories verbatim;
                # preserve original provenance instead of falsely marking them updated.
                continue
            prev_wids = list(prev.get("window_ids") or []) if prev else []
            if wid and wid not in prev_wids:
                prev_wids.append(wid)
            by_id[mem_id] = {
                "mem_id": mem_id,
                "text": text,
                "created_at": prev["created_at"] if prev and prev.get("created_at") else ts_last,
                "writer": "langmem",
                "window_ids": prev_wids,
                "meta": {
                    "updated": prev is not None,
                    "last_window_id": wid,
                    "enable_updates": enable_updates,
                },
                "raw": raw_obj,
            }
        ingested += 1

    usage_dict = usage_tracker.to_dict()
    low_bb = str(llm_backbone or "").lower()
    if ("deepseek" in low_bb or "qwen" in low_bb) and int(usage_dict.get("reasoning_tokens", 0)) > 0:
        raise RuntimeError(
            f"Thinking guard triggered in LangMem: reasoning_tokens={usage_dict['reasoning_tokens']} "
            f"(backbone={llm_backbone})"
        )
    _save_store(store_file, list(by_id.values()))
    usage_path = cfg.get("usage_path")
    if usage_path:
        up = Path(str(usage_path).replace("{ns}", namespace))
        up.parent.mkdir(parents=True, exist_ok=True)
        up.write_text(json.dumps(usage_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "ok": True,
        "writer": "langmem",
        "ingested_windows": ingested,
        "n_items": len(by_id),
        "usage": usage_dict,
    }


def handle_search(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    namespace = str(payload.get("namespace", "default"))
    query = str(payload.get("query", ""))
    k = int(payload.get("k", 5))

    items = _load_store(_store_path(cfg, namespace))
    return {"ok": True, "writer": "langmem", "items": _bm25_search(query, items, k)}


def handle_export(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    namespace = str(payload.get("namespace", "default"))

    items = _load_store(_store_path(cfg, namespace))
    return {"ok": True, "writer": "langmem", "items": items}


def handle_batch_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    """Ingest, export, and optionally search multiple seeds concurrently in one LangMem process."""
    import concurrent.futures
    import threading

    base_cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    checkpoint_dir = Path(str(payload["checkpoint_dir"]))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    jobs = list(payload.get("jobs") or [])
    max_workers = max(1, int(payload.get("max_workers", 6)))
    force = bool(payload.get("force", False))

    pending = [j for j in jobs if force or not (checkpoint_dir / f"{j['seed_id']}.json").is_file()]
    skipped = len(jobs) - len(pending)
    completed = 0
    errors: list[dict[str, str]] = []
    prog_lock = threading.Lock()

    def _run_one(job: dict[str, Any]) -> tuple[str, int, str | None]:
        seed_id = str(job["seed_id"])
        ns = str(job["namespace"])
        ckpt = checkpoint_dir / f"{seed_id}.json"
        try:
            t_seed0 = time.perf_counter()
            t_ing0 = time.perf_counter()
            ing_res = handle_ingest(
                {"cfg": base_cfg, "llm_backbone": llm_backbone, "namespace": ns, "windows": job["windows"]}
            )
            ingest_sec = time.perf_counter() - t_ing0
            t_exp0 = time.perf_counter()
            exp_res = handle_export({"cfg": base_cfg, "llm_backbone": llm_backbone, "namespace": ns})
            export_sec = time.perf_counter() - t_exp0
            search_hits: list[dict[str, Any]] = []
            search_sec = 0.0
            if job.get("search_query"):
                t_s0 = time.perf_counter()
                s_res = handle_search(
                    {
                        "cfg": base_cfg,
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
                "writer": "langmem",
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
            return seed_id, len(record["items"]), None
        except Exception as exc:  # noqa: BLE001
            return seed_id, 0, f"{type(exc).__name__}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sid, n_it, err in pool.map(_run_one, pending):
            with prog_lock:
                if err:
                    errors.append({"seed_id": sid, "error": err})
                    print(f"[langmem-batch] ERROR {sid}: {err}", file=sys.stderr, flush=True)
                else:
                    completed += 1
                    print(f"[langmem-batch] {skipped+completed}/{len(jobs)} {sid}: {n_it} items", file=sys.stderr, flush=True)

    return {"ok": len(errors) == 0, "writer": "langmem", "completed": completed, "skipped": skipped, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated LangMem worker (langmem==0.0.30)")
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
