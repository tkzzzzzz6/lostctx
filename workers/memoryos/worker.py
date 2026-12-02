"""Isolated worker CLI for MemoryOS (BAI-LAB/MemoryOS @587ed77)."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import sys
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


def _storage_dir(cfg: dict[str, Any], namespace: str) -> Path:
    base = str(cfg.get("data_storage_path") or "stores/memoryos/{ns}")
    p = Path(base.replace("{ns}", namespace))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _provenance_path(storage: Path) -> Path:
    return storage / "_window_provenance.json"


def _load_provenance(storage: Path) -> list[dict[str, str]]:
    p = _provenance_path(storage)
    if p.exists():
        return list(json.loads(p.read_text(encoding="utf-8")))
    return []


def _save_provenance(storage: Path, records: list[dict[str, str]]) -> None:
    _provenance_path(storage).write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _build_memoryos(cfg: dict[str, Any], llm_backbone: str, namespace: str) -> Any:
    try:
        from memoryos import Memoryos  # type: ignore[import-not-found]
    except ImportError:
        from memoryos.memoryos import Memoryos  # type: ignore[import-not-found]

    storage = _storage_dir(cfg, namespace)
    api_key = cfg.get("openai_api_key") or os.environ.get("OPENAI_API_KEY", "")
    base_url = cfg.get("openai_base_url") or os.environ.get("OPENAI_BASE_URL")

    sig = inspect.signature(Memoryos.__init__)
    params = set(sig.parameters.keys())
    kwargs: dict[str, Any] = {}
    candidate_args: dict[str, Any] = {
        "user_id": namespace,
        "assistant_id": str(cfg.get("assistant_id", "aide")),
        "openai_api_key": api_key,
        "openai_base_url": base_url,
        "data_storage_path": str(storage),
        "llm_model": llm_backbone or str(cfg.get("llm_model", "")),
        "embedding_model_name": cfg.get("embedding_model_name", "BAAI/bge-m3"),
    }
    for key, value in candidate_args.items():
        if key in params and value is not None:
            kwargs[key] = value
    return Memoryos(**kwargs)


def _deterministic_id(namespace: str, tier: str, text: str, idx: int) -> str:
    digest = hashlib.sha256(f"{namespace}:{tier}:{idx}:{text}".encode("utf-8")).hexdigest()[:10]
    return f"memoryos:{tier}:{digest}"


def _extract_tier_items(mos: Any, namespace: str, provenance: list[dict[str, str]]) -> list[dict[str, Any]]:
    all_wids = [rec["window_id"] for rec in provenance if rec.get("window_id")]
    ts_by_wid = {rec["window_id"]: rec.get("ts_last", "") for rec in provenance}
    default_ts = provenance[-1].get("ts_last", "") if provenance else ""

    items: list[dict[str, Any]] = []

    # 1. Short-term memory entries
    stm = getattr(mos, "short_term_memory", None)
    stm_entries = getattr(stm, "memory", None) or getattr(stm, "memories", None) or []
    for idx, entry in enumerate(stm_entries):
        if isinstance(entry, dict):
            text = str(entry.get("user_input", "") or entry.get("content", "")).strip()
            ts = str(entry.get("timestamp", default_ts))
            matched_wids = [
                rec["window_id"] for rec in provenance if rec.get("ts_last") == ts
            ] or (all_wids[-1:] if all_wids else [])
            if text:
                items.append(
                    {
                        "mem_id": _deterministic_id(namespace, "stm", text, idx),
                        "text": text,
                        "created_at": ts,
                        "writer": "memoryos",
                        "window_ids": matched_wids,
                        "meta": {"tier": "short_term"},
                        "raw": entry,
                    }
                )

    # 2. Mid-term memory sessions/summaries
    mtm = getattr(mos, "mid_term_memory", None)
    sessions = getattr(mtm, "sessions", None) or {}
    session_iter = sessions.values() if isinstance(sessions, dict) else (sessions or [])
    for idx, session in enumerate(session_iter):
        if isinstance(session, dict):
            summary = str(session.get("summary", "") or "").strip()
            ts = str(session.get("last_visit_time", "") or session.get("timestamp", default_ts))
            if summary:
                items.append(
                    {
                        "mem_id": _deterministic_id(namespace, "mtm", summary, idx),
                        "text": summary,
                        "created_at": ts,
                        "writer": "memoryos",
                        "window_ids": list(all_wids),
                        "meta": {"tier": "mid_term", "keywords": session.get("summary_keywords", [])},
                        "raw": session,
                    }
                )

    # 3. Long-term memory (user profile / knowledge)
    ltm = getattr(mos, "long_term_memory", None)
    if ltm is not None:
        for attr_name in ("user_knowledge", "assistant_knowledge", "knowledge"):
            entries = getattr(ltm, attr_name, None) or []
            for idx, entry in enumerate(entries):
                text = (
                    str(entry.get("knowledge", "") or entry.get("content", ""))
                    if isinstance(entry, dict)
                    else str(entry)
                ).strip()
                if not text:
                    continue
                ts = str(entry.get("timestamp", default_ts)) if isinstance(entry, dict) else default_ts
                matched = [w for w, t in ts_by_wid.items() if t and t == ts] or list(all_wids)
                items.append(
                    {
                        "mem_id": _deterministic_id(namespace, f"ltm_{attr_name}", text, idx),
                        "text": text,
                        "created_at": ts,
                        "writer": "memoryos",
                        "window_ids": matched,
                        "meta": {"tier": "long_term", "bucket": attr_name},
                        "raw": entry if isinstance(entry, dict) else {"text": text},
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


def handle_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    windows = list(payload.get("windows") or [])

    storage = _storage_dir(cfg, namespace)
    provenance = _load_provenance(storage)
    mos = _build_memoryos(cfg, llm_backbone, namespace)

    add_sig = inspect.signature(mos.add_memory)
    add_params = set(add_sig.parameters.keys())
    ingested = 0
    for window in windows:
        wid = str(window.get("window_id", ""))
        ts_last = str(window.get("ts_last", ""))
        window_text = "\n".join(str(line) for line in (window.get("lines") or []))

        kw: dict[str, Any] = {
            "user_input": window_text,
            "agent_response": "(noted)",
        }
        if "timestamp" in add_params and ts_last:
            kw["timestamp"] = ts_last
        mos.add_memory(**kw)
        provenance.append({"window_id": wid, "ts_last": ts_last})
        ingested += 1

    _save_provenance(storage, provenance)
    return {"ok": True, "writer": "memoryos", "ingested_windows": ingested}


def handle_search(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    query = str(payload.get("query", ""))
    k = int(payload.get("k", 5))

    storage = _storage_dir(cfg, namespace)
    provenance = _load_provenance(storage)
    mos = _build_memoryos(cfg, llm_backbone, namespace)

    # Prefer native retriever when available; fall back to lexical ranking over exported tiers.
    retriever = getattr(mos, "retriever", None)
    if retriever is not None and hasattr(retriever, "retrieve_context"):
        ctx = retriever.retrieve_context(user_query=query, user_id=namespace)
        if isinstance(ctx, dict):
            raw_hits: list[dict[str, Any]] = []
            all_wids = [rec["window_id"] for rec in provenance if rec.get("window_id")]
            for bucket, entries in ctx.items():
                if not isinstance(entries, list):
                    continue
                for idx, entry in enumerate(entries):
                    text = (
                        str(entry.get("knowledge") or entry.get("summary") or entry.get("user_input") or entry)
                        if isinstance(entry, dict)
                        else str(entry)
                    ).strip()
                    if text:
                        raw_hits.append(
                            {
                                "mem_id": _deterministic_id(namespace, f"ret_{bucket}", text, idx),
                                "text": text,
                                "created_at": str(entry.get("timestamp", "")) if isinstance(entry, dict) else "",
                                "writer": "memoryos",
                                "window_ids": all_wids,
                                "meta": {"tier": str(bucket), "via": "native_retriever"},
                                "raw": entry if isinstance(entry, dict) else {"text": text},
                            }
                        )
            if raw_hits:
                return {"ok": True, "writer": "memoryos", "items": raw_hits[:k]}

    items = _extract_tier_items(mos, namespace, provenance)
    return {"ok": True, "writer": "memoryos", "items": _bm25_search(query, items, k)}


def handle_export(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))

    storage = _storage_dir(cfg, namespace)
    provenance = _load_provenance(storage)
    mos = _build_memoryos(cfg, llm_backbone, namespace)
    items = _extract_tier_items(mos, namespace, provenance)
    return {"ok": True, "writer": "memoryos", "items": items}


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
