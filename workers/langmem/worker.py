"""Isolated worker CLI for LangMem (langmem==0.0.30 @48e3c11)."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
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


def _extract_result_pair(entry: Any) -> tuple[str, str, dict[str, Any]]:
    if isinstance(entry, tuple) and len(entry) == 2:
        mem_id, content = entry
        return str(mem_id), _extract_memory_text(content), {"content": str(content)}
    mem_id = str(getattr(entry, "id", "") or uuid.uuid4().hex[:12])
    content = getattr(entry, "content", entry)
    raw = content.model_dump() if hasattr(content, "model_dump") else {"content": str(content)}
    return mem_id, _extract_memory_text(content), raw


def handle_ingest(payload: dict[str, Any]) -> dict[str, Any]:
    from langmem import create_memory_manager  # Imported inside the isolated worker venv

    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    windows = list(payload.get("windows") or [])

    enable_updates = bool(cfg.get("enable_updates", True))
    enable_inserts = bool(cfg.get("enable_inserts", True))
    enable_deletes = bool(cfg.get("enable_deletes", False))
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
        mgr_kwargs["instructions"] = str(custom_instructions)

    manager = create_memory_manager(llm_backbone, **mgr_kwargs)
    store_file = _store_path(cfg, namespace)
    existing_items = _load_store(store_file)
    by_id: dict[str, dict[str, Any]] = {str(it["mem_id"]): it for it in existing_items}

    ingested = 0
    for window in windows:
        wid = str(window.get("window_id", ""))
        ts_last = str(window.get("ts_last", ""))
        lines = list(window.get("lines") or [])
        messages = [{"role": "user", "content": str(line)} for line in lines]

        existing_tuples = [(mid, it["text"]) for mid, it in by_id.items()]
        invoke_payload: dict[str, Any] = {"messages": messages}
        if existing_tuples:
            invoke_payload["existing"] = existing_tuples

        results = manager.invoke(invoke_payload)
        for entry in results or []:
            mem_id, text, raw_obj = _extract_result_pair(entry)
            prev = by_id.get(mem_id)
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

    _save_store(store_file, list(by_id.values()))
    return {"ok": True, "writer": "langmem", "ingested_windows": ingested, "n_items": len(by_id)}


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated LangMem worker (langmem==0.0.30)")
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
