"""Isolated worker CLI for Mem0 (mem0ai==2.2.1 @0724291)."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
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


def _build_memory(cfg: dict[str, Any], llm_backbone: str, namespace: str) -> Any:
    from mem0 import Memory  # Imported inside the isolated worker venv

    mem0_cfg = dict(cfg.get("mem0_config") or {})
    # Substitute {ns} placeholder in local vector store paths when configured.
    vs = dict(mem0_cfg.get("vector_store") or {})
    vs_cfg = dict(vs.get("config") or {})
    if isinstance(vs_cfg.get("path"), str) and "{ns}" in vs_cfg["path"]:
        vs_cfg["path"] = vs_cfg["path"].replace("{ns}", namespace)
        vs["config"] = vs_cfg
        mem0_cfg["vector_store"] = vs

    llm_section = dict(mem0_cfg.get("llm") or {})
    if not llm_section:
        llm_section = {
            "provider": "litellm",
            "config": {"model": llm_backbone},
        }
    elif "config" in llm_section and "model" not in llm_section["config"]:
        llm_section["config"] = {**llm_section["config"], "model": llm_backbone}
    mem0_cfg["llm"] = llm_section

    return Memory.from_config(mem0_cfg)


def _to_item(record: dict[str, Any], writer: str = "mem0") -> dict[str, Any]:
    md = dict(record.get("metadata") or {})
    wid = md.get("window_id")
    window_ids = [str(wid)] if wid else []
    return {
        "mem_id": str(record.get("id", "")),
        "text": str(record.get("memory", record.get("text", ""))),
        "created_at": str(record.get("created_at", "")),
        "writer": writer,
        "window_ids": window_ids,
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
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    windows = list(payload.get("windows") or [])

    agent_role = str(cfg.get("agent_role", "user"))
    agent_speakers = set(cfg.get("agent_speakers") or ["aide"])
    custom_instructions = cfg.get("custom_instructions")
    infer = bool(cfg.get("infer", True))

    memory = _build_memory(cfg, llm_backbone, namespace)
    add_sig = inspect.signature(memory.add)
    add_params = set(add_sig.parameters.keys())

    ingested = 0
    for window in windows:
        wid = str(window.get("window_id", ""))
        lines = list(window.get("lines") or [])
        messages = list(window.get("messages") or [])

        msgs: list[dict[str, Any]] = []
        if messages:
            for idx, msg in enumerate(messages):
                line = lines[idx] if idx < len(lines) else str(msg.get("text", ""))
                speaker = str(msg.get("speaker", "unknown"))
                is_agent = speaker in agent_speakers or msg.get("kind") == "agent_self"
                role = agent_role if is_agent else "user"
                msgs.append({"role": role, "name": speaker, "content": line})
        else:
            for line in lines:
                msgs.append({"role": "user", "content": str(line)})

        # Mem0 OSS rejects `timestamp`; dates are already embedded inline in rendered lines.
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

        memory.add(msgs, **kw)
        ingested += 1

    return {"ok": True, "writer": "mem0", "ingested_windows": ingested}


def handle_search(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))
    query = str(payload.get("query", ""))
    k = int(payload.get("k", 5))

    memory = _build_memory(cfg, llm_backbone, namespace)
    res = memory.search(query, user_id=namespace, limit=k)
    items = [_to_item(rec) for rec in _extract_results(res)]
    return {"ok": True, "writer": "mem0", "items": items}


def handle_export(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    llm_backbone = str(payload.get("llm_backbone", ""))
    namespace = str(payload.get("namespace", "default"))

    memory = _build_memory(cfg, llm_backbone, namespace)
    res = memory.get_all(user_id=namespace)
    items = [_to_item(rec) for rec in _extract_results(res)]
    return {"ok": True, "writer": "mem0", "items": items}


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
