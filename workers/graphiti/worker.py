"""Isolated worker CLI for Graphiti (graphiti-core==0.31.1 @417c3a1)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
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


def _parse_ts(ts_value: Any) -> dt.datetime:
    if isinstance(ts_value, dt.datetime):
        return ts_value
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


def _sidecar_path(cfg: dict[str, Any], namespace: str) -> Path | None:
    state_dir = cfg.get("state_dir")
    if not state_dir:
        return None
    p = Path(str(state_dir)) / f"graphiti_{namespace}_episodes.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_episode_map(cfg: dict[str, Any], namespace: str) -> dict[str, str]:
    path = _sidecar_path(cfg, namespace)
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_episode_map(cfg: dict[str, Any], namespace: str, mapping: dict[str, str]) -> None:
    path = _sidecar_path(cfg, namespace)
    if path:
        path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_graphiti(cfg: dict[str, Any]) -> Any:
    from graphiti_core import Graphiti  # Imported inside the isolated worker venv

    driver_cfg = dict(cfg.get("driver") or {})
    return Graphiti(**driver_cfg)


def _edge_to_item(edge: Any, episode_map: dict[str, str]) -> dict[str, Any]:
    raw_eps = list(getattr(edge, "episodes", None) or [])
    window_ids = [episode_map.get(str(ep), str(ep)) for ep in raw_eps if ep]
    valid_at = getattr(edge, "valid_at", None)
    invalid_at = getattr(edge, "invalid_at", None)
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
            "edge_name": str(getattr(edge, "name", "")),
            "episodes": [str(ep) for ep in raw_eps],
        },
        "raw": {
            "uuid": str(getattr(edge, "uuid", "")),
            "fact": str(getattr(edge, "fact", "")),
            "source_node_uuid": str(getattr(edge, "source_node_uuid", "")),
            "target_node_uuid": str(getattr(edge, "target_node_uuid", "")),
            "valid_at": str(valid_at) if valid_at is not None else None,
            "invalid_at": str(invalid_at) if invalid_at is not None else None,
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
        },
    }


async def _aingest(payload: dict[str, Any]) -> dict[str, Any]:
    from graphiti_core.nodes import EpisodeType

    cfg = dict(payload.get("cfg") or {})
    namespace = str(payload.get("namespace", "default"))
    windows = list(payload.get("windows") or [])

    g = _build_graphiti(cfg)
    episode_map = _load_episode_map(cfg, namespace)
    ingested = 0
    try:
        for window in windows:
            wid = str(window.get("window_id", ""))
            channel = str(window.get("channel", ""))
            body = "\n".join(str(line) for line in (window.get("lines") or []))
            ref_time = _parse_ts(window.get("ts_last"))

            result = await g.add_episode(
                name=wid,
                episode_body=body,
                source_description=f"WorkChat {channel}".strip(),
                reference_time=ref_time,
                source=EpisodeType.message,
                group_id=namespace,
            )
            ep_obj = getattr(result, "episode", None)
            if ep_obj is not None and getattr(ep_obj, "uuid", None):
                episode_map[str(ep_obj.uuid)] = wid
            episode_map[wid] = wid
            ingested += 1
    finally:
        close_fn = getattr(g, "close", None)
        if callable(close_fn):
            maybe_coro = close_fn()
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro

    _save_episode_map(cfg, namespace, episode_map)
    return {"ok": True, "writer": "graphiti", "ingested_windows": ingested}


async def _asearch(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(payload.get("cfg") or {})
    namespace = str(payload.get("namespace", "default"))
    query = str(payload.get("query", ""))
    k = int(payload.get("k", 5))

    episode_map = _load_episode_map(cfg, namespace)
    g = _build_graphiti(cfg)
    try:
        edges = await g.search(query, group_ids=[namespace], num_results=k)
        items = [_edge_to_item(edge, episode_map) for edge in edges]
    finally:
        close_fn = getattr(g, "close", None)
        if callable(close_fn):
            maybe_coro = close_fn()
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro
    return {"ok": True, "writer": "graphiti", "items": items}


async def _aexport(payload: dict[str, Any]) -> dict[str, Any]:
    """Export both temporal edges (`kind=edge`) and entity node summaries (`kind=summary`)."""
    from graphiti_core.edges import EntityEdge
    from graphiti_core.nodes import EntityNode

    cfg = dict(payload.get("cfg") or {})
    namespace = str(payload.get("namespace", "default"))

    episode_map = _load_episode_map(cfg, namespace)
    all_window_ids = sorted(set(episode_map.values()))
    g = _build_graphiti(cfg)
    items: list[dict[str, Any]] = []
    try:
        edges = await EntityEdge.get_by_group_ids(g.driver, [namespace])
        for edge in edges:
            items.append(_edge_to_item(edge, episode_map))

        nodes = await EntityNode.get_by_group_ids(g.driver, [namespace])
        for node in nodes:
            summary_item = _node_to_summary_item(node, all_window_ids)
            if summary_item is not None:
                items.append(summary_item)
    finally:
        close_fn = getattr(g, "close", None)
        if callable(close_fn):
            maybe_coro = close_fn()
            if asyncio.iscoroutine(maybe_coro):
                await maybe_coro
    return {"ok": True, "writer": "graphiti", "items": items}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Graphiti worker (graphiti-core==0.31.1)")
    parser.add_argument("command", choices=["ingest", "search", "export"])
    parser.add_argument("--input", dest="input_path", default=None)
    parser.add_argument("--output", dest="output_path", default=None)
    args = parser.parse_args(argv)

    try:
        payload = _load_payload(args.input_path)
        handlers = {
            "ingest": _aingest,
            "search": _asearch,
            "export": _aexport,
        }
        response = asyncio.run(handlers[args.command](payload))
        _write_response(response, args.output_path)
        return 0
    except Exception as exc:  # noqa: BLE001
        _write_response({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, args.output_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
