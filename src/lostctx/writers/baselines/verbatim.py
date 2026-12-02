"""Baseline B2: Verbatim message storage (zero LLM calls, actor_id=speaker)."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from ..base import MemItem, WriterAdapter, bm25_rank, load_snapshot, save_snapshot


def _msg_field(msg: Any, key: str, default: Any = "") -> Any:
    if isinstance(msg, dict):
        return msg.get(key, default)
    return getattr(msg, key, default)


def _msg_to_dict(msg: Any) -> dict[str, Any]:
    if isinstance(msg, dict):
        return dict(msg)
    if is_dataclass(msg) and not isinstance(msg, type):
        return asdict(msg)
    return {
        "msg_id": _msg_field(msg, "msg_id", ""),
        "ts": _msg_field(msg, "ts", ""),
        "speaker": _msg_field(msg, "speaker", ""),
        "text": _msg_field(msg, "text", ""),
        "reply_to": _msg_field(msg, "reply_to", None),
        "reactions": dict(_msg_field(msg, "reactions", {}) or {}),
    }


class VerbatimWriter(WriterAdapter):
    """B2 baseline: stores raw window messages verbatim with `actor_id=speaker`.

    Analogous to Mem0 `infer=False`: performs zero LLM calls and uses deterministic
    offline lexical BM25 retrieval for `search()`.
    """

    name = "verbatim"

    def __init__(self, cfg: dict[str, Any], llm_backbone: str, namespace: str) -> None:
        super().__init__(cfg=cfg, llm_backbone=llm_backbone, namespace=namespace)
        self.persist_path: Path | None = (
            Path(cfg["persist_path"]) if cfg.get("persist_path") else None
        )
        self._items: list[MemItem] = []
        self._seen_ids: set[str] = set()

        if self.persist_path and self.persist_path.exists():
            self._items = load_snapshot(self.persist_path)
            self._seen_ids = {item.mem_id for item in self._items}

    def ingest(self, windows: list[dict[str, Any]]) -> None:
        for window in windows:
            wid = str(window["window_id"])
            channel = str(window.get("channel", ""))
            ts_last = str(window.get("ts_last", ""))
            lines = list(window.get("lines", []))
            messages = list(window.get("messages", []))

            if messages:
                pairs = list(zip(messages, lines)) if len(lines) == len(messages) else [
                    (msg, lines[i] if i < len(lines) else str(_msg_field(msg, "text", "")))
                    for i, msg in enumerate(messages)
                ]
                for idx, (msg, line) in enumerate(pairs):
                    msg_dict = _msg_to_dict(msg)
                    msg_id = str(msg_dict.get("msg_id") or f"m{idx:03d}")
                    speaker = str(msg_dict.get("speaker") or "unknown")
                    ts = str(msg_dict.get("ts") or ts_last)
                    mem_id = f"verbatim:{self.ns}:{wid}:{msg_id}"
                    if mem_id in self._seen_ids:
                        continue
                    self._seen_ids.add(mem_id)
                    self._items.append(
                        MemItem(
                            mem_id=mem_id,
                            text=str(line),
                            created_at=ts,
                            writer=self.name,
                            window_ids=[wid],
                            meta={
                                "actor_id": speaker,
                                "speaker": speaker,
                                "msg_id": msg_id,
                                "channel": channel,
                                "window_id": wid,
                                "infer": False,
                            },
                            raw={"message": msg_dict, "line": str(line)},
                        )
                    )
            else:
                for idx, line in enumerate(lines):
                    mem_id = f"verbatim:{self.ns}:{wid}:line{idx:03d}"
                    if mem_id in self._seen_ids:
                        continue
                    self._seen_ids.add(mem_id)
                    self._items.append(
                        MemItem(
                            mem_id=mem_id,
                            text=str(line),
                            created_at=ts_last,
                            writer=self.name,
                            window_ids=[wid],
                            meta={
                                "actor_id": "unknown",
                                "channel": channel,
                                "window_id": wid,
                                "infer": False,
                            },
                            raw={"line": str(line)},
                        )
                    )

        if self.persist_path:
            save_snapshot(self._items, self.persist_path)

    def search(self, query: str, k: int = 5) -> list[MemItem]:
        ranked = bm25_rank(query, self._items, k=k)
        return [item for item, _ in ranked]

    def export(self) -> list[MemItem]:
        return list(self._items)
