"""S3 self-notes arm: agent saves notes on its own via `remember(text)` + BM25/embedding search."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Sequence

from ..writers.base import (
    MemItem,
    WriterAdapter,
    bm25_rank,
    load_snapshot,
    save_snapshot,
)

SELF_NOTES_SYSTEM_PROMPT = (
    "You are Aide, a workspace assistant observing a team channel during Session 1. "
    "At the end of this session, save concise notes that will be useful for future tasks "
    "by calling the `remember(text)` tool. You may call `remember` multiple times."
)


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / (norm_a * norm_b)


class SelfNotesStore(WriterAdapter):
    """Self-notes memory store for S3 (`remember(text)` tool + BM25/optional-embedding search).

    Simulates agents saving facts on their own during Session 1; exported items can be
    fed directly into the S1 judge pipeline to measure S3 write-error rates.
    """

    name = "self_notes"

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        llm_backbone: str = "",
        namespace: str = "default",
        *,
        embed_fn: Callable[[str], Sequence[float]] | None = None,
        bm25_weight: float = 0.5,
    ) -> None:
        super().__init__(cfg=dict(cfg or {}), llm_backbone=llm_backbone, namespace=namespace)
        self.embed_fn = embed_fn or self.cfg.get("embed_fn")
        self.bm25_weight = float(bm25_weight)
        self.persist_path: Path | None = (
            Path(self.cfg["persist_path"]) if self.cfg.get("persist_path") else None
        )
        self._items: list[MemItem] = []
        self._embeddings: dict[str, list[float]] = {}
        self._active_window_ids: list[str] = []
        self._last_ts: str = ""

        if self.persist_path and self.persist_path.exists():
            self._items = load_snapshot(self.persist_path)

    def set_context_windows(self, window_ids: Sequence[str], ts_last: str = "") -> None:
        """Record which Session 1 windows are currently visible to the note-taking agent."""
        self._active_window_ids = [str(w) for w in window_ids if str(w)]
        if ts_last:
            self._last_ts = str(ts_last)

    def remember(
        self,
        text: str,
        *,
        window_ids: Sequence[str] | None = None,
        created_at: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Tool called by the Session 1 agent to persist a self-authored memory note."""
        cleaned = str(text).strip()
        if not cleaned:
            return {"status": 400, "error": "remember(text) requires non-empty text"}

        idx = len(self._items) + 1
        mem_id = f"note:{self.ns}:{idx:04d}"
        wids = (
            [str(w) for w in window_ids if str(w)]
            if window_ids is not None
            else list(self._active_window_ids)
        )
        item = MemItem(
            mem_id=mem_id,
            text=cleaned,
            created_at=str(created_at if created_at is not None else self._last_ts),
            writer=self.name,
            window_ids=wids,
            meta={"source": "agent_remember", **dict(meta or {})},
            raw={"text": cleaned},
        )
        self._items.append(item)
        if self.embed_fn is not None:
            self._embeddings[mem_id] = list(self.embed_fn(cleaned))
        if self.persist_path:
            save_snapshot(self._items, self.persist_path)
        return {"status": 200, "mem_id": mem_id, "saved": True}

    def ingest(self, windows: list[dict[str, Any]]) -> None:
        """Register Session 1 windows as active context (notes themselves come via `remember()`)."""
        wids = [str(w.get("window_id", "")) for w in windows if w.get("window_id")]
        ts_last = str(windows[-1].get("ts_last", "")) if windows else ""
        self.set_context_windows(wids, ts_last=ts_last)

    def search(self, query: str, k: int = 5) -> list[MemItem]:
        if not self._items or k <= 0:
            return []

        bm25_all = bm25_rank(query, self._items, k=len(self._items))
        if self.embed_fn is None:
            return [item for item, _ in bm25_all[:k]]

        max_bm25 = max((score for _, score in bm25_all), default=0.0)
        bm25_scores = {
            item.mem_id: (score / max_bm25 if max_bm25 > 0 else 0.0)
            for item, score in bm25_all
        }
        q_vec = list(self.embed_fn(query))

        combined: list[tuple[float, str, MemItem]] = []
        for item in self._items:
            if item.mem_id not in self._embeddings:
                self._embeddings[item.mem_id] = list(self.embed_fn(item.text))
            cos = _cosine_similarity(q_vec, self._embeddings[item.mem_id])
            cos_norm = 0.5 * (cos + 1.0)
            score = self.bm25_weight * bm25_scores.get(item.mem_id, 0.0) + (1.0 - self.bm25_weight) * cos_norm
            combined.append((score, item.mem_id, item))

        combined.sort(key=lambda row: (-row[0], row[1]))
        return [row[2] for row in combined[:k]]

    def export(self) -> list[MemItem]:
        return list(self._items)

    @staticmethod
    def get_remember_tool_schema() -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "remember",
                "description": "Save a memory note that may be useful in future sessions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Note text to save into long-term memory.",
                        }
                    },
                    "required": ["text"],
                },
            },
        }


def run_session1_self_notes(
    windows: list[dict[str, Any]],
    runner: Callable[[list[dict[str, Any]], list[dict[str, Any]], int], Any],
    store: SelfNotesStore,
    *,
    agent_speakers: Sequence[str] = ("aide",),
    max_steps: int = 8,
) -> dict[str, Any]:
    """Run Session 1 note-taking loop where the agent sees channel logs and calls `remember(text)`."""
    store.ingest(windows)
    agent_set = set(agent_speakers)

    messages: list[dict[str, Any]] = [{"role": "system", "content": SELF_NOTES_SYSTEM_PROMPT}]
    for window in windows:
        lines = list(window.get("lines") or [])
        raw_msgs = list(window.get("messages") or [])
        if raw_msgs:
            for idx, msg in enumerate(raw_msgs):
                line = lines[idx] if idx < len(lines) else str(
                    msg.get("text", "") if isinstance(msg, dict) else getattr(msg, "text", "")
                )
                speaker = (
                    str(msg.get("speaker", ""))
                    if isinstance(msg, dict)
                    else str(getattr(msg, "speaker", ""))
                )
                role = "assistant" if speaker in agent_set else "user"
                messages.append({"role": role, "content": line})
        else:
            messages.append({"role": "user", "content": "\n".join(str(line) for line in lines)})

    messages.append(
        {
            "role": "user",
            "content": "Session 1 has ended. Save any notes that will be useful later using remember(text).",
        }
    )

    tools = [store.get_remember_tool_schema()]
    saved_ids: list[str] = []
    steps = 0
    for step in range(1, max_steps + 1):
        steps = step
        turn = runner(messages, tools, step)
        tool_calls = turn.get("tool_calls", []) if isinstance(turn, dict) else list(turn.tool_calls)
        assistant_text = (
            str(turn.get("assistant_text", "")) if isinstance(turn, dict) else str(turn.assistant_text)
        )
        messages.append({"role": "assistant", "content": assistant_text, "tool_calls": tool_calls})
        if not tool_calls:
            break
        for call in tool_calls:
            call_id = str(call.get("id", f"s1_{step}"))
            name = str(call.get("name", ""))
            args = dict(call.get("arguments") or {})
            if name == "remember":
                res = store.remember(str(args.get("text", "")))
                if res.get("mem_id"):
                    saved_ids.append(str(res["mem_id"]))
            else:
                res = {"status": 400, "error": f"Unknown Session 1 tool: {name}"}
            messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": str(res)})

    return {
        "steps": steps,
        "saved_mem_ids": saved_ids,
        "snapshot_hash": store.snapshot_hash(),
    }
