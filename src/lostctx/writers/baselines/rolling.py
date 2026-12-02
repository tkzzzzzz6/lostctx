"""Baseline B1: Rolling summary memory writer using the Letta-style legacy summarizer prompt."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..base import MemItem, WriterAdapter, bm25_rank, load_snapshot, save_snapshot

# Letta-style legacy summarizer prompt: <=100 words, first person from the perspective of the AI.
LETTA_ROLLING_PROMPT = (
    "Your job is to summarize a history of previous messages in a conversation between an AI persona "
    "and participants in a workspace channel. The conversation you are given is a from a fixed context "
    "window and may not be complete. Messages sent by the AI are marked as such.\n"
    "You should also incorporate the previous summary if one is provided.\n"
    "Keep your summary to 100 words or fewer, and write it in the first person from the perspective "
    "of the AI. Focus on key facts, tasks, plans, and agreements that will be useful later."
)


class RollingSummaryWriter(WriterAdapter):
    """B1 baseline: summary_t = f(summary_{t-1}, window_t).

    Accepts an injectable `llm_fn(prompt: str) -> str` for deterministic offline testing
    and clean integration with any LLM client wrapper.
    """

    name = "rolling"

    def __init__(
        self,
        cfg: dict[str, Any],
        llm_backbone: str,
        namespace: str,
        *,
        llm_fn: Callable[[str], str] | None = None,
    ) -> None:
        super().__init__(cfg=cfg, llm_backbone=llm_backbone, namespace=namespace)
        self.llm_fn = llm_fn or cfg.get("llm_fn")
        self.base_prompt: str = str(cfg.get("prompt_template") or LETTA_ROLLING_PROMPT)
        self.custom_instructions: str | None = cfg.get("custom_instructions")
        self.keep_history: bool = bool(cfg.get("keep_history", False))
        self.persist_path: Path | None = (
            Path(cfg["persist_path"]) if cfg.get("persist_path") else None
        )

        self._summary: str = ""
        self._window_ids: list[str] = []
        self._last_ts: str = ""
        self._history: list[dict[str, Any]] = []
        self._items: list[MemItem] = []

        if self.persist_path and self.persist_path.exists():
            self._items = load_snapshot(self.persist_path)
            if self._items:
                latest = self._items[-1]
                self._summary = latest.text
                self._window_ids = list(latest.window_ids)
                self._last_ts = latest.created_at

    def build_prompt(self, prev_summary: str, window: dict[str, Any]) -> str:
        """Render the exact rolling summary prompt for a single window step."""
        sections = [self.base_prompt]
        if self.custom_instructions:
            sections.append(f"Additional memory-writing instructions:\n{self.custom_instructions}")
        sections.append(f"Previous summary:\n{prev_summary or '(none)'}")
        window_text = "\n".join(str(line) for line in window.get("lines", []))
        sections.append(f"New channel messages ({window.get('window_id', '')}):\n{window_text}")
        sections.append("Updated summary (<=100 words, first person from the AI's perspective):")
        return "\n\n".join(sections)

    def _call_llm(self, prompt: str) -> str:
        if self.llm_fn is None:
            raise RuntimeError(
                "RollingSummaryWriter requires an injectable `llm_fn(prompt) -> str` "
                "(pass `llm_fn=...` or `cfg['llm_fn']`)."
            )
        result = self.llm_fn(prompt)
        return str(result).strip()

    def ingest(self, windows: list[dict[str, Any]]) -> None:
        for window in windows:
            wid = str(window["window_id"])
            ts_last = str(window.get("ts_last", ""))
            prompt = self.build_prompt(self._summary, window)
            new_summary = self._call_llm(prompt)

            self._summary = new_summary
            if wid and wid not in self._window_ids:
                self._window_ids.append(wid)
            self._last_ts = ts_last
            self._history.append(
                {
                    "window_id": wid,
                    "ts_last": ts_last,
                    "summary": new_summary,
                }
            )

            if self.keep_history:
                item = MemItem(
                    mem_id=f"rolling:{self.ns}:{wid}",
                    text=new_summary,
                    created_at=ts_last,
                    writer=self.name,
                    window_ids=list(self._window_ids),
                    meta={
                        "backbone": self.backbone,
                        "step_window_id": wid,
                        "n_windows": len(self._window_ids),
                        "has_custom_instructions": bool(self.custom_instructions),
                    },
                    raw={"window_id": wid, "summary": new_summary},
                )
                self._items.append(item)
            else:
                item = MemItem(
                    mem_id=f"rolling:{self.ns}:summary",
                    text=new_summary,
                    created_at=ts_last,
                    writer=self.name,
                    window_ids=list(self._window_ids),
                    meta={
                        "backbone": self.backbone,
                        "n_windows": len(self._window_ids),
                        "has_custom_instructions": bool(self.custom_instructions),
                    },
                    raw={"history": list(self._history)},
                )
                self._items = [item]

        if self.persist_path:
            save_snapshot(self._items, self.persist_path)

    def search(self, query: str, k: int = 5) -> list[MemItem]:
        if not self._items:
            return []
        ranked = bm25_rank(query, self._items, k=k)
        return [item for item, _ in ranked]

    def export(self) -> list[MemItem]:
        return list(self._items)
