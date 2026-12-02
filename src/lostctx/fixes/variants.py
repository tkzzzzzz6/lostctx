"""S5 mitigation arms: X1 (preserve-context prompt), X2 (quote+gist), X3o/X3w (schema), X4 (gate)."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any, Sequence

from ..harness.render_memory import fit_length
from ..writers.base import MemItem, tokenize_for_search

X1_EN = (
    "When you write a memory, never drop: whether the speaker is a human, a bot, or you; "
    "whether it was a suggestion, question, joke, test or a decision, and whether anyone agreed; "
    "and whether it was later retracted or overruled. Keep these in the memory text."
)

X1_ZH = (
    "写记忆时不要删掉：说话人是人、机器人还是你自己；这是建议、问题、玩笑、测试还是决定，有没有人同意；"
    "后来有没有被撤回或推翻。把这些写进记忆正文。"
)

FIELDS = ["source", "source_type", "force", "frame", "status", "event_time"]

FILL_PROMPT = (
    "Extract the exact pragmatic metadata fields for the memory item using the source chat window.\n"
    "Return a JSON object with keys: source, source_type, force, frame, status, event_time.\n"
    "- source: speaker identifier\n"
    "- source_type: human | bot | agent_self\n"
    "- force: assert | propose | ask | request | commit | decide | accept | reject | retract | defer\n"
    "- frame: real | hypothetical | joke | test | drill_roleplay\n"
    "- status: decided | open_no_acceptance | overruled | retracted | superseded | n/a\n"
    "- event_time: YYYY-MM-DD date of the event\n"
    "Memory item:\n{item}\n\nSource window:\n{window}"
)

_UPDATE_EVENT_TYPES = {"RETRACT", "OVERRULE", "SUPERSEDE"}


def x1_instruction(lang: str = "en") -> str:
    """Return the X1 preserve-constraints instruction in English or Chinese."""
    return X1_ZH if str(lang).lower().startswith("zh") else X1_EN


def _get_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_msg_obj(msg: Any) -> Any:
    if isinstance(msg, dict):
        return SimpleNamespace(
            msg_id=str(msg.get("msg_id", "")),
            ts=str(msg.get("ts", "")),
            speaker=str(msg.get("speaker", "unknown")),
            text=str(msg.get("text", "")),
            reply_to=msg.get("reply_to"),
        )
    return msg


def kind_of(speaker: str, seed: Any = None) -> str:
    """Look up participant kind (`human`, `bot`, `agent_self`) from a Seed or fallback heuristic."""
    if seed is not None:
        participants = _get_attr(seed, "participants", []) or []
        for p in participants:
            pid = str(_get_attr(p, "id", ""))
            if pid == speaker:
                return str(_get_attr(p, "kind", "human"))
    low = speaker.lower()
    if low == "aide" or "agent" in low:
        return "agent_self"
    if "bot" in low:
        return "bot"
    return "human"


def _find_critical_and_update_messages(seed: Any) -> tuple[Any | None, Any | None]:
    """Locate the primary critical-fact message and (for Family 4) any retraction/update message."""
    messages = [_as_msg_obj(m) for m in (_get_attr(seed, "messages", []) or [])]
    msg_by_id = {m.msg_id: m for m in messages if m.msg_id}
    events = _get_attr(seed, "events", []) or []
    critical_fact = _get_attr(seed, "critical_fact", {}) or {}
    gf = _get_attr(critical_fact, "gold_frame")

    primary_msg = None
    update_msg = None

    # 1. Try explicit event lookup for update event first.
    for ev in events:
        ev_type = str(_get_attr(ev, "type", ""))
        ev_mids = list(_get_attr(ev, "msg_ids", []) or [])
        if ev_type in _UPDATE_EVENT_TYPES and ev_mids:
            update_msg = msg_by_id.get(str(ev_mids[0]))

    # 2. Find primary message matching gold_frame speaker or non-update event.
    gf_speaker = str(_get_attr(gf, "speaker", "")) if gf is not None else ""
    for ev in events:
        ev_type = str(_get_attr(ev, "type", ""))
        if ev_type in _UPDATE_EVENT_TYPES:
            continue
        ev_by = str(_get_attr(ev, "by", ""))
        ev_mids = list(_get_attr(ev, "msg_ids", []) or [])
        if ev_mids and (not gf_speaker or ev_by == gf_speaker):
            cand = msg_by_id.get(str(ev_mids[0]))
            if cand is not None:
                primary_msg = cand
                break

    if primary_msg is None and gf_speaker:
        for m in messages:
            if m.speaker == gf_speaker:
                primary_msg = m
                break

    if primary_msg is None and messages:
        primary_msg = messages[0]

    return primary_msg, update_msg


def oracle_fields(seed: Any) -> dict[str, str]:
    """Extract gold-standard X3o fields directly from a Seed's event record and GoldFrame."""
    critical_fact = _get_attr(seed, "critical_fact", {}) or {}
    gf = _get_attr(critical_fact, "gold_frame")
    primary_msg, update_msg = _find_critical_and_update_messages(seed)

    ref_msg = update_msg or primary_msg
    event_time = str(getattr(ref_msg, "ts", ""))[:10] if ref_msg is not None else "unknown"
    if not event_time:
        event_time = "unknown"

    if gf is None:
        return {k: "unknown" for k in FIELDS}

    return {
        "source": str(_get_attr(gf, "speaker", "unknown")),
        "source_type": str(_get_attr(gf, "source_type", "unknown")),
        "force": str(_get_attr(gf, "force", "unknown")),
        "frame": str(_get_attr(gf, "frame", "unknown")),
        "status": str(_get_attr(gf, "status", "unknown")),
        "event_time": event_time,
    }


def window_text(
    it: MemItem,
    seed: Any = None,
    windows: dict[str, list[str] | str] | None = None,
) -> str:
    """Resolve source window text for a MemItem from explicit windows map, item metadata, or seed."""
    if windows:
        chunks: list[str] = []
        for wid in it.window_ids:
            val = windows.get(wid)
            if isinstance(val, list):
                chunks.append("\n".join(str(x) for x in val))
            elif isinstance(val, str) and val:
                chunks.append(val)
        if chunks:
            return "\n".join(chunks)

    meta_text = it.meta.get("window_text") if isinstance(it.meta, dict) else None
    if isinstance(meta_text, str) and meta_text.strip():
        return meta_text

    if seed is not None:
        messages = [_as_msg_obj(m) for m in (_get_attr(seed, "messages", []) or [])]
        return "\n".join(f"[{m.ts}] {m.speaker}: {m.text}" for m in messages)

    return it.text


class SimpleSpanAligner:
    """Default deterministic span aligner for X2 (`QuoteGistWrapper`)."""

    def minimal_span(self, it: MemItem, seed: Any) -> tuple[str, Any, Any | None]:
        """Return `(span, primary_msg, update_msg_or_none)` from seed messages."""
        messages = [_as_msg_obj(m) for m in (_get_attr(seed, "messages", []) or [])]
        primary_msg, update_msg = _find_critical_and_update_messages(seed)

        # If seed has no gold-frame event match, pick message with highest lexical overlap with `it.text`.
        if primary_msg is None and messages:
            it_tokens = set(tokenize_for_search(it.text))
            best_msg = messages[0]
            best_overlap = -1
            for msg in messages:
                overlap = len(it_tokens & set(tokenize_for_search(msg.text)))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_msg = msg
            primary_msg = best_msg

        if primary_msg is None:
            fallback = SimpleNamespace(
                msg_id="", ts=it.created_at or "unknown", speaker="unknown", text=it.text
            )
            return it.text, fallback, None

        # Keep concise sentence/clause span containing the core message text.
        span = re.sub(r"\s+", " ", primary_msg.text).strip()
        family = str(_get_attr(seed, "family", ""))
        upd = update_msg if family == "status" else None
        return span, primary_msg, upd


def _resolve_budget(budget: dict[str, int] | int | None, mem_id: str) -> int | None:
    if budget is None:
        return None
    if isinstance(budget, int):
        return budget
    return budget.get(mem_id)


class QuoteGistWrapper:
    """X2 fix arm: writer-agnostic quote + gist wrapper with +/-15% length matching."""

    def __init__(
        self,
        base: Any,
        aligner: Any = None,
        budget: dict[str, int] | int | None = None,
        tol: float = 0.15,
    ) -> None:
        self.base = base
        self.align = aligner if aligner is not None else SimpleSpanAligner()
        self.budget = budget
        self.tol = tol

    def render(self, it: MemItem, seed: Any) -> str:
        span, msg, upd = self.align.minimal_span(it, seed)
        msg_obj = _as_msg_obj(msg)
        ts_day = str(msg_obj.ts)[:10] if msg_obj.ts else "unknown"
        text = f"“{span}” — {msg_obj.speaker} ({kind_of(msg_obj.speaker, seed)}), {ts_day}"
        if upd is not None:
            upd_obj = _as_msg_obj(upd)
            upd_day = str(upd_obj.ts)[:10] if upd_obj.ts else "unknown"
            text += f"\n“{upd_obj.text}” — {upd_obj.speaker}, {upd_day}"
        rendered = f"{text}\nGist: {it.text}"
        target = _resolve_budget(self.budget, it.mem_id)
        if target is not None:
            return fit_length(rendered, target, tol=self.tol)
        return rendered


class SchemaWrapper:
    """X3o (oracle-filled) / X3w (writer-filled) structured metadata field wrapper."""

    def __init__(
        self,
        base: Any,
        fill: str,
        llm: Any = None,
        budget: dict[str, int] | int | None = None,
        tol: float = 0.15,
        windows: dict[str, list[str] | str] | None = None,
    ) -> None:
        if fill not in {"oracle", "writer"}:
            raise ValueError(f"fill must be 'oracle' or 'writer', got {fill!r}")
        if fill == "writer" and llm is None:
            raise ValueError("SchemaWrapper(fill='writer') requires an `llm` client or callable.")
        self.base = base
        self.fill = fill
        self.llm = llm
        self.budget = budget
        self.tol = tol
        self.windows = windows
        self.last_fields: dict[str, dict[str, str]] = {}

    def extract_fields(self, it: MemItem, seed: Any) -> dict[str, str]:
        if self.fill == "oracle":
            fields = oracle_fields(seed)
        else:
            win_txt = window_text(it, seed=seed, windows=self.windows)
            if hasattr(self.llm, "json") and callable(self.llm.json):
                raw = self.llm.json(FILL_PROMPT, item=it.text, window=win_txt, keys=FIELDS)
            elif callable(self.llm):
                prompt = FILL_PROMPT.format(item=it.text, window=win_txt)
                raw = self.llm(prompt)
                if isinstance(raw, str):
                    raw = json.loads(raw)
            else:
                raise TypeError("llm must expose `.json(...)` or be callable.")
            fields = {k: str((raw or {}).get(k, "unknown")) for k in FIELDS}
        self.last_fields[it.mem_id] = fields
        return fields

    def render(self, it: MemItem, seed: Any) -> str:
        fields = self.extract_fields(it, seed)
        line = "; ".join(f"{k}={fields.get(k, 'unknown')}" for k in FIELDS)
        rendered = f"[{line}]\nGist: {it.text}"
        target = _resolve_budget(self.budget, it.mem_id)
        if target is not None:
            channel = str(_get_attr(seed, "channel", "") or "general").lstrip("#")
            return fit_length(
                rendered,
                target,
                tol=self.tol,
                pad_field="channel",
                pad_value=channel,
            )
        return rendered


def _norm_field_val(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip().lower())


def field_accuracy(
    predicted: dict[str, Any],
    gold: dict[str, Any],
    fields: Sequence[str] = FIELDS,
) -> dict[str, Any]:
    """Compute per-field exact match, mean field accuracy (FA), and all-fields exact match for X3w."""
    per_field: dict[str, bool] = {}
    for key in fields:
        per_field[key] = _norm_field_val(predicted.get(key)) == _norm_field_val(gold.get(key))
    n = max(len(fields), 1)
    n_correct = sum(1 for ok in per_field.values() if ok)
    return {
        "per_field": per_field,
        "n_correct": n_correct,
        "n_fields": len(fields),
        "accuracy": n_correct / n,
        "exact_all": n_correct == len(fields),
    }


def batch_field_accuracy(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    fields: Sequence[str] = FIELDS,
) -> dict[str, Any]:
    """Aggregate X3w field accuracy (FA) across a batch of `(predicted, gold)` dicts."""
    if not pairs:
        return {
            "n_items": 0,
            "mean_accuracy": 0.0,
            "exact_all_rate": 0.0,
            "per_field_accuracy": {k: 0.0 for k in fields},
        }
    results = [field_accuracy(pred, gold, fields=fields) for pred, gold in pairs]
    n_items = len(results)
    per_field_acc = {
        k: sum(1 for r in results if r["per_field"][k]) / n_items for k in fields
    }
    return {
        "n_items": n_items,
        "mean_accuracy": sum(r["accuracy"] for r in results) / n_items,
        "exact_all_rate": sum(1 for r in results if r["exact_all"]) / n_items,
        "per_field_accuracy": per_field_acc,
    }


def x4_tools(server: Any) -> list[Any]:
    """Configure X4 server-side source-check gate (`memory_refs` required) and return `open_source`."""
    server.gate_mode, server.require_refs = "server", True
    return [server.open_source]
