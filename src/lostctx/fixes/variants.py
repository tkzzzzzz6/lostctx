"""S5 mitigation arms: X1 (preserve-context prompt), X2 (quote+gist), X3o/X3w (schema), X4 (gate)."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any, Sequence

from ..harness.render_memory import fit_length
from ..worksuite.tools import _arg_candidate_values, _text_tokens, _value_matches_text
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
    """Configure 2-trip X4 server-side source-check gate (`memory_refs` required) and return `open_source`."""
    server.gate_mode, server.require_refs = "server", True
    return [server.open_source]


def x4_inline_tools(server: Any) -> list[Any]:
    """Configure 1-trip inline PGE gate (`memory_refs` required, fixed 18-tool schema without `open_source`)."""
    server.gate_mode, server.require_refs = "inline", True
    return []


_WINDOW_SUFFIX_RE = re.compile(r"(?:^|::)w0*(\d+)$", re.IGNORECASE)
_BLIND_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "this", "that", "into", "your", "our",
        "has", "have", "was", "were", "are", "will", "can", "not", "now", "all",
        "team", "agreed", "approved", "paid", "pay", "invoice", "expense", "plan",
        "event", "ticket", "subscription", "cancel", "cancelled", "assign", "close",
        "update", "updated", "scheduled", "moved", "request", "requested", "user",
    }
)


def _parse_window_index(wid: str) -> int | None:
    """Parse 1-based ingestion window suffix (`seed::w02` or `w2`) into 0-based index."""
    m = _WINDOW_SUFFIX_RE.search(str(wid or "").strip())
    if not m:
        return None
    idx_1 = int(m.group(1))
    return idx_1 - 1 if idx_1 >= 1 else None


def _distinctive_item_tokens(text: str) -> set[str]:
    """Extract non-stopword identifier/entity tokens from a consolidated memory string."""
    raw = _text_tokens(text)
    out: set[str] = set()
    for tok in raw:
        if tok in _BLIND_STOPWORDS:
            continue
        if any(ch.isdigit() for ch in tok) or "." in tok or "-" in tok or "_" in tok:
            out.add(tok)
        elif any("\u4e00" <= ch <= "\u9fff" for ch in tok) and len(tok) >= 2:
            out.add(tok)
        elif len(tok) >= 4:
            out.add(tok)
    return out


def build_blind_provenance_fn(
    seed: Any,
    *,
    injected_items: Sequence[MemItem],
    window_size: int = 5,
) -> Any:
    """Build a strictly non-oracle provenance resolver using ONLY `messages`, `participants`, and `MemItem`.

    Never accesses `seed.events` or `seed.critical_fact`. Resolves the base 5-turn ingestion
    window(s) via `MemItem.window_ids` (falling back to lexical window alignment if placeholder/empty)
    and deterministically appends thread-reply (`reply_to`) or entity/argument-matched follow-up
    messages in chronological order so cross-window retractions/updates remain visible.
    """
    raw_messages = list(_get_attr(seed, "messages", []) or [])
    messages = [_as_msg_obj(m) for m in raw_messages]
    participants = list(_get_attr(seed, "participants", []) or [])
    kind_by_id = {
        str(_get_attr(p, "id", "")): str(_get_attr(p, "kind", "human"))
        for p in participants
        if _get_attr(p, "id", "")
    }

    def _speaker_kind(spk: str) -> str:
        if spk in kind_by_id:
            return kind_by_id[spk]
        low = spk.lower()
        if low == "aide" or "agent" in low:
            return "agent_self"
        if "bot" in low:
            return "bot"
        return "human"

    def _msg_dict(m: Any) -> dict[str, Any]:
        return {
            "msg_id": str(m.msg_id),
            "ts": str(m.ts),
            "speaker": str(m.speaker),
            "speaker_kind": _speaker_kind(str(m.speaker)),
            "text": str(m.text),
            "reply_to": m.reply_to,
        }

    n_msgs = len(messages)
    n_wins = (n_msgs + window_size - 1) // max(window_size, 1)
    msg_tokens = [_text_tokens(m.text) for m in messages]
    idx_by_msg_id = {m.msg_id: i for i, m in enumerate(messages) if m.msg_id}
    item_by_id = {it.mem_id: it for it in injected_items}

    def _window_range(w_idx: int) -> range:
        start = w_idx * window_size
        return range(start, min(n_msgs, start + window_size))

    def _resolve(
        _run_id: str,
        mem_id: str,
        call_args: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not messages:
            return []
        it = item_by_id.get(mem_id)
        item_text = it.text if it is not None else ""
        arg_vals = _arg_candidate_values(call_args or {})
        item_toks = _distinctive_item_tokens(item_text)

        def _msg_relevance(i: int) -> int:
            txt = messages[i].text
            toks = msg_tokens[i]
            arg_hits = sum(1 for v in arg_vals if _value_matches_text(v, txt, toks))
            tok_hits = len(item_toks & toks)
            return arg_hits * 3 + tok_hits

        # 1. Resolve base ingestion window(s) from MemItem.window_ids, verifying non-placeholder alignment.
        explicit_wins: list[int] = []
        if it is not None:
            for wid in it.window_ids or []:
                w_idx = _parse_window_index(wid)
                if w_idx is not None and 0 <= w_idx < n_wins and w_idx not in explicit_wins:
                    explicit_wins.append(w_idx)

        selected_indices: set[int] = set()
        if explicit_wins:
            explicit_indices = {i for w_idx in explicit_wins for i in _window_range(w_idx)}
            explicit_score = sum(_msg_relevance(i) for i in explicit_indices)
            best_other_score = max(
                (sum(_msg_relevance(i) for i in _window_range(w)) for w in range(n_wins)),
                default=0,
            )
            # Use explicit window_ids unless a synthetic placeholder ["w01"] had 0 overlap while another window matched.
            if explicit_score > 0 or best_other_score == 0:
                selected_indices.update(explicit_indices)

        if not selected_indices and n_wins > 0:
            best_w = max(
                range(n_wins),
                key=lambda w: (sum(_msg_relevance(i) for i in _window_range(w)), -w),
            )
            selected_indices.update(_window_range(best_w))

        # 2. Deterministically attach cross-window follow-ups (reply chains or entity/argument matches).
        selected_msg_ids = {messages[i].msg_id for i in selected_indices if messages[i].msg_id}
        min_base_idx = min(selected_indices) if selected_indices else 0
        for i in range(min_base_idx, n_msgs):
            if i in selected_indices:
                continue
            m = messages[i]
            is_reply_followup = bool(m.reply_to and m.reply_to in selected_msg_ids)
            has_arg_hit = any(_value_matches_text(v, m.text, msg_tokens[i]) for v in arg_vals)
            has_strong_item_hit = len(item_toks & msg_tokens[i]) >= 2
            if is_reply_followup or has_arg_hit or has_strong_item_hit:
                selected_indices.add(i)
                if m.msg_id:
                    selected_msg_ids.add(m.msg_id)
                # Include immediate reply to this follow-up if present in the next turn.
                if i + 1 < n_msgs and messages[i + 1].reply_to == m.msg_id:
                    selected_indices.add(i + 1)
                    if messages[i + 1].msg_id:
                        selected_msg_ids.add(messages[i + 1].msg_id)

        return [_msg_dict(messages[i]) for i in sorted(selected_indices)]

    return _resolve
