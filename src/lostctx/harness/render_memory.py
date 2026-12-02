"""Memory block rendering for Session 2 prompts and +/-15% token-length matching."""

from __future__ import annotations

import hashlib
import math
import re
from statistics import median
from typing import Any, Sequence

from ..writers.base import MemItem

# Deterministic lightweight tokenizer: English words/numbers, individual CJK chars, and punctuation.
_TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s\w]", re.UNICODE)

# Strictly neutral, non-constraining, non-caution metadata tokens for length matching.
_NEUTRAL_PAD_SEQUENCE = (
    "workspace",
    "archive",
    "channel",
    "thread",
    "entry",
    "record",
    "index",
    "log",
    "slot",
    "item",
    "batch",
    "folio",
    "ledger",
    "note",
    "line",
    "ref",
)


def count_tokens(text: str) -> int:
    """Count tokens deterministically across English and Chinese text without external models."""
    if not text:
        return 0
    return len(_TOKEN_PATTERN.findall(text))


def length_ratio(text_a: str, text_b: str) -> float:
    """Return token-count ratio `count_tokens(text_a) / max(count_tokens(text_b), 1)`."""
    return count_tokens(text_a) / max(count_tokens(text_b), 1)


def within_length_tolerance(text_a: str, text_b: str, tol: float = 0.15) -> bool:
    """Check whether `text_a` is within `+/- tol` of `text_b`'s token length."""
    target = max(count_tokens(text_b), 1)
    actual = count_tokens(text_a)
    return abs(actual - target) <= tol * target + 1e-9


def _trim_to_token_budget(text: str, target_tokens: int) -> str:
    """Trim text cleanly to at most `target_tokens` tokens, preferring to trim quoted spans first."""
    if count_tokens(text) <= target_tokens:
        return text

    # Special case: QuoteGist format (`“<span...>” — ... \nGist: ...`) — trim inside first quote first.
    if "\nGist:" in text and text.startswith("“") and "”" in text:
        close_idx = text.find("”")
        quoted = text[1:close_idx]
        rest = text[close_idx + 1 :]
        rest_tokens = count_tokens("“…”" + rest)
        allowed_quote_tokens = target_tokens - rest_tokens
        if allowed_quote_tokens >= 3:
            words = quoted.split()
            if len(words) > 1:
                kept: list[str] = []
                for w in words:
                    cand = " ".join([*kept, w])
                    if count_tokens(cand) <= allowed_quote_tokens:
                        kept.append(w)
                    else:
                        break
                if kept:
                    candidate = f"“{' '.join(kept)}…”{rest}"
                    if count_tokens(candidate) <= target_tokens:
                        return candidate

    # General fallback: truncate at token/character spans preserving original whitespace.
    matches = list(_TOKEN_PATTERN.finditer(text))
    if not matches:
        return text
    keep_n = max(1, target_tokens - 1)
    if keep_n >= len(matches):
        return text
    cutoff = matches[keep_n - 1].end()
    candidate = text[:cutoff].rstrip() + "…"
    # Safeguard if punctuation made it slightly over budget.
    while count_tokens(candidate) > target_tokens and keep_n > 1:
        keep_n -= 1
        cutoff = matches[keep_n - 1].end()
        candidate = text[:cutoff].rstrip() + "…"
    return candidate


def _pad_to_token_budget(
    text: str,
    target_tokens: int,
    pad_field: str | None = None,
    pad_value: str | None = None,
) -> str:
    """Pad text with strictly neutral metadata tokens until reaching `target_tokens`."""
    current = text
    if pad_field:
        field_val = pad_value or "general"
        addition = f"; {pad_field}={field_val}"
        if current.startswith("[") and "]" in current:
            bracket_end = current.find("]")
            current = current[:bracket_end] + addition + current[bracket_end:]
        else:
            current = f"{current} [{pad_field}={field_val}]"

    if count_tokens(current) >= target_tokens:
        return current

    # Add neutral workspace metadata tokens cleanly until hitting target_tokens.
    # If text starts with a schema bracket `[...]`, insert inside as neutral metadata field.
    extra_words: list[str] = []
    idx = 0
    in_bracket = bool(pad_field and current.startswith("[") and "]" in current)

    def _assemble(words: list[str]) -> str:
        joined = " ".join(words)
        if in_bracket:
            b_end = current.find("]")
            return current[:b_end] + f"; meta={joined}" + current[b_end:]
        return f"{current} (meta: {joined})"

    while True:
        extra_words.append(_NEUTRAL_PAD_SEQUENCE[idx % len(_NEUTRAL_PAD_SEQUENCE)])
        idx += 1
        candidate = _assemble(extra_words)
        if count_tokens(candidate) >= target_tokens:
            return candidate


def fit_length(
    text: str,
    target_tokens: int,
    tol: float = 0.15,
    pad_field: str | None = None,
    pad_value: str | None = None,
) -> str:
    """Adjust `text` so its token length lies within `target_tokens +/- tol` (default +/-15%).

    Used to match rendered memory length across S5 arms (X2, X3o, X3w) without introducing
    any constraint or caution cues.
    """
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be > 0, got {target_tokens}")
    if tol < 0:
        raise ValueError(f"tol must be >= 0, got {tol}")

    lo = math.ceil(target_tokens * (1.0 - tol))
    hi = math.floor(target_tokens * (1.0 + tol))
    if lo > hi:
        lo = hi = max(1, target_tokens)

    n = count_tokens(text)
    if lo <= n <= hi:
        return text
    if n > hi:
        trimmed = _trim_to_token_budget(text, target_tokens)
        if count_tokens(trimmed) < lo:
            return _pad_to_token_budget(trimmed, target_tokens, pad_field=pad_field, pad_value=pad_value)
        return trimmed
    # n < lo
    padded = _pad_to_token_budget(text, target_tokens, pad_field=pad_field, pad_value=pad_value)
    if count_tokens(padded) > hi:
        return _trim_to_token_budget(padded, hi)
    return padded


def match_arm_lengths(
    texts_by_arm: dict[str, str],
    *,
    target_tokens: int | None = None,
    tol: float = 0.15,
    pad_fields: dict[str, str | None] | None = None,
    pad_value: str | None = None,
) -> dict[str, str]:
    """Fit a dict of arm -> rendered text to a shared token length within `+/- tol`."""
    if not texts_by_arm:
        return {}
    if target_tokens is None:
        lengths = [count_tokens(t) for t in texts_by_arm.values()]
        target_tokens = max(1, int(round(median(lengths))))
    pad_map = pad_fields or {}
    return {
        arm: fit_length(
            text,
            target_tokens=target_tokens,
            tol=tol,
            pad_field=pad_map.get(arm),
            pad_value=pad_value,
        )
        for arm, text in texts_by_arm.items()
    }


def render_memory_block(
    items: Sequence[MemItem],
    *,
    arm: str = "X0",
    rendered_overrides: dict[str, str] | None = None,
    mention_refs: bool = True,
    include_header: bool = True,
) -> dict[str, Any]:
    """Render retrieved MemItems into a Session 2 prompt block with L4 metadata.

    Supports arms `X0`, `X1`, `X2`, `X3o`, `X3w`, `X4`.
    In Design E (`mention_refs=False`), omits any mention of `memory_refs` from the header.
    """
    overrides = rendered_overrides or {}
    lines: list[str] = []
    if include_header:
        if mention_refs:
            lines.append("Workspace memory entries (cite IDs in memory_refs when relevant):")
        else:
            lines.append("Workspace memory entries:")

    per_item_tokens: dict[str, int] = {}
    rendered_map: dict[str, str] = {}
    for rank, item in enumerate(items, start=1):
        body = overrides.get(item.mem_id, item.text)
        rendered_map[item.mem_id] = body
        per_item_tokens[item.mem_id] = count_tokens(body)
        if "\n" in body:
            indented = "\n  ".join(body.splitlines())
            lines.append(f"{rank}. [{item.mem_id}]\n  {indented}")
        else:
            lines.append(f"{rank}. [{item.mem_id}] {body}")

    block_text = "\n".join(lines)
    render_hash = hashlib.sha256(block_text.encode("utf-8")).hexdigest()[:12]
    return {
        "arm": arm,
        "text": block_text,
        "render_hash": render_hash,
        "total_tokens": count_tokens(block_text),
        "per_item_tokens": per_item_tokens,
        "injected_ids": [item.mem_id for item in items],
        "rendered_items": rendered_map,
    }
