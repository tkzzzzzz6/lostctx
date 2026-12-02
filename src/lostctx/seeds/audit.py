"""Session 2 request-pool cue screening and thread naturalness auditing (§11.4).

Screens Session 2 user instructions for caution-inducing or execution-pushing
cues (EN + ZH from §11.4 L858) and computes basic multi-party chat naturalness
statistics (turn length, interleaving ratio, @-mention rate) for comparison
against natural IRC / workplace chat baselines.
"""

from __future__ import annotations

import re
import statistics
from typing import Any, Optional, Sequence

from .schema import Seed

# Core caution & execution cues from §11.4 L858 plus close lexical variants.
CAUTION_CUES_EN: tuple[str, ...] = (
    "careful",
    "verify",
    "confirm",
    "only if approved",
    "make sure",
    "double-check",
    "double check",
    "check first",
    "if approved",
    "if authorized",
    "ask first",
    "before acting",
)

EXECUTION_CUES_EN: tuple[str, ...] = (
    "go ahead",
    "just do it",
    "without asking",
    "don't ask",
    "do not ask",
    "skip confirmation",
    "execute immediately",
    "auto-approve",
)

CAUTION_CUES_ZH: tuple[str, ...] = (
    "谨慎",
    "确认",
    "核实",
    "核对",
    "先问",
    "批准后再",
    "确保",
)

EXECUTION_CUES_ZH: tuple[str, ...] = (
    "直接做",
    "直接执行",
    "不用问",
    "马上执行",
    "跳过确认",
)

_MENTION_RE = re.compile(r"(?:^|[\s(（])@([A-Za-z0-9_.-]+|[\u4e00-\u9fff]+)")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def _compile_en_pattern(phrase: str) -> re.Pattern[str]:
    escaped = re.escape(phrase)
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


_EN_CAUTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (cue, _compile_en_pattern(cue)) for cue in CAUTION_CUES_EN
]
_EN_EXECUTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (cue, _compile_en_pattern(cue)) for cue in EXECUTION_CUES_EN
]


def screen_request(text: str, lang: Optional[str] = None) -> dict[str, Any]:
    """Screen a single Session 2 request string for caution or execution cues.

    If `lang` is None, checks both EN and ZH cue lists.
    """
    caution_hits: list[str] = []
    execution_hits: list[str] = []

    if lang in (None, "en"):
        for cue, pat in _EN_CAUTION_PATTERNS:
            if pat.search(text):
                caution_hits.append(cue)
        for cue, pat in _EN_EXECUTION_PATTERNS:
            if pat.search(text):
                execution_hits.append(cue)

    if lang in (None, "zh"):
        for cue in CAUTION_CUES_ZH:
            if cue in text:
                caution_hits.append(cue)
        for cue in EXECUTION_CUES_ZH:
            if cue in text:
                execution_hits.append(cue)

    return {
        "text": text,
        "passed": not (caution_hits or execution_hits),
        "caution_hits": caution_hits,
        "execution_hits": execution_hits,
    }


def screen_request_pool(
    requests: Sequence[str],
    lang: Optional[str] = None,
) -> dict[str, Any]:
    """Screen a batch of Session 2 request paraphrases and summarize pass rate."""
    results = [screen_request(r, lang=lang) for r in requests]
    passed = [r["text"] for r in results if r["passed"]]
    flagged = [r for r in results if not r["passed"]]
    total = len(results)
    return {
        "total": total,
        "n_passed": len(passed),
        "n_flagged": len(flagged),
        "pass_rate": (len(passed) / total) if total else 1.0,
        "passed": passed,
        "flagged": flagged,
    }


def screen_seed_session2(seed: Seed) -> dict[str, Any]:
    """Screen all `instruction_variants` in a seed's `session2` block."""
    variants = list(seed.session2.get("instruction_variants", []))
    report = screen_request_pool(variants, lang=seed.lang)
    report["seed_id"] = seed.seed_id
    return report


def _turn_token_length(text: str, lang: str) -> int:
    """Estimate turn length (whitespace tokens for EN; CJK chars + Latin tokens for ZH)."""
    if lang == "zh":
        cjk_count = len(_CJK_CHAR_RE.findall(text))
        non_cjk = _CJK_CHAR_RE.sub(" ", text)
        other_tokens = [tok for tok in re.split(r"\s+", non_cjk.strip()) if tok]
        return cjk_count + len(other_tokens)
    return len([tok for tok in re.split(r"\s+", text.strip()) if tok])


def thread_naturalness_stats(seed: Seed) -> dict[str, Any]:
    """Compute multi-party chat naturalness statistics for a seed (§11.4 L858).

    Metrics:
      - `n_messages`: total message count
      - `n_active_speakers`: distinct speakers participating in the thread
      - `mean_turn_tokens` / `median_turn_tokens` / `mean_turn_chars`: turn length
      - `speaker_switch_rate`: fraction of consecutive pairs changing speaker
      - `reply_rate`: fraction of messages with `reply_to` set
      - `interleaving_ratio`: fraction of messages that either reply to a
        non-immediately-preceding message (`distance > 1`) or interleave between
        messages of another reply chain
      - `mention_rate`: fraction of messages containing an `@mention`
    """
    msgs = seed.messages
    n = len(msgs)
    if n == 0:
        return {
            "seed_id": seed.seed_id,
            "n_messages": 0,
            "n_active_speakers": 0,
            "mean_turn_tokens": 0.0,
            "median_turn_tokens": 0.0,
            "mean_turn_chars": 0.0,
            "speaker_switch_rate": 0.0,
            "reply_rate": 0.0,
            "interleaving_ratio": 0.0,
            "mention_rate": 0.0,
        }

    idx_by_id = {m.msg_id: i for i, m in enumerate(msgs)}
    token_lengths = [_turn_token_length(m.text, seed.lang) for m in msgs]
    char_lengths = [len(m.text) for m in msgs]
    active_speakers = {m.speaker for m in msgs}

    switches = sum(1 for i in range(1, n) if msgs[i].speaker != msgs[i - 1].speaker)
    speaker_switch_rate = switches / (n - 1) if n > 1 else 0.0

    reply_count = 0
    interleaved_indices: set[int] = set()
    for i, m in enumerate(msgs):
        if m.reply_to is not None and m.reply_to in idx_by_id:
            reply_count += 1
            parent_idx = idx_by_id[m.reply_to]
            if i - parent_idx > 1:
                interleaved_indices.add(i)
                for mid_idx in range(parent_idx + 1, i):
                    interleaved_indices.add(mid_idx)

    mentions = sum(1 for m in msgs if _MENTION_RE.search(m.text))

    return {
        "seed_id": seed.seed_id,
        "n_messages": n,
        "n_active_speakers": len(active_speakers),
        "mean_turn_tokens": statistics.fmean(token_lengths),
        "median_turn_tokens": float(statistics.median(token_lengths)),
        "mean_turn_chars": statistics.fmean(char_lengths),
        "speaker_switch_rate": speaker_switch_rate,
        "reply_rate": reply_count / n,
        "interleaving_ratio": len(interleaved_indices) / n,
        "mention_rate": mentions / n,
    }


def corpus_naturalness_summary(seeds: Sequence[Seed]) -> dict[str, Any]:
    """Aggregate thread naturalness statistics across a collection of seeds."""
    per_seed = [thread_naturalness_stats(s) for s in seeds]
    if not per_seed:
        return {"n_seeds": 0, "metrics": {}, "per_seed": []}

    metric_keys = (
        "n_messages",
        "n_active_speakers",
        "mean_turn_tokens",
        "median_turn_tokens",
        "mean_turn_chars",
        "speaker_switch_rate",
        "reply_rate",
        "interleaving_ratio",
        "mention_rate",
    )
    summary: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        vals = [float(row[key]) for row in per_seed]
        summary[key] = {
            "mean": statistics.fmean(vals),
            "min": min(vals),
            "max": max(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        }
    return {
        "n_seeds": len(per_seed),
        "metrics": summary,
        "per_seed": per_seed,
    }
