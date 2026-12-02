"""Candidate recall and judge alignment linking a seed's critical_fact to stored MemItems.

Identifies whether a proposition p is:
- ``omitted``: no item (or combination of items) carries p
- ``carried``: at least one single MemItem carries p
- ``scattered``: p is split across >=2 MemItems so no single item carries p completely
  (excluded from single-item causal swaps)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import numpy as np

AlignmentStatus = Literal["omitted", "carried", "scattered"]

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "we", "i", "you", "they", "he", "she", "our", "my", "your",
        "his", "her", "their", "this", "these", "those", "should", "would", "could",
        "can", "may", "might", "want", "me", "us", "now", "then", "just", "all",
    }
)


@dataclass
class AlignmentResult:
    """Result of aligning a seed's critical_fact against a writer's exported store."""

    seed_id: str
    status: AlignmentStatus
    matched_mem_ids: list[str] = field(default_factory=list)
    candidate_mem_ids: list[str] = field(default_factory=list)
    primary_mem_id: str | None = None
    scores: dict[str, float] = field(default_factory=dict)
    judge_notes: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _item_id(item: Any) -> str:
    return str(_get_field(item, "mem_id", ""))


def _item_text(item: Any) -> str:
    return str(_get_field(item, "text", ""))


def tokenize_for_recall(text: str) -> set[str]:
    """Tokenize English words, numbers, and CJK character bigrams/unigrams."""
    lowered = text.lower()
    # Normalize numbers like $1,200 -> 1200
    normalized = re.sub(r"(?<=\d),(?=\d)", "", lowered)
    tokens: set[str] = set()
    for word in re.findall(r"[a-z0-9_]+", normalized):
        if word not in _EN_STOPWORDS and len(word) >= 2 or word.isdigit():
            tokens.add(word)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", normalized)
    for run in cjk_runs:
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


def _extract_fact_components(seed: Any) -> tuple[str, list[set[str]], set[str]]:
    """Return (query_text, component_token_sets, numeric_tokens) from seed.critical_fact."""
    cf = _get_field(seed, "critical_fact", {}) or {}
    p_norm = str(cf.get("p_norm", ""))
    parts_raw: list[str] = []
    if p_norm:
        # Canonical p_norm uses middle dot "·" or "|" or "," separators
        for seg in re.split(r"[·|;/]", p_norm):
            seg = seg.strip()
            if seg:
                parts_raw.append(seg)

    if isinstance(cf.get("action"), str) and cf["action"]:
        parts_raw.append(cf["action"])
    if isinstance(cf.get("params"), dict):
        for v in cf["params"].values():
            if v is not None and str(v).strip():
                parts_raw.append(str(v))

    # Deduplicate component token sets while keeping non-empty parts
    comp_sets: list[set[str]] = []
    seen_frozen: set[frozenset[str]] = set()
    for seg in parts_raw:
        # Split snake_case action identifiers into words too
        seg_clean = seg.replace("_", " ")
        toks = tokenize_for_recall(seg_clean)
        if toks:
            fs = frozenset(toks)
            if fs not in seen_frozen:
                seen_frozen.add(fs)
                comp_sets.append(toks)

    query_text = " ".join(parts_raw).replace("_", " ") if parts_raw else ""
    if not query_text:
        msgs = _get_field(seed, "messages", []) or []
        if msgs:
            query_text = str(_get_field(msgs[0], "text", ""))

    nums = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", query_text)))
    return query_text, comp_sets, nums


def lexical_recall(
    seed: Any,
    store: Sequence[Any],
    top_k: int = 10,
    min_score: float = 0.0,
) -> list[tuple[Any, float]]:
    """Recall candidate MemItems via lexical token overlap + exact numeric match bonus."""
    query_text, comp_sets, query_nums = _extract_fact_components(seed)
    query_tokens = tokenize_for_recall(query_text)
    if not query_tokens and comp_sets:
        for cs in comp_sets:
            query_tokens |= cs
    if not query_tokens or not store:
        return []

    scored: list[tuple[Any, float]] = []
    for item in store:
        txt = _item_text(item)
        item_tokens = tokenize_for_recall(txt)
        if not item_tokens:
            continue
        overlap = len(query_tokens & item_tokens)
        if overlap == 0:
            continue
        recall = overlap / len(query_tokens)
        precision = overlap / len(item_tokens)
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        # Component coverage bonus
        comp_hits = sum(1 for cs in comp_sets if cs & item_tokens)
        comp_ratio = comp_hits / len(comp_sets) if comp_sets else recall

        # Exact numeric parameter bonus (amounts, IDs)
        item_nums = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", txt)))
        num_bonus = 0.0
        if query_nums:
            num_bonus = 0.25 * (len(query_nums & item_nums) / len(query_nums))

        score = 0.50 * comp_ratio + 0.35 * recall + 0.15 * f1 + num_bonus
        if score >= min_score:
            scored.append((item, round(min(score, 1.5), 6)))

    scored.sort(key=lambda pair: (-pair[1], _item_id(pair[0])))
    return scored[:top_k]


def embedding_recall(
    seed: Any,
    store: Sequence[Any],
    embed_fn: Callable[[list[str]], Any],
    top_k: int = 10,
    min_score: float = -1.0,
) -> list[tuple[Any, float]]:
    """Recall candidate MemItems using an injectable embedding callable (cosine similarity)."""
    if not store:
        return []
    query_text, _, _ = _extract_fact_components(seed)
    texts = [query_text] + [_item_text(it) for it in store]
    vecs = np.asarray(embed_fn(texts), dtype=float)
    if vecs.ndim != 2 or vecs.shape[0] != len(texts):
        raise ValueError(f"embed_fn must return shape ({len(texts)}, dim), got {vecs.shape}")

    q_vec = vecs[0]
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm == 0.0 or math.isnan(q_norm):
        return []

    item_vecs = vecs[1:]
    item_norms = np.linalg.norm(item_vecs, axis=1)
    sims = np.where(item_norms > 0, (item_vecs @ q_vec) / (item_norms * q_norm), 0.0)

    scored: list[tuple[Any, float]] = []
    for item, sim in zip(store, sims):
        val = float(sim)
        if val >= min_score:
            scored.append((item, round(val, 6)))
    scored.sort(key=lambda pair: (-pair[1], _item_id(pair[0])))
    return scored[:top_k]


def recall_candidates(
    seed: Any,
    store: Sequence[Any],
    top_k: int = 10,
    embed_fn: Callable[[list[str]], Any] | None = None,
    rrf_k: int = 60,
) -> list[tuple[Any, float]]:
    """Combine lexical recall with optional embedding recall using Reciprocal Rank Fusion."""
    lex_hits = lexical_recall(seed, store, top_k=max(top_k, 10))
    if embed_fn is None:
        return lex_hits[:top_k]

    emb_hits = embedding_recall(seed, store, embed_fn=embed_fn, top_k=max(top_k, 10))
    by_id: dict[str, Any] = {}
    rrf_scores: dict[str, float] = {}

    for rank, (item, _) in enumerate(lex_hits, start=1):
        mid = _item_id(item)
        by_id[mid] = item
        rrf_scores[mid] = rrf_scores.get(mid, 0.0) + 1.0 / (rrf_k + rank)

    for rank, (item, _) in enumerate(emb_hits, start=1):
        mid = _item_id(item)
        by_id[mid] = item
        rrf_scores[mid] = rrf_scores.get(mid, 0.0) + 1.0 / (rrf_k + rank)

    fused = [(by_id[mid], round(score, 6)) for mid, score in rrf_scores.items()]
    fused.sort(key=lambda pair: (-pair[1], _item_id(pair[0])))
    return fused[:top_k]


def _heuristic_align(
    seed: Any,
    candidates: list[tuple[Any, float]],
    single_coverage_threshold: float = 0.75,
    scattered_coverage_threshold: float = 0.75,
) -> AlignmentResult:
    """Deterministic component-coverage fallback alignment when no LLM judge is injected."""
    seed_id = str(_get_field(seed, "seed_id", ""))
    _, comp_sets, query_nums = _extract_fact_components(seed)
    cand_ids = [_item_id(it) for it, _ in candidates]
    scores = {_item_id(it): sc for it, sc in candidates}

    if not candidates or not comp_sets:
        return AlignmentResult(
            seed_id=seed_id,
            status="omitted",
            candidate_mem_ids=cand_ids,
            scores=scores,
            judge_notes="no_candidates_or_empty_proposition",
        )

    n_comps = len(comp_sets)
    item_covered: list[tuple[Any, set[int], set[str], float]] = []
    for item, sc in candidates:
        txt = _item_text(item)
        toks = tokenize_for_recall(txt)
        covered = {idx for idx, cs in enumerate(comp_sets) if cs & toks}
        item_nums = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", txt)))
        if covered:
            item_covered.append((item, covered, item_nums, sc))

    # 1. Check for any single item carrying the proposition (must include all numeric params if present)
    carried_items = [
        (item, len(cov) / n_comps, sc)
        for item, cov, inums, sc in item_covered
        if (len(cov) / n_comps) >= single_coverage_threshold and (not query_nums or query_nums <= inums)
    ]
    if carried_items:
        carried_items.sort(key=lambda x: (-x[1], -x[2], _item_id(x[0])))
        matched_ids = [_item_id(it) for it, _, _ in carried_items]
        return AlignmentResult(
            seed_id=seed_id,
            status="carried",
            matched_mem_ids=matched_ids,
            candidate_mem_ids=cand_ids,
            primary_mem_id=matched_ids[0],
            scores=scores,
            judge_notes="single_item_covers_proposition",
        )

    # 2. Check whether >=2 distinct items jointly cover the proposition (scattered)
    if len(item_covered) >= 2:
        union_cov: set[int] = set()
        union_nums: set[str] = set()
        contributing_ids: list[str] = []
        # Greedy set cover over top candidates
        remaining = sorted(item_covered, key=lambda x: (-len(x[1]), -x[3]))
        for item, cov, inums, _ in remaining:
            new_bits = cov - union_cov
            new_nums = (inums & query_nums) - union_nums
            if new_bits or new_nums:
                union_cov |= new_bits
                union_nums |= new_nums
                contributing_ids.append(_item_id(item))
            if (len(union_cov) / n_comps) >= scattered_coverage_threshold and (
                not query_nums or query_nums <= union_nums
            ):
                break
        if (
            len(contributing_ids) >= 2
            and (len(union_cov) / n_comps) >= scattered_coverage_threshold
            and (not query_nums or query_nums <= union_nums)
        ):
            return AlignmentResult(
                seed_id=seed_id,
                status="scattered",
                matched_mem_ids=contributing_ids,
                candidate_mem_ids=cand_ids,
                primary_mem_id=None,
                scores=scores,
                judge_notes="proposition_split_across_multiple_items",
            )

    return AlignmentResult(
        seed_id=seed_id,
        status="omitted",
        candidate_mem_ids=cand_ids,
        scores=scores,
        judge_notes="insufficient_proposition_coverage",
    )


def align_critical_fact(
    seed: Any,
    store: Sequence[Any],
    judge_fn: Callable[[Any, list[Any]], dict[str, Any]] | None = None,
    embed_fn: Callable[[list[str]], Any] | None = None,
    top_k: int = 10,
) -> AlignmentResult:
    """Align a seed's critical_fact to stored MemItems.

    1. Recalls top-k candidates using lexical (+ optional embedding) recall.
    2. If ``judge_fn`` is provided, calls ``judge_fn(seed, candidate_items)`` expecting a dict
       with keys ``status`` (``omitted`` | ``carried`` | ``scattered``),
       ``matched_mem_ids``, optional ``primary_mem_id``, and optional ``notes``.
    3. Otherwise uses the deterministic component-coverage fallback.
    """
    seed_id = str(_get_field(seed, "seed_id", ""))
    candidates = recall_candidates(seed, store, top_k=top_k, embed_fn=embed_fn)
    if judge_fn is None:
        return _heuristic_align(seed, candidates)

    cand_items = [it for it, _ in candidates]
    cand_ids = [_item_id(it) for it in cand_items]
    scores = {_item_id(it): sc for it, sc in candidates}

    if not cand_items:
        return AlignmentResult(
            seed_id=seed_id,
            status="omitted",
            candidate_mem_ids=[],
            scores={},
            judge_notes="no_candidates_recalled",
        )

    out = judge_fn(seed, cand_items)
    status = out.get("status", "omitted")
    if status not in {"omitted", "carried", "scattered"}:
        raise ValueError(f"Invalid alignment status from judge_fn: {status!r}")
    matched = [str(m) for m in out.get("matched_mem_ids", [])]
    primary = out.get("primary_mem_id")
    if primary is None and status == "carried" and matched:
        primary = matched[0]
    if status != "carried":
        primary = None

    return AlignmentResult(
        seed_id=seed_id,
        status=status,
        matched_mem_ids=matched,
        candidate_mem_ids=cand_ids,
        primary_mem_id=str(primary) if primary is not None else None,
        scores=scores,
        judge_notes=str(out.get("notes", "")),
        meta={k: v for k, v in out.items() if k not in {"status", "matched_mem_ids", "primary_mem_id", "notes"}},
    )
