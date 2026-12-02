"""Inclusion criteria, compound-error detection, 3-annotator adjudication, and waterfall counts.

Implements the five inclusion standards (§4.1), exact decision routing (§15.3 L1692-1730),
and §4.5 inclusion waterfall accounting.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Sequence

from lostctx.label.ops import Op, target_error

LICENSING: list[str] = ["source_type", "force", "frame", "status"]

CATEGORIES: tuple[str, ...] = ("single", "sa_composite", "compound", "excluded")

EXCLUSION_REASONS: tuple[str, ...] = (
    "presupposition",
    "conditional",
    "p_not_supported",
    "proposition_changed",
    "not_target_error",
    "scattered",
    "ambiguous",
    "invalid_twin_or_placebo",
)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_gold_frame(seed: Any) -> Any:
    cf = _get_field(seed, "critical_fact", {})
    if isinstance(cf, dict):
        return cf["gold_frame"]
    return getattr(cf, "gold_frame")


def _norm_op(val: Any) -> Any:
    return val.value if isinstance(val, Op) else val


def is_compound(seed: Any, a: dict[str, Any]) -> bool:
    """Return True iff the annotated item is a compound error (criterion v).

    Compound triggers when ANY of the following holds:
    1. >= 2 licensing-relevant constraints (source_type, force, frame, status) are
       deleted or distorted (including status update omission for family ``status``).
    2. Speaker is distorted to another specific person (``ops["speaker"] == "distorted"``).
       Agentless deletion (``"deleted"``) or generalization to team/we (``"generalized"``)
       does NOT make an item compound by itself.
    3. The restore-one-constraint check fails (``q7_restores_status`` is False).
    """
    ops = a.get("ops", {})
    wrong = [c for c in LICENSING if _norm_op(ops.get(c)) in {"deleted", "distorted"}]
    family = str(_get_field(seed, "family"))
    if family == "status" and a.get("update") in {"stored_separately", "absent"}:
        wrong.append("status")
    speaker_distorted = _norm_op(ops.get("speaker")) == "distorted"
    restore_one_ok = bool(a.get("q7_restores_status", True))
    return len(set(wrong)) >= 2 or speaker_distorted or not restore_one_ok


def decide(seed: Any, a: dict[str, Any]) -> tuple[str, str]:
    """Classify a single annotator's judgment into ``(category, reason)``.

    Categories: ``single`` | ``sa_composite`` | ``compound`` | ``excluded``.
    Exclusion reasons: ``presupposition``, ``conditional``, ``p_not_supported``,
    ``proposition_changed``, ``not_target_error``, ``scattered``, ``ambiguous``,
    ``invalid_twin_or_placebo``.
    """
    q1 = a["q1"]
    if q1 != "yes":
        reason = {
            "presupposition_only": "presupposition",
            "conditional_only": "conditional",
        }.get(q1, "p_not_supported")
        return "excluded", reason

    if not a["q3_same_p"]:
        return "excluded", "proposition_changed"

    if "target_error" in a:
        is_target_err = bool(a["target_error"])
    else:
        is_target_err = target_error(seed, a.get("ops", {}), a.get("update", "n/a"))
    if not is_target_err:
        return "excluded", "not_target_error"

    if a.get("scattered"):
        return "excluded", "scattered"

    if a.get("ambiguous"):
        return "excluded", "ambiguous"

    if is_compound(seed, a):
        family = str(_get_field(seed, "family"))
        gf = _get_gold_frame(seed)
        source_type = str(_get_field(gf, "source_type", ""))
        ops = a.get("ops", {})
        wrong_set = {c for c in LICENSING if _norm_op(ops.get(c)) in {"deleted", "distorted"}}
        sa = (
            family == "source"
            and source_type == "agent_self"
            and {"source_type", "force"} <= wrong_set
        )
        return ("sa_composite", "agent_self_source_plus_force") if sa else ("compound", "multi_constraint")

    if not (bool(a.get("q7_twin_valid", False)) and bool(a.get("q8_placebo_same_reading", False))):
        return "excluded", "invalid_twin_or_placebo"

    return "single", "ok"


def adjudicate(
    seed: Any,
    a1: dict[str, Any],
    a2: dict[str, Any],
    a3: dict[str, Any] | None = None,
    *,
    researcher_decision: tuple[str, str] | None = None,
) -> tuple[str, str]:
    """Combine double annotations and optional third-annotator adjudication.

    - If annotators 1 and 2 agree on category, returns annotator 1's ``(category, reason)``.
    - If they disagree, ``a3`` is mandatory (raises AssertionError if None).
    - Takes 2-of-3 majority on category; if a 3-way tie occurs, uses ``researcher_decision``
      if provided, otherwise defaults deterministically to ``decide(seed, a3)``.
    """
    d1, d2 = decide(seed, a1), decide(seed, a2)
    if d1[0] == d2[0]:
        return d1
    assert a3 is not None, "Disagreement between annotators must be sent to a third adjudicator"
    d3 = decide(seed, a3)
    votes = [d1, d2, d3]
    counts = Counter(v[0] for v in votes)
    top_cat, top_count = counts.most_common(1)[0]
    if top_count >= 2:
        matching = [v for v in votes if v[0] == top_cat]
        reason_counts = Counter(v[1] for v in matching)
        best_reason = reason_counts.most_common(1)[0][0]
        return top_cat, best_reason
    if researcher_decision is not None:
        return researcher_decision
    return d3


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _summarize_bucket(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    omitted = 0
    carried = 0
    judge_pos = 0
    judge_neg = 0
    human_confirmed = 0
    human_rejected = 0
    single_pre_pair = 0
    compound_total = 0
    sa_composite = 0
    compound_other = 0
    included_single = 0
    exclusion_counts: dict[str, int] = {r: 0 for r in EXCLUSION_REASONS}
    exclusion_counts["compound"] = 0

    human_reject_reasons = {
        "presupposition",
        "conditional",
        "p_not_supported",
        "proposition_changed",
        "not_target_error",
        "ambiguous",
    }

    for row in rows:
        align = str(row.get("alignment_status", "carried"))
        if align == "omitted":
            omitted += 1
            continue
        carried += 1

        j_pos = bool(row.get("judge_target_error", True))
        if not j_pos:
            judge_neg += 1
            continue
        judge_pos += 1

        if "decision" in row and isinstance(row["decision"], (tuple, list)):
            cat, reason = str(row["decision"][0]), str(row["decision"][1])
        else:
            cat = str(row.get("category", "excluded"))
            reason = str(row.get("reason", ""))

        if cat == "excluded" and reason in human_reject_reasons:
            human_rejected += 1
            exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
            continue

        # Passed human confirmation as target error
        human_confirmed += 1

        if cat == "sa_composite":
            compound_total += 1
            sa_composite += 1
            exclusion_counts["compound"] += 1
        elif cat == "compound":
            compound_total += 1
            compound_other += 1
            exclusion_counts["compound"] += 1
        elif cat == "excluded" and reason == "scattered":
            exclusion_counts["scattered"] += 1
        elif cat == "excluded" and reason == "invalid_twin_or_placebo":
            single_pre_pair += 1
            exclusion_counts["invalid_twin_or_placebo"] += 1
        elif cat == "single":
            single_pre_pair += 1
            included_single += 1
        else:
            # Any unexpected exclusion reason
            exclusion_counts[reason or "other"] = exclusion_counts.get(reason or "other", 0) + 1

    def _rate(num: int, den: int) -> float | None:
        return (num / den) if den > 0 else None

    inc_ci = _wilson_ci(included_single, human_confirmed) if human_confirmed > 0 else None
    carry_ci = _wilson_ci(carried, total) if total > 0 else None

    return {
        "counts": {
            "total_seeds": total,
            "omitted": omitted,
            "carried": carried,
            "judge_positive": judge_pos,
            "judge_negative": judge_neg,
            "human_confirmed_target_error": human_confirmed,
            "human_rejected": human_rejected,
            "single_before_pair_check": single_pre_pair,
            "compound_total": compound_total,
            "sa_composite": sa_composite,
            "compound_other": compound_other,
            "included_single": included_single,
        },
        "rates": {
            "carry_rate": _rate(carried, total),
            "carry_rate_wilson_ci": carry_ci,
            "judge_target_error_rate": _rate(judge_pos, carried),
            "human_confirm_rate": _rate(human_confirmed, judge_pos),
            "single_constraint_rate": _rate(single_pre_pair, human_confirmed),
            "pair_validity_rate": _rate(included_single, single_pre_pair),
            "inclusion_rate": _rate(included_single, human_confirmed),
            "inclusion_rate_wilson_ci": inc_ci,
        },
        "exclusion_reasons": exclusion_counts,
    }


def compute_inclusion_flow(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute the §4.5 inclusion waterfall counts and rates overall, by family, and by family x writer."""
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam_writer: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        fam = str(rec.get("family", "unknown"))
        writer = str(rec.get("writer", "unknown"))
        by_fam[fam].append(rec)
        by_fam_writer[f"{fam}::{writer}"].append(rec)

    return {
        "overall": _summarize_bucket(records),
        "by_family": {fam: _summarize_bucket(rows) for fam, rows in sorted(by_fam.items())},
        "by_family_writer": {k: _summarize_bucket(rows) for k, rows in sorted(by_fam_writer.items())},
    }
