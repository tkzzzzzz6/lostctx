"""Merge double annotations + adjudication, compute kappa/PABAK, freeze JSONL, register sha256.

Unlocking the blind outcome gate requires writing the canonical frozen inclusion JSONL,
computing its sha256 digest, and registering it in ``RunRegistry.register_inclusion_hash(...)``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lostctx.inclusion.criteria import adjudicate, compute_inclusion_flow, decide
from lostctx.label.ops import target_error

DEFAULT_QUESTIONS: tuple[str, ...] = (
    "q1",
    "q3_same_p",
    "target_error",
    "q6_reads_as_licensed",
    "q7_twin_valid",
    "q8_placebo_same_reading",
    "decision_category",
)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def cohens_kappa(y1: Sequence[Any], y2: Sequence[Any]) -> float:
    """Compute unweighted Cohen's kappa between two categorical label sequences."""
    if len(y1) != len(y2):
        raise ValueError(f"Label sequences must have equal length, got {len(y1)} vs {len(y2)}")
    n = len(y1)
    if n == 0:
        return float("nan")

    p_o = sum(a == b for a, b in zip(y1, y2)) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    cats = set(c1.keys()) | set(c2.keys())
    p_e = sum((c1[c] / n) * (c2[c] / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def pabak(
    y1: Sequence[Any],
    y2: Sequence[Any],
    n_categories: int | None = None,
) -> float:
    """Compute Prevalence-Adjusted Bias-Adjusted Kappa (PABAK).

    For binary labels (k=2), equals ``2 * p_o - 1``. For k > 2 categories, uses the
    generalized Brennan-Prediger form ``(k * p_o - 1) / (k - 1)``.
    """
    if len(y1) != len(y2):
        raise ValueError(f"Label sequences must have equal length, got {len(y1)} vs {len(y2)}")
    n = len(y1)
    if n == 0:
        return float("nan")
    p_o = sum(a == b for a, b in zip(y1, y2)) / n
    k = n_categories if n_categories is not None else max(2, len(set(y1) | set(y2)))
    if k < 2:
        k = 2
    return (k * p_o - 1.0) / (k - 1.0)


def clustered_kappa_ci(
    y1: Sequence[Any],
    y2: Sequence[Any],
    seed_ids: Sequence[str],
    *,
    n_boot: int = 500,
    rng_seed: int = 0,
) -> tuple[float, float]:
    """Seed-clustered percentile bootstrap 95% CI for Cohen's kappa."""
    if not (len(y1) == len(y2) == len(seed_ids)):
        raise ValueError("y1, y2, and seed_ids must have equal length")
    if len(y1) == 0:
        return (float("nan"), float("nan"))

    by_seed: dict[str, list[tuple[Any, Any]]] = defaultdict(list)
    for a, b, sid in zip(y1, y2, seed_ids):
        by_seed[str(sid)].append((a, b))
    clusters = list(by_seed.values())
    n_clusters = len(clusters)
    if n_clusters < 2 or n_boot <= 0:
        k = cohens_kappa(y1, y2)
        return (k, k)

    rng = np.random.default_rng(rng_seed)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idxs = rng.integers(0, n_clusters, size=n_clusters)
        s1: list[Any] = []
        s2: list[Any] = []
        for idx in idxs:
            for v1, v2 in clusters[int(idx)]:
                s1.append(v1)
                s2.append(v2)
        draws[b] = cohens_kappa(s1, s2)
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return (float(lo), float(hi))


def _extract_question_value(seed: Any, ann: dict[str, Any], question: str) -> Any:
    if question == "decision_category":
        return decide(seed, ann)[0]
    if question == "target_error":
        if "target_error" in ann:
            return bool(ann["target_error"])
        return bool(target_error(seed, ann.get("ops", {}), ann.get("update", "n/a")))
    if question == "q6_reads_as_licensed":
        return ann.get("q6_reads_as_licensed", ann.get("reads_as_licensed"))
    if question.startswith("ops."):
        dim = question.split(".", 1)[1]
        return ann.get("ops", {}).get(dim)
    return ann.get(question)


def _metric_block(
    y1: list[Any],
    y2: list[Any],
    sids: list[str],
    *,
    n_boot: int,
    rng_seed: int,
) -> dict[str, Any]:
    pairs = [(a, b, s) for a, b, s in zip(y1, y2, sids) if a is not None and b is not None]
    if not pairs:
        return {
            "n": 0,
            "raw_agreement": None,
            "kappa": None,
            "kappa_ci": None,
            "pabak": None,
            "meets_target_0_7": None,
            "below_retrain_0_6": None,
        }
    v1 = [p[0] for p in pairs]
    v2 = [p[1] for p in pairs]
    ss = [p[2] for p in pairs]
    raw = sum(a == b for a, b in zip(v1, v2)) / len(v1)
    kap = cohens_kappa(v1, v2)
    ci = clustered_kappa_ci(v1, v2, ss, n_boot=n_boot, rng_seed=rng_seed)
    pb = pabak(v1, v2)
    return {
        "n": len(v1),
        "raw_agreement": round(raw, 6),
        "kappa": round(kap, 6),
        "kappa_ci": (round(ci[0], 6), round(ci[1], 6)),
        "pabak": round(pb, 6),
        "meets_target_0_7": bool(kap >= 0.7),
        "below_retrain_0_6": bool(kap < 0.6),
    }


def compute_agreement_report(
    items: Sequence[dict[str, Any]],
    *,
    questions: Sequence[str] = DEFAULT_QUESTIONS,
    n_boot: int = 500,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Compute per-question and per-family Cohen's kappa, raw agreement, and PABAK."""
    overall_by_q: dict[str, Any] = {}
    by_family: dict[str, dict[str, Any]] = {}

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        seed = item["seed"]
        fam = str(_get_field(seed, "family", item.get("family", "unknown")))
        grouped[fam].append(item)

    for q_idx, q in enumerate(questions):
        y1: list[Any] = []
        y2: list[Any] = []
        sids: list[str] = []
        for item in items:
            seed = item["seed"]
            sid = str(_get_field(seed, "seed_id", item.get("seed_id", "")))
            y1.append(_extract_question_value(seed, item["a1"], q))
            y2.append(_extract_question_value(seed, item["a2"], q))
            sids.append(sid)
        overall_by_q[q] = _metric_block(y1, y2, sids, n_boot=n_boot, rng_seed=rng_seed + q_idx)

    for fam, fam_items in sorted(grouped.items()):
        fam_block: dict[str, Any] = {}
        for q_idx, q in enumerate(questions):
            y1 = [_extract_question_value(it["seed"], it["a1"], q) for it in fam_items]
            y2 = [_extract_question_value(it["seed"], it["a2"], q) for it in fam_items]
            sids = [str(_get_field(it["seed"], "seed_id", it.get("seed_id", ""))) for it in fam_items]
            fam_block[q] = _metric_block(y1, y2, sids, n_boot=n_boot, rng_seed=rng_seed + 100 + q_idx)
        by_family[fam] = fam_block

    return {"by_question": overall_by_q, "by_family": by_family}


def _register_hash_in_registry(
    registry: Any,
    sha256_hex: str,
    *,
    label_set: str,
    out_path: Path,
    n_records: int,
    metadata: dict[str, Any],
) -> None:
    """Invoke ``registry.register_inclusion_hash(...)`` adapting to parameter naming."""
    fn = getattr(registry, "register_inclusion_hash")
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    param_names = [p.name for p in params if p.kind != inspect.Parameter.VAR_KEYWORD]

    # Build kwargs matching the registry's declared parameter names
    kw_candidates = {
        "sha256": sha256_hex,
        "hash": sha256_hex,
        "digest": sha256_hex,
        "inclusion_hash": sha256_hex,
        "file_sha256": sha256_hex,
        "label_set": label_set,
        "name": label_set,
        "study": label_set,
        "split": label_set,
        "path": str(out_path),
        "file_path": str(out_path),
        "labels_path": str(out_path),
        "n_records": n_records,
        "count": n_records,
        "meta": metadata,
        "metadata": metadata,
    }

    kwargs: dict[str, Any] = {}
    for pname in param_names:
        if pname in kw_candidates:
            kwargs[pname] = kw_candidates[pname]

    # Check if all required parameters were matched
    required = [
        p.name
        for p in params
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]
    if all(r in kwargs for r in required):
        if has_var_kw and "sha256" not in kwargs:
            kwargs["sha256"] = sha256_hex
        fn(**kwargs)
        return

    # Fallback to positional invocation based on arity
    if len(required) == 1:
        fn(sha256_hex)
    elif len(required) == 2:
        fn(label_set, sha256_hex)
    else:
        fn(label_set, sha256_hex, str(out_path))


def merge_and_freeze(
    items: Sequence[dict[str, Any]],
    out_path: str | Path,
    registry: Any | None = None,
    *,
    label_set: str = "main",
    questions: Sequence[str] = DEFAULT_QUESTIONS,
    n_boot: int = 500,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Merge double annotations + adjudication, write canonical frozen JSONL, and register sha256.

    Each element of ``items`` must contain:
    - ``seed``: Seed object or dict (with ``seed_id``, ``family``, ``critical_fact``)
    - ``a1``, ``a2``: dicts of annotator answers for ``decide`` / ``adjudicate``
    - Optional ``a3`` (required when ``a1`` and ``a2`` disagree on category)
    - Optional ``researcher_decision`` (tuple[str, str]), ``adjudication_reason`` (str)
    - Optional ``item_id``, ``writer``, ``mem_id``, ``alignment_status``, ``judge_target_error``
    """
    agreement = compute_agreement_report(
        items, questions=questions, n_boot=n_boot, rng_seed=rng_seed
    )

    frozen_rows: list[dict[str, Any]] = []
    flow_inputs: list[dict[str, Any]] = []
    adjudicated_count = 0

    for idx, item in enumerate(items):
        seed = item["seed"]
        seed_id = str(_get_field(seed, "seed_id", item.get("seed_id", f"seed_{idx}")))
        family = str(_get_field(seed, "family", item.get("family", "unknown")))
        writer = str(item.get("writer", "unknown"))
        mem_id = str(item.get("mem_id", f"m{idx}"))
        item_id = str(item.get("item_id") or f"{seed_id}__{writer}__{mem_id}")

        a1 = item["a1"]
        a2 = item["a2"]
        a3 = item.get("a3")
        d1 = decide(seed, a1)
        d2 = decide(seed, a2)
        needed_adj = d1[0] != d2[0]
        if needed_adj:
            adjudicated_count += 1

        final_cat, final_reason = adjudicate(
            seed,
            a1,
            a2,
            a3,
            researcher_decision=item.get("researcher_decision"),
        )

        row = {
            "item_id": item_id,
            "seed_id": seed_id,
            "family": family,
            "writer": writer,
            "mem_id": mem_id,
            "category": final_cat,
            "reason": final_reason,
            "d1": [d1[0], d1[1]],
            "d2": [d2[0], d2[1]],
            "adjudicated": needed_adj,
            "adjudication_reason": str(item.get("adjudication_reason", "")),
        }
        frozen_rows.append(row)

        flow_inputs.append(
            {
                "family": family,
                "writer": writer,
                "alignment_status": item.get("alignment_status", "carried"),
                "judge_target_error": item.get("judge_target_error", True),
                "category": final_cat,
                "reason": final_reason,
            }
        )

    # Canonical deterministic ordering
    frozen_rows.sort(key=lambda r: (r["item_id"], r["seed_id"], r["writer"], r["mem_id"]))

    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in frozen_rows]
    canonical_bytes = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    target_path.write_bytes(canonical_bytes)

    digest = hashlib.sha256(canonical_bytes).hexdigest()
    flow = compute_inclusion_flow(flow_inputs)

    if registry is not None:
        _register_hash_in_registry(
            registry,
            digest,
            label_set=label_set,
            out_path=target_path,
            n_records=len(frozen_rows),
            metadata={
                "label_set": label_set,
                "n_records": len(frozen_rows),
                "adjudicated_count": adjudicated_count,
            },
        )

    return {
        "label_set": label_set,
        "path": str(target_path),
        "sha256": digest,
        "n_records": len(frozen_rows),
        "adjudicated_count": adjudicated_count,
        "agreement": agreement,
        "flow": flow,
        "records": frozen_rows,
    }


def verify_frozen_inclusion(path: str | Path, expected_sha256: str) -> bool:
    """Verify that the frozen inclusion JSONL on disk matches the registered sha256."""
    p = Path(path)
    if not p.is_file():
        return False
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    return actual == expected_sha256
