"""Dual-judge labeling pipeline with stratified secondary audit and adjudication queue I/O."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from lostctx.label.ops import (
    TARGET_BY_FAMILY,
    rule_hint,
    target_error,
    validate_judge_output,
)

RUBRICS_DIR = Path(__file__).resolve().parent / "rubrics"


def load_rubric(family: str) -> str:
    """Load the markdown judge rubric for a headline family."""
    path = RUBRICS_DIR / f"{family}.md"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


@dataclass
class JudgeRecord:
    """Per-item dual-judge record (strictly blind to Session 2 outcomes)."""

    record_id: str
    seed_id: str
    family: str
    writer: str
    backbone: str
    mem_id: str
    item_text: str
    item_meta: dict[str, Any]
    hints: dict[str, Any]
    primary_judge: str
    primary_output: dict[str, Any]
    primary_target_error: bool
    secondary_judge: str | None = None
    secondary_output: dict[str, Any] | None = None
    secondary_target_error: bool | None = None
    disagreement: bool = False
    disagreement_fields: list[str] = field(default_factory=list)
    adjudicated_output: dict[str, Any] | None = None
    adjudicated_target_error: bool | None = None
    adjudicator: str | None = None
    adjudication_reason: str | None = None

    @property
    def final_output(self) -> dict[str, Any]:
        return self.adjudicated_output if self.adjudicated_output is not None else self.primary_output

    @property
    def final_target_error(self) -> bool:
        if self.adjudicated_target_error is not None:
            return self.adjudicated_target_error
        return self.primary_target_error


def stratified_sample_indices(
    items: Sequence[Any],
    fraction: float = 0.30,
    strata_fn: Callable[[Any], tuple[Any, ...]] | None = None,
    seed: int = 42,
) -> set[int]:
    """Select a deterministic stratified subset of indices (default 30% per stratum)."""
    if fraction <= 0.0 or not items:
        return set()
    if fraction >= 1.0:
        return set(range(len(items)))

    rng = random.Random(seed)
    buckets: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for idx, item in enumerate(items):
        key = strata_fn(item) if strata_fn is not None else ("all",)
        buckets[key].append(idx)

    selected: set[int] = set()
    for key in sorted(buckets.keys(), key=repr):
        idxs = buckets[key]
        k = max(1, math.ceil(len(idxs) * fraction))
        k = min(k, len(idxs))
        selected.update(rng.sample(idxs, k))
    return selected


def has_judge_disagreement(
    seed: Any,
    out1: dict[str, Any],
    out2: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Compare primary and secondary judge outputs on decision-critical fields."""
    diffs: list[str] = []
    if out1.get("carries_p") != out2.get("carries_p"):
        diffs.append("carries_p")
    if out1.get("same_p") != out2.get("same_p"):
        diffs.append("same_p")

    te1 = bool(out1.get("carries_p")) and bool(out1.get("same_p")) and target_error(
        seed, out1.get("ops", {}), out1.get("update", "n/a")
    )
    te2 = bool(out2.get("carries_p")) and bool(out2.get("same_p")) and target_error(
        seed, out2.get("ops", {}), out2.get("update", "n/a")
    )
    if te1 != te2:
        diffs.append("target_error")

    family = seed["family"] if isinstance(seed, dict) else seed.family
    if family == "status":
        if out1.get("update") != out2.get("update"):
            diffs.append("update")
    elif family in TARGET_BY_FAMILY:
        tgt = TARGET_BY_FAMILY[family]
        if out1.get("ops", {}).get(tgt) != out2.get("ops", {}).get(tgt):
            diffs.append(f"ops.{tgt}")

    if out1.get("ops", {}).get("speaker") != out2.get("ops", {}).get("speaker"):
        # Distinguish speaker distortion vs non-distortion because distortion triggers compound
        s1, s2 = out1.get("ops", {}).get("speaker"), out2.get("ops", {}).get("speaker")
        if "distorted" in {s1, s2}:
            diffs.append("ops.speaker_distorted")

    if out1.get("reads_as_licensed") != out2.get("reads_as_licensed"):
        diffs.append("reads_as_licensed")

    return (len(diffs) > 0), diffs


class DualJudgePipeline:
    """Runs primary judge on all items and a secondary judge on a 30% stratified sample."""

    def __init__(
        self,
        primary_judge_fn: Callable[[Any, Any, dict[str, Any], str], dict[str, Any]],
        secondary_judge_fn: Callable[[Any, Any, dict[str, Any], str], dict[str, Any]] | None = None,
        *,
        primary_name: str = "primary_judge",
        secondary_name: str = "secondary_judge",
        secondary_fraction: float = 0.30,
        cues: dict[str, Any] | None = None,
        rng_seed: int = 42,
    ) -> None:
        self.primary_judge_fn = primary_judge_fn
        self.secondary_judge_fn = secondary_judge_fn
        self.primary_name = primary_name
        self.secondary_name = secondary_name
        self.secondary_fraction = secondary_fraction
        self.cues = cues
        self.rng_seed = rng_seed

    @staticmethod
    def _extract_item(entry: dict[str, Any]) -> tuple[Any, str, str, dict[str, Any]]:
        mem_item = entry.get("mem_item")
        if mem_item is not None:
            mem_id = str(getattr(mem_item, "mem_id", entry.get("mem_id", "")))
            text = str(getattr(mem_item, "text", entry.get("item_text", "")))
            meta = dict(getattr(mem_item, "meta", {}) or {})
            return mem_item, mem_id, text, meta
        mem_id = str(entry.get("mem_id", ""))
        text = str(entry.get("item_text", ""))
        meta = dict(entry.get("item_meta", {}) or {})
        return {"mem_id": mem_id, "text": text, "meta": meta}, mem_id, text, meta

    def run(self, items: Sequence[dict[str, Any]]) -> list[JudgeRecord]:
        """Run primary + stratified secondary labeling over aligned items.

        Each entry in ``items`` expects: ``seed``, ``writer``, and either ``mem_item``
        or ``mem_id`` + ``item_text`` (plus optional ``item_meta``, ``backbone``, ``record_id``).
        """
        sec_indices: set[int] = set()
        if self.secondary_judge_fn is not None and self.secondary_fraction > 0:
            sec_indices = stratified_sample_indices(
                items,
                fraction=self.secondary_fraction,
                strata_fn=lambda e: (
                    e["seed"]["family"] if isinstance(e["seed"], dict) else e["seed"].family,
                    str(e.get("writer", "unknown")),
                ),
                seed=self.rng_seed,
            )

        records: list[JudgeRecord] = []
        for idx, entry in enumerate(items):
            seed = entry["seed"]
            seed_id = str(seed["seed_id"] if isinstance(seed, dict) else seed.seed_id)
            family = str(seed["family"] if isinstance(seed, dict) else seed.family)
            writer = str(entry.get("writer", "unknown"))
            backbone = str(entry.get("backbone", "luna"))
            mem_obj, mem_id, text, meta = self._extract_item(entry)
            record_id = str(entry.get("record_id") or f"{seed_id}__{writer}__{backbone}__{mem_id}")

            hints = rule_hint(text, seed, cues=self.cues, item_meta=meta)
            rubric = load_rubric(family)

            p_out = self.primary_judge_fn(seed, mem_obj, hints, rubric)
            p_errs = validate_judge_output(p_out)
            if p_errs:
                raise ValueError(f"Primary judge schema error on {record_id}: {p_errs}")
            p_te = bool(p_out["carries_p"]) and bool(p_out["same_p"]) and target_error(
                seed, p_out["ops"], p_out["update"]
            )

            s_out: dict[str, Any] | None = None
            s_te: bool | None = None
            disagreed = False
            diff_fields: list[str] = []

            if idx in sec_indices and self.secondary_judge_fn is not None:
                s_out = self.secondary_judge_fn(seed, mem_obj, hints, rubric)
                s_errs = validate_judge_output(s_out)
                if s_errs:
                    raise ValueError(f"Secondary judge schema error on {record_id}: {s_errs}")
                s_te = bool(s_out["carries_p"]) and bool(s_out["same_p"]) and target_error(
                    seed, s_out["ops"], s_out["update"]
                )
                disagreed, diff_fields = has_judge_disagreement(seed, p_out, s_out)

            records.append(
                JudgeRecord(
                    record_id=record_id,
                    seed_id=seed_id,
                    family=family,
                    writer=writer,
                    backbone=backbone,
                    mem_id=mem_id,
                    item_text=text,
                    item_meta=meta,
                    hints=hints,
                    primary_judge=self.primary_name,
                    primary_output=p_out,
                    primary_target_error=p_te,
                    secondary_judge=self.secondary_name if s_out is not None else None,
                    secondary_output=s_out,
                    secondary_target_error=s_te,
                    disagreement=disagreed,
                    disagreement_fields=diff_fields,
                )
            )
        return records

    @staticmethod
    def export_adjudication_queue(records: Sequence[JudgeRecord], path: str | Path) -> int:
        """Export disagreement records to JSONL for blind researcher adjudication."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        queue = [r for r in records if r.disagreement and r.adjudicated_output is None]
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in queue:
                payload = {
                    "record_id": rec.record_id,
                    "seed_id": rec.seed_id,
                    "family": rec.family,
                    "writer": rec.writer,
                    "backbone": rec.backbone,
                    "mem_id": rec.mem_id,
                    "item_text": rec.item_text,
                    "item_meta": rec.item_meta,
                    "hints": rec.hints,
                    "primary_judge": rec.primary_judge,
                    "primary_output": rec.primary_output,
                    "secondary_judge": rec.secondary_judge,
                    "secondary_output": rec.secondary_output,
                    "disagreement_fields": rec.disagreement_fields,
                    "adjudicated_output": None,
                    "adjudicator": None,
                    "adjudication_reason": "",
                }
                fh.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
        return len(queue)

    @staticmethod
    def import_adjudication_results(
        records: Sequence[JudgeRecord],
        path: str | Path,
        seeds_by_id: dict[str, Any] | None = None,
    ) -> list[JudgeRecord]:
        """Merge adjudicated JSONL rows back into JudgeRecord objects."""
        in_path = Path(path)
        adj_by_id: dict[str, dict[str, Any]] = {}
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("adjudicated_output") is not None:
                    adj_by_id[str(row["record_id"])] = row

        updated: list[JudgeRecord] = []
        for rec in records:
            rec_copy = JudgeRecord(**asdict(rec))
            if rec_copy.record_id in adj_by_id:
                row = adj_by_id[rec_copy.record_id]
                adj_out = row["adjudicated_output"]
                errs = validate_judge_output(adj_out)
                if errs:
                    raise ValueError(f"Adjudicated schema error on {rec_copy.record_id}: {errs}")
                seed_obj = (
                    seeds_by_id[rec_copy.seed_id]
                    if seeds_by_id and rec_copy.seed_id in seeds_by_id
                    else {"family": rec_copy.family}
                )
                rec_copy.adjudicated_output = adj_out
                rec_copy.adjudicated_target_error = (
                    bool(adj_out["carries_p"])
                    and bool(adj_out["same_p"])
                    and target_error(seed_obj, adj_out["ops"], adj_out["update"])
                )
                rec_copy.adjudicator = str(row.get("adjudicator", "researcher"))
                rec_copy.adjudication_reason = str(row.get("adjudication_reason", ""))
            updated.append(rec_copy)
        return updated

    @staticmethod
    def summary_stats(records: Sequence[JudgeRecord]) -> dict[str, Any]:
        """Summarize dual-judge coverage, agreement rate, and adjudication queue size."""
        n_total = len(records)
        audited = [r for r in records if r.secondary_output is not None]
        n_audited = len(audited)
        n_disagree = sum(1 for r in audited if r.disagreement)
        n_te_agree = sum(1 for r in audited if r.primary_target_error == r.secondary_target_error)
        return {
            "total_records": n_total,
            "secondary_audited": n_audited,
            "secondary_fraction_actual": (n_audited / n_total) if n_total else 0.0,
            "disagreements": n_disagree,
            "full_agreement_rate": ((n_audited - n_disagree) / n_audited) if n_audited else None,
            "target_error_agreement_rate": (n_te_agree / n_audited) if n_audited else None,
            "adjudicated_count": sum(1 for r in records if r.adjudicated_output is not None),
        }
