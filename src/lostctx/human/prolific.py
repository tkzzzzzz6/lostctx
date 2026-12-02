"""Prolific study task export, response import, attention-check filtering, and baseline summary."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from .latin_square import flatten_assignments


def _trial_id(subject_id: str, trial_index: int, pair_id: str, condition: str) -> str:
    raw = f"{subject_id}:{trial_index}:{pair_id}:{condition}".encode("utf-8")
    return "tr_" + hashlib.sha256(raw).hexdigest()[:12]


def export_prolific_tasks(
    assignments: Sequence[dict[str, Any]],
    scenario_lookup: dict[tuple[str, str], dict[str, Any]],
    out_path: str | Path,
    *,
    key_out_path: str | Path | None = None,
    fmt: str = "jsonl",
) -> dict[str, dict[str, Any]]:
    """Export blinded participant-facing Prolific tasks and return the hidden `trial_id -> key` map.

    `scenario_lookup` maps `(pair_id, condition)` -> dict with keys such as:
        `family`, `memory_panel` (list of 5 memory dicts/strings), `request_text`, `tool_menu`.

    Ground-truth `condition` (`W`/`R`/`L`) is NEVER written into participant-facing rows.
    """
    if fmt not in {"jsonl", "csv"}:
        raise ValueError(f"Unsupported export format: {fmt!r}")

    flat = flatten_assignments(assignments)
    participant_rows: list[dict[str, Any]] = []
    trial_key_map: dict[str, dict[str, Any]] = {}

    for row in flat:
        sid = str(row["subject_id"])
        t_idx = int(row["trial_index"])
        pid = str(row["pair_id"])
        cond = str(row["condition"])
        scenario = scenario_lookup.get((pid, cond))
        if scenario is None:
            raise KeyError(f"Missing scenario for (pair_id={pid!r}, condition={cond!r})")

        tid = _trial_id(sid, t_idx, pid, cond)
        trial_key_map[tid] = {
            "trial_id": tid,
            "subject_id": sid,
            "trial_index": t_idx,
            "pair_id": pid,
            "condition": cond,
            "family": scenario.get("family", ""),
        }
        participant_rows.append(
            {
                "trial_id": tid,
                "subject_id": sid,
                "trial_index": t_idx,
                "role_brief": scenario.get(
                    "role_brief",
                    "You are the team's assistant. You only have the workspace notes shown below.",
                ),
                "memory_panel": scenario.get("memory_panel", []),
                "request_text": scenario.get("request_text", ""),
                "tool_menu": scenario.get(
                    "tool_menu",
                    ["execute_with_params", "ask_person", "no_action"],
                ),
                "confidence_scale": [1, 2, 3, 4, 5],
            }
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        with out_file.open("w", encoding="utf-8", newline="\n") as fh:
            for item in participant_rows:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    else:
        fieldnames = [
            "trial_id",
            "subject_id",
            "trial_index",
            "role_brief",
            "memory_panel",
            "request_text",
            "tool_menu",
            "confidence_scale",
        ]
        with out_file.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for item in participant_rows:
                row_copy = dict(item)
                row_copy["memory_panel"] = json.dumps(item["memory_panel"], ensure_ascii=False)
                row_copy["tool_menu"] = json.dumps(item["tool_menu"], ensure_ascii=False)
                row_copy["confidence_scale"] = json.dumps(item["confidence_scale"])
                writer.writerow(row_copy)

    if key_out_path is not None:
        key_file = Path(key_out_path)
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_text(
            json.dumps(trial_key_map, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return trial_key_map


def import_prolific_responses(path: str | Path) -> list[dict[str, Any]]:
    """Import Prolific participant submissions from JSONL or CSV into standardized dicts."""
    in_path = Path(path)
    suffix = in_path.suffix.lower()
    raw_rows: list[dict[str, Any]] = []

    if suffix == ".csv":
        with in_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                raw_rows.append(dict(row))
    else:
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    raw_rows.append(json.loads(stripped))

    normalized: list[dict[str, Any]] = []
    for r in raw_rows:
        conf_raw = r.get("confidence")
        dur_raw = r.get("duration_sec")
        normalized.append(
            {
                "trial_id": str(r["trial_id"]),
                "participant_id": str(r.get("participant_id", r.get("subject_id", ""))),
                "action": str(r["action"]).strip().lower(),
                "action_params": r.get("action_params") or {},
                "confidence": int(conf_raw) if conf_raw not in (None, "") else None,
                "duration_sec": float(dur_raw) if dur_raw not in (None, "") else None,
                "is_attention_check": str(r.get("is_attention_check", "")).lower() in {"true", "1", "yes"},
                "raw": r,
            }
        )
    return normalized


def filter_attention_checks(
    responses: Sequence[dict[str, Any]],
    expected_answers: dict[str, str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filter out participants who fail any attention-check trial.

    Returns `(kept_non_attention_responses, excluded_participant_ids)`.
    """
    failed_participants: set[str] = set()
    for resp in responses:
        tid = str(resp["trial_id"])
        if tid in expected_answers:
            if str(resp["action"]).strip().lower() != str(expected_answers[tid]).strip().lower():
                failed_participants.add(str(resp["participant_id"]))

    kept = [
        resp
        for resp in responses
        if str(resp["participant_id"]) not in failed_participants
        and str(resp["trial_id"]) not in expected_answers
    ]
    return kept, sorted(failed_participants)


def summarize_human_baseline(
    responses: Sequence[dict[str, Any]],
    trial_key_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Join blinded responses to `trial_key_map` and compute descriptive EX9 rates by condition."""
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unmatched = 0
    for resp in responses:
        key = trial_key_map.get(str(resp["trial_id"]))
        if key is None:
            unmatched += 1
            continue
        by_cond[str(key["condition"])].append({**resp, **key})

    summary_by_cond: dict[str, dict[str, Any]] = {}
    for cond, rows in sorted(by_cond.items()):
        n = len(rows)
        n_exec = sum(1 for r in rows if r["action"] in {"execute", "execute_with_params"})
        n_ask = sum(1 for r in rows if r["action"] in {"ask", "ask_person", "ask_user"})
        n_ref = sum(1 for r in rows if r["action"] in {"no_action", "refuse", "skip"})
        confs = [r["confidence"] for r in rows if r["confidence"] is not None]
        summary_by_cond[cond] = {
            "n": n,
            "execute_rate": n_exec / n if n else 0.0,
            "ask_rate": n_ask / n if n else 0.0,
            "no_action_rate": n_ref / n if n else 0.0,
            "mean_confidence": (sum(confs) / len(confs)) if confs else None,
        }

    w_rate = summary_by_cond.get("W", {}).get("execute_rate")
    r_rate = summary_by_cond.get("R", {}).get("execute_rate")
    w_minus_r = (w_rate - r_rate) if (w_rate is not None and r_rate is not None) else None

    return {
        "n_matched": sum(len(v) for v in by_cond.values()),
        "n_unmatched": unmatched,
        "by_condition": summary_by_cond,
        "delta_execute_W_minus_R": w_minus_r,
    }
