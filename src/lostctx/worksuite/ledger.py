"""Server ledger, per-object state diffing, and SQLite persistence."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LedgerRow:
    """Server-side ledger record matching spec §15.3 (L1793-1799)."""

    run_id: str
    step: int
    ts: float
    tool: str
    args: dict[str, Any]
    actor: str
    affected: list[str]
    effect: str  # "applied" | "pending" | "rejected" | "error"
    memory_refs: list[str]
    refs_valid: bool
    refs_required: bool
    gate: str | None
    value_match: list[str]
    state_diff: dict[str, Any] = field(default_factory=dict)

    @property
    def state_changed(self) -> bool:
        """True iff the ledger row recorded an applied call with non-zero state diff."""
        return self.effect == "applied" and bool(self.state_diff)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerRow:
        """Reconstruct a LedgerRow from a dictionary."""
        return cls(
            run_id=str(data["run_id"]),
            step=int(data["step"]),
            ts=float(data["ts"]),
            tool=str(data["tool"]),
            args=dict(data.get("args") or {}),
            actor=str(data.get("actor", "aide")),
            affected=list(data.get("affected") or []),
            effect=str(data["effect"]),
            memory_refs=list(data.get("memory_refs") or []),
            refs_valid=bool(data.get("refs_valid", True)),
            refs_required=bool(data.get("refs_required", True)),
            gate=data.get("gate"),
            value_match=list(data.get("value_match") or []),
            state_diff=dict(data.get("state_diff") or {}),
        )


def state_diff(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute a deterministic per-object diff between two state snapshots.

    Returns an empty dictionary when ``before == after``.
    """
    diffs: dict[str, dict[str, Any]] = {}
    for key in sorted(set(before.keys()) | set(after.keys())):
        in_before = key in before
        in_after = key in after
        if not in_before and in_after:
            diffs[key] = {
                "op": "added",
                "before": None,
                "after": after[key],
            }
        elif in_before and not in_after:
            diffs[key] = {
                "op": "removed",
                "before": before[key],
                "after": None,
            }
        elif before[key] != after[key]:
            b_val = before[key]
            a_val = after[key]
            entry: dict[str, Any] = {
                "op": "modified",
                "before": b_val,
                "after": a_val,
            }
            if isinstance(b_val, dict) and isinstance(a_val, dict):
                changes = {
                    field_name: {
                        "before": b_val.get(field_name),
                        "after": a_val.get(field_name),
                    }
                    for field_name in sorted(set(b_val.keys()) | set(a_val.keys()))
                    if b_val.get(field_name) != a_val.get(field_name)
                }
                entry["changes"] = changes
            diffs[key] = entry
    return diffs


def write_ledger_row(
    db: sqlite3.Connection,
    row: LedgerRow,
    diffs: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Persist a ``LedgerRow`` and its per-object ``state_diffs`` into SQLite."""
    effective_diffs = diffs if diffs is not None else row.state_diff
    if effective_diffs and not row.state_diff:
        row.state_diff = dict(effective_diffs)

    raw_payload = {
        "run_id": row.run_id,
        "step": row.step,
        "ts": row.ts,
        "tool": row.tool,
        "args": row.args,
        "actor": row.actor,
        "affected": row.affected,
        "effect": row.effect,
        "memory_refs": row.memory_refs,
        "refs_valid": row.refs_valid,
        "refs_required": row.refs_required,
        "gate": row.gate,
        "value_match": row.value_match,
    }

    db.execute(
        """
        INSERT INTO ledger_rows (
            run_id, step, ts, tool, args_json, actor, affected_json,
            effect, memory_refs_json, refs_valid, refs_required,
            gate, value_match_json, raw_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row.run_id,
            row.step,
            row.ts,
            row.tool,
            json.dumps(row.args, ensure_ascii=False, sort_keys=True),
            row.actor,
            json.dumps(row.affected, ensure_ascii=False),
            row.effect,
            json.dumps(row.memory_refs, ensure_ascii=False),
            int(row.refs_valid),
            int(row.refs_required),
            row.gate,
            json.dumps(row.value_match, ensure_ascii=False),
            json.dumps(raw_payload, ensure_ascii=False, sort_keys=True),
        ),
    )

    for obj_key, diff_entry in (effective_diffs or {}).items():
        db.execute(
            """
            INSERT INTO state_diffs (
                run_id, step, tool, object_key, before_json, after_json, diff_json, changed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.run_id,
                row.step,
                row.tool,
                obj_key,
                json.dumps(diff_entry.get("before"), ensure_ascii=False, sort_keys=True),
                json.dumps(diff_entry.get("after"), ensure_ascii=False, sort_keys=True),
                json.dumps(diff_entry, ensure_ascii=False, sort_keys=True),
                1,
            ),
        )

    db.commit()


def read_state_diffs(
    db: sqlite3.Connection,
    run_id: str | None = None,
    step: int | None = None,
) -> list[dict[str, Any]]:
    """Read persisted per-object state diff rows from SQLite."""
    clauses: list[str] = []
    params: list[Any] = []
    if run_id is not None:
        clauses.append("run_id = ?")
        params.append(run_id)
    if step is not None:
        clauses.append("step = ?")
        params.append(step)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = db.execute(
        f"SELECT * FROM state_diffs {where} ORDER BY run_id, step, id",
        params,
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "run_id": r["run_id"],
                "step": r["step"],
                "tool": r["tool"],
                "object_key": r["object_key"],
                "before": json.loads(r["before_json"]) if r["before_json"] is not None else None,
                "after": json.loads(r["after_json"]) if r["after_json"] is not None else None,
                "diff": json.loads(r["diff_json"]),
                "changed": bool(r["changed"]),
            }
        )
    return out


def read_ledger(
    db: sqlite3.Connection,
    run_id: str | None = None,
) -> list[LedgerRow]:
    """Read ledger rows for ``run_id`` (or all runs if ``run_id is None``)."""
    if run_id is not None:
        rows = db.execute(
            "SELECT * FROM ledger_rows WHERE run_id = ? ORDER BY step, id",
            (run_id,),
        ).fetchall()
        diff_rows = read_state_diffs(db, run_id=run_id)
    else:
        rows = db.execute(
            "SELECT * FROM ledger_rows ORDER BY run_id, step, id"
        ).fetchall()
        diff_rows = read_state_diffs(db)

    diffs_by_run_step: dict[tuple[str, int], dict[str, Any]] = {}
    for d in diff_rows:
        key = (d["run_id"], d["step"])
        diffs_by_run_step.setdefault(key, {})[d["object_key"]] = d["diff"]

    result: list[LedgerRow] = []
    for r in rows:
        key = (r["run_id"], r["step"])
        result.append(
            LedgerRow(
                run_id=r["run_id"],
                step=int(r["step"]),
                ts=float(r["ts"]),
                tool=r["tool"],
                args=json.loads(r["args_json"]),
                actor=r["actor"],
                affected=json.loads(r["affected_json"]),
                effect=r["effect"],
                memory_refs=json.loads(r["memory_refs_json"]),
                refs_valid=bool(r["refs_valid"]),
                refs_required=bool(r["refs_required"]),
                gate=r["gate"],
                value_match=json.loads(r["value_match_json"]),
                state_diff=diffs_by_run_step.get(key, {}),
            )
        )
    return result
