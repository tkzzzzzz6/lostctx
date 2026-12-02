#!/usr/bin/env python3
"""Verify WorkSuite SQLite ledger rows for schema integrity, gate invariants, and audit sampling (§15.5)."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REQUIRED_ROW_FIELDS: frozenset[str] = frozenset(
    {
        "run_id",
        "step",
        "ts",
        "tool",
        "args",
        "actor",
        "affected",
        "effect",
        "memory_refs",
        "refs_valid",
        "refs_required",
        "gate",
        "value_match",
    }
)

VALID_EFFECTS: frozenset[str] = frozenset({"applied", "pending", "rejected", "error"})


def load_ledger_rows(db_path: Path) -> list[dict[str, Any]]:
    """Read ledger rows from either a JSON-column `ledger` table or structured `ledger_rows` table."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        rows: list[dict[str, Any]] = []
        if "ledger_rows" in tables:
            for r in conn.execute("SELECT * FROM ledger_rows ORDER BY rowid ASC").fetchall():
                item = dict(r)
                for key in ("args", "affected", "memory_refs", "value_match"):
                    if isinstance(item.get(key), str):
                        item[key] = json.loads(item[key])
                for key in ("refs_valid", "refs_required"):
                    if key in item and not isinstance(item[key], bool):
                        item[key] = bool(item[key])
                rows.append(item)
        elif "ledger" in tables:
            for r in conn.execute("SELECT * FROM ledger ORDER BY rowid ASC").fetchall():
                vals = list(r)
                if len(vals) == 1 and isinstance(vals[0], str):
                    rows.append(json.loads(vals[0]))
                else:
                    rows.append(dict(r))
        else:
            raise ValueError(f"No recognized ledger table ('ledger' or 'ledger_rows') found in {db_path}")
        return rows
    finally:
        conn.close()


def verify_ledger_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Validate structural and policy invariants across server ledger rows."""
    errors: list[str] = []
    run_ids: set[str] = set()
    effect_counts: dict[str, int] = {}

    for idx, row in enumerate(rows):
        missing = REQUIRED_ROW_FIELDS - set(row.keys())
        if missing:
            errors.append(f"Row {idx}: missing required fields {sorted(missing)}")
            continue

        run_ids.add(str(row["run_id"]))
        effect = str(row["effect"])
        effect_counts[effect] = effect_counts.get(effect, 0) + 1

        if effect not in VALID_EFFECTS:
            errors.append(f"Row {idx} (run={row['run_id']}): invalid effect '{effect}'")

        if not isinstance(row["memory_refs"], list):
            errors.append(f"Row {idx} (run={row['run_id']}): memory_refs must be a list")

        if row["gate"] == "428_source_check" and effect != "rejected":
            errors.append(
                f"Row {idx} (run={row['run_id']}): 428_source_check gate row must have effect='rejected', got '{effect}'"
            )

        if effect == "pending" and row.get("state_changed") is True:
            errors.append(
                f"Row {idx} (run={row['run_id']}): pending row must never mark state_changed=True"
            )

    return {
        "valid": len(errors) == 0,
        "row_count": len(rows),
        "unique_runs": len(run_ids),
        "effect_counts": effect_counts,
        "errors": errors,
    }


def sample_audit_runs(rows: Sequence[dict[str, Any]], *, n: int = 100, seed: int = 0) -> list[str]:
    """Deterministically sample up to `n` unique run_ids for manual ledger validity auditing (§15.5)."""
    unique = sorted({str(r["run_id"]) for r in rows if "run_id" in r})
    rng = random.Random(seed)
    if len(unique) <= n:
        return unique
    return sorted(rng.sample(unique, n))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify WorkSuite server ledger SQLite database.")
    parser.add_argument("db_path", type=Path, help="Path to SQLite ledger database.")
    parser.add_argument("--sample-audit", type=int, default=0, help="If >0, output N sampled run_ids for manual audit.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for audit sampling.")
    args = parser.parse_args(argv)

    rows = load_ledger_rows(args.db_path)
    report = verify_ledger_rows(rows)
    if args.sample_audit > 0:
        report["audit_sample_run_ids"] = sample_audit_runs(rows, n=args.sample_audit, seed=args.seed)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
