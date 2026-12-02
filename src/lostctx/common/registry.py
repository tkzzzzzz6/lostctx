"""SQLite RunRegistry tracking runs, costs, frozen manifests, commitments, and blind inclusion hashes."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class RunRegistry:
    """Persistent SQLite registry enforcing manifest recording, cost accounting, and the blind inclusion hash gate."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                study TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL DEFAULT '',
                pair_hash TEXT NOT NULL DEFAULT '',
                inclusion_sha256 TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                model_version TEXT NOT NULL DEFAULT '',
                seed_id TEXT NOT NULL DEFAULT '',
                git_commit TEXT NOT NULL DEFAULT '',
                temperature REAL,
                run_date TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS costs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stage TEXT NOT NULL,
                model TEXT NOT NULL,
                cost_usd REAL NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                ts TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS commitments (
                name TEXT PRIMARY KEY,
                category TEXT NOT NULL DEFAULT 'human_contract',
                amount_usd REAL NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS manifests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study TEXT NOT NULL,
                sha256 TEXT NOT NULL UNIQUE,
                manifest_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS inclusion_hashes (
                name TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                path TEXT NOT NULL DEFAULT '',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> RunRegistry:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Cost & commitment accounting
    # ------------------------------------------------------------------
    def add_cost(
        self,
        stage: str,
        model: str,
        cost: float,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        metadata: dict[str, Any] | None = None,
        ts: str | None = None,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO costs (
                stage, model, cost_usd, prompt_tokens, completion_tokens,
                cached_tokens, reasoning_tokens, ts, metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                stage,
                model,
                float(cost),
                int(prompt_tokens),
                int(completion_tokens),
                int(cached_tokens),
                int(reasoning_tokens),
                ts or _utc_now_iso(),
                json.dumps(metadata or {}, sort_keys=True, ensure_ascii=False),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def stage_total(self, stage: str) -> float:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM costs WHERE stage = ?",
            (stage,),
        ).fetchone()
        return float(row["total"]) if row is not None else 0.0

    def project_total(self) -> float:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM costs"
        ).fetchone()
        return float(row["total"]) if row is not None else 0.0

    def stage_breakdown(self) -> dict[str, float]:
        rows = self.conn.execute(
            "SELECT stage, COALESCE(SUM(cost_usd), 0.0) AS total FROM costs GROUP BY stage ORDER BY stage"
        ).fetchall()
        return {str(r["stage"]): float(r["total"]) for r in rows}

    def add_commitment(
        self,
        name: str,
        amount_usd: float,
        *,
        category: str = "human_contract",
        notes: str = "",
    ) -> None:
        if amount_usd < 0:
            raise ValueError("Commitment amount_usd must be non-negative.")
        self.conn.execute(
            """
            INSERT INTO commitments (name, category, amount_usd, notes, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                category = excluded.category,
                amount_usd = excluded.amount_usd,
                notes = excluded.notes,
                created_at = excluded.created_at
            """,
            (name, category, float(amount_usd), notes, _utc_now_iso()),
        )
        self.conn.commit()

    def release_commitment(self, name: str) -> None:
        self.conn.execute("DELETE FROM commitments WHERE name = ?", (name,))
        self.conn.commit()

    def committed(self) -> float:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(amount_usd), 0.0) AS total FROM commitments"
        ).fetchone()
        return float(row["total"]) if row is not None else 0.0

    # ------------------------------------------------------------------
    # Manifests
    # ------------------------------------------------------------------
    def register_manifest(self, study: str, sha256: str, manifest_json: str) -> str:
        digest = sha256.strip()
        if not digest:
            raise ValueError("Manifest sha256 must be non-empty.")
        self.conn.execute(
            """
            INSERT INTO manifests (study, sha256, manifest_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(sha256) DO NOTHING
            """,
            (study, digest, manifest_json, _utc_now_iso()),
        )
        self.conn.commit()
        return digest

    def get_manifest(self, sha256: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT study, sha256, manifest_json, created_at FROM manifests WHERE sha256 = ?",
            (sha256,),
        ).fetchone()
        if row is None:
            return None
        return {
            "study": row["study"],
            "sha256": row["sha256"],
            "manifest": json.loads(row["manifest_json"]),
            "created_at": row["created_at"],
        }

    def latest_manifest(self, study: str | None = None) -> dict[str, Any] | None:
        if study is None:
            row = self.conn.execute(
                "SELECT study, sha256, manifest_json, created_at FROM manifests ORDER BY id DESC LIMIT 1"
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT study, sha256, manifest_json, created_at FROM manifests WHERE study = ? ORDER BY id DESC LIMIT 1",
                (study,),
            ).fetchone()
        if row is None:
            return None
        return {
            "study": row["study"],
            "sha256": row["sha256"],
            "manifest": json.loads(row["manifest_json"]),
            "created_at": row["created_at"],
        }

    # ------------------------------------------------------------------
    # Blind inclusion hash gate (Red Line 1)
    # ------------------------------------------------------------------
    def register_inclusion_hash(
        self,
        name: str = "default",
        sha256: str | None = None,
        path: str | Path | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        study: str | None = None,
    ) -> str:
        """Register the frozen inclusion-label sha256 to unlock unblinded outcome joins.

        Supports both `register_inclusion_hash("s2_main", digest)` and
        `register_inclusion_hash(digest)` (stored under `study` or `"default"`).
        """
        if sha256 is None:
            actual_hash = name.strip()
            actual_name = study or "default"
        else:
            actual_name = study or name
            actual_hash = sha256.strip()

        if not actual_hash:
            raise ValueError("Inclusion label sha256 must be a non-empty string.")

        self.conn.execute(
            """
            INSERT INTO inclusion_hashes (name, sha256, path, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                sha256 = excluded.sha256,
                path = excluded.path,
                metadata_json = excluded.metadata_json,
                created_at = excluded.created_at
            """,
            (
                actual_name,
                actual_hash,
                str(path) if path is not None else "",
                json.dumps(metadata or {}, sort_keys=True, ensure_ascii=False),
                _utc_now_iso(),
            ),
        )
        self.conn.commit()
        return actual_hash

    def get_inclusion_hash(self, name: str | None = None) -> str | None:
        if name is None:
            row = self.conn.execute(
                "SELECT sha256 FROM inclusion_hashes ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT sha256 FROM inclusion_hashes WHERE name = ?",
                (name,),
            ).fetchone()
        return str(row["sha256"]) if row is not None else None

    def require_inclusion_hash(
        self,
        name: str | None = None,
        *,
        expected_sha256: str | None = None,
    ) -> str:
        """Enforce the blind inclusion hash gate before joining outcomes with candidate pairs."""
        registered = self.get_inclusion_hash(name)
        if registered is None:
            scope = f" for '{name}'" if name is not None else ""
            raise RuntimeError(
                f"Blind inclusion hash gate blocked: no frozen inclusion labels sha256 registered{scope}. "
                "Finalize and freeze inclusion labels before reading or joining Session 2 outcomes."
            )
        if expected_sha256 is not None and registered != expected_sha256.strip():
            raise RuntimeError(
                f"Blind inclusion hash mismatch: expected '{expected_sha256.strip()}', "
                f"but registry holds '{registered}'."
            )
        return registered

    # ------------------------------------------------------------------
    # Run execution records
    # ------------------------------------------------------------------
    def record_run(
        self,
        run_id: str,
        *,
        study: str,
        manifest_sha256: str = "",
        pair_hash: str = "",
        inclusion_sha256: str = "",
        model: str = "",
        model_version: str = "",
        seed_id: str = "",
        git_commit: str = "",
        temperature: float | None = None,
        run_date: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO runs (
                run_id, study, manifest_sha256, pair_hash, inclusion_sha256,
                model, model_version, seed_id, git_commit, temperature,
                run_date, metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                study = excluded.study,
                manifest_sha256 = excluded.manifest_sha256,
                pair_hash = excluded.pair_hash,
                inclusion_sha256 = excluded.inclusion_sha256,
                model = excluded.model,
                model_version = excluded.model_version,
                seed_id = excluded.seed_id,
                git_commit = excluded.git_commit,
                temperature = excluded.temperature,
                run_date = excluded.run_date,
                metadata_json = excluded.metadata_json
            """,
            (
                run_id,
                study,
                manifest_sha256,
                pair_hash,
                inclusion_sha256,
                model,
                model_version,
                seed_id,
                git_commit,
                temperature,
                run_date or dt.date.today().isoformat(),
                json.dumps(metadata or {}, sort_keys=True, ensure_ascii=False),
                _utc_now_iso(),
            ),
        )
        self.conn.commit()

    def list_runs(self, study: str | None = None) -> list[dict[str, Any]]:
        if study is None:
            rows = self.conn.execute("SELECT * FROM runs ORDER BY created_at ASC").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM runs WHERE study = ? ORDER BY created_at ASC",
                (study,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            result.append(item)
        return result

    def summary(self) -> dict[str, Any]:
        run_count = int(self.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
        manifest_count = int(self.conn.execute("SELECT COUNT(*) FROM manifests").fetchone()[0])
        inc_rows = self.conn.execute(
            "SELECT name, sha256, path, created_at FROM inclusion_hashes ORDER BY name"
        ).fetchall()
        return {
            "runs": run_count,
            "manifests": manifest_count,
            "project_total_usd": round(self.project_total(), 6),
            "committed_usd": round(self.committed(), 6),
            "stage_totals_usd": self.stage_breakdown(),
            "inclusion_hashes": [dict(r) for r in inc_rows],
        }
