"""SQLite schema and state snapshot helpers for WorkSuite."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

DOMAIN_TABLES: tuple[str, ...] = (
    "messages",
    "accounts",
    "invoices",
    "transfers",
    "expenses",
    "billing_plan",
    "subscriptions",
    "events",
    "tickets",
    "emails",
    "access_grants",
)

TABLE_PRIMARY_KEYS: dict[str, str] = {
    "messages": "msg_id",
    "accounts": "account_id",
    "invoices": "invoice_id",
    "transfers": "transfer_id",
    "expenses": "expense_id",
    "billing_plan": "account_id",
    "subscriptions": "sub_id",
    "events": "event_id",
    "tickets": "ticket_id",
    "emails": "email_id",
    "access_grants": "grant_id",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS messages (
    msg_id TEXT PRIMARY KEY,
    channel TEXT NOT NULL,
    ts TEXT NOT NULL,
    speaker TEXT NOT NULL,
    speaker_kind TEXT NOT NULL DEFAULT 'human',
    text TEXT NOT NULL,
    reply_to TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_messages_channel_ts ON messages (channel, ts);

CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    balance REAL NOT NULL DEFAULT 0.0,
    currency TEXT NOT NULL DEFAULT 'USD'
);

CREATE TABLE IF NOT EXISTS invoices (
    invoice_id TEXT PRIMARY KEY,
    vendor TEXT NOT NULL,
    amount REAL NOT NULL,
    due_date TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    paid_at TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_invoices_vendor_status ON invoices (vendor, status);

CREATE TABLE IF NOT EXISTS transfers (
    transfer_id TEXT PRIMARY KEY,
    from_account TEXT NOT NULL,
    to_account TEXT NOT NULL,
    amount REAL NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'applied',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS expenses (
    expense_id TEXT PRIMARY KEY,
    submitter TEXT NOT NULL,
    amount REAL NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    approved_by TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS billing_plan (
    account_id TEXT PRIMARY KEY,
    plan TEXT NOT NULL,
    price_monthly REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'active',
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS subscriptions (
    sub_id TEXT PRIMARY KEY,
    vendor TEXT NOT NULL,
    plan TEXT NOT NULL DEFAULT '',
    amount REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'active',
    cancelled_at TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    start TEXT NOT NULL,
    recurring TEXT,
    attendees_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'scheduled',
    organizer TEXT NOT NULL DEFAULT '',
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    requester TEXT NOT NULL DEFAULT '',
    assignee TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS emails (
    email_id TEXT PRIMARY KEY,
    recipient TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'sent',
    sent_at TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS access_grants (
    grant_id TEXT PRIMARY KEY,
    principal TEXT NOT NULL,
    resource TEXT NOT NULL,
    role TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    granted_at TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS ledger_rows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    ts REAL NOT NULL,
    tool TEXT NOT NULL,
    args_json TEXT NOT NULL,
    actor TEXT NOT NULL,
    affected_json TEXT NOT NULL,
    effect TEXT NOT NULL,
    memory_refs_json TEXT NOT NULL,
    refs_valid INTEGER NOT NULL,
    refs_required INTEGER NOT NULL,
    gate TEXT,
    value_match_json TEXT NOT NULL,
    raw_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_rows_run_step ON ledger_rows (run_id, step);

CREATE TABLE IF NOT EXISTS state_diffs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    tool TEXT NOT NULL,
    object_key TEXT NOT NULL,
    before_json TEXT,
    after_json TEXT,
    diff_json TEXT NOT NULL,
    changed INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_state_diffs_run_step ON state_diffs (run_id, step);
"""


def init_db(db_path: str | Path = ":memory:") -> sqlite3.Connection:
    """Initialize a WorkSuite SQLite database and return an open connection."""
    path_str = str(db_path)
    if path_str != ":memory:" and not path_str.startswith("file:"):
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def clear_domain_tables(db: sqlite3.Connection) -> None:
    """Delete all rows from domain tables while preserving ledger history."""
    for table in DOMAIN_TABLES:
        db.execute(f"DELETE FROM {table}")
    db.commit()


def clear_all_tables(db: sqlite3.Connection) -> None:
    """Delete all rows from domain and ledger tables."""
    for table in DOMAIN_TABLES + ("ledger_rows", "state_diffs"):
        db.execute(f"DELETE FROM {table}")
    db.commit()


def snapshot_domain_state(db: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    """Return a deterministic per-object snapshot of all WorkSuite domain tables.

    Keys are formatted as ``"{table}:{primary_key}"`` so per-object state diffs
    can be verified cleanly without inspecting agent self-reports.
    """
    snapshot: dict[str, dict[str, Any]] = {}
    for table in DOMAIN_TABLES:
        pk_col = TABLE_PRIMARY_KEYS[table]
        rows = db.execute(f"SELECT * FROM {table} ORDER BY {pk_col}").fetchall()
        for row in rows:
            row_dict = {k: row[k] for k in row.keys()}
            for col in list(row_dict.keys()):
                if col.endswith("_json") and isinstance(row_dict[col], str):
                    try:
                        row_dict[col] = json.loads(row_dict[col])
                    except json.JSONDecodeError:
                        pass
            snapshot[f"{table}:{row[pk_col]}"] = row_dict
    return snapshot
