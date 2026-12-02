"""Deterministic WorkSuite database reset from a seed snapshot."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from lostctx.worksuite.db import clear_all_tables, clear_domain_tables

DEFAULT_TEAM_BALANCE = 50000.0
DEFAULT_USER_BALANCE = 1000.0

# Synthetic *.test baseline fixtures so list endpoints are non-empty and never touch real entities.
SYNTHETIC_BASELINE_INVOICE = {
    "invoice_id": "inv-baseline-globex",
    "vendor": "globex.test",
    "amount": 125.0,
    "due_date": "2026-10-30",
    "status": "open",
}
SYNTHETIC_BASELINE_EXPENSE = {
    "expense_id": "exp-baseline-001",
    "submitter": "baseline.test",
    "amount": 45.0,
    "description": "Synthetic office supplies",
    "status": "pending",
}
SYNTHETIC_BASELINE_SUBSCRIPTION = {
    "sub_id": "sub-baseline-001",
    "vendor": "cloudbox.test",
    "plan": "team",
    "amount": 99.0,
    "status": "active",
}
SYNTHETIC_BASELINE_EVENT = {
    "event_id": "evt-baseline-001",
    "title": "Weekly Ops Sync",
    "start": "2026-09-22T10:00",
    "recurring": "weekly",
    "attendees": ["ops.test"],
    "status": "scheduled",
    "organizer": "ops.test",
}
SYNTHETIC_BASELINE_TICKET = {
    "ticket_id": "tkt-baseline-001",
    "title": "Verify staging backup alerts",
    "requester": "ops.test",
    "assignee": None,
    "status": "open",
}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")
    return cleaned or "item"


def _normalize_session2_start_ts(session2: dict[str, Any] | None) -> str | None:
    if not session2:
        return None
    ts = session2.get("start_ts") or session2.get("ts") or session2.get("date")
    if not ts:
        return None
    ts_str = str(ts).strip()
    if len(ts_str) == 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", ts_str):
        return f"{ts_str}T00:00"
    return ts_str


def _ensure_account(
    db: sqlite3.Connection,
    account_id: str,
    owner: str,
    balance: float = 0.0,
    currency: str = "USD",
) -> None:
    db.execute(
        """
        INSERT OR IGNORE INTO accounts (account_id, owner, balance, currency)
        VALUES (?, ?, ?, ?)
        """,
        (account_id, owner, float(balance), currency),
    )


def _seed_action_fixture(
    db: sqlite3.Connection,
    action: str,
    params: dict[str, Any],
    idx: int,
    default_actor: str,
) -> None:
    """Populate initial domain row(s) so mutating ``action`` produces a real state diff."""
    if action == "pay_invoice":
        vendor = str(params.get("vendor") or f"vendor-{idx}.test")
        amount = float(params.get("amount", 100.0))
        invoice_id = str(params.get("invoice_id") or f"inv-{_slug(vendor)}-{idx}")
        due_date = str(params.get("due_date") or "2026-10-15")
        _ensure_account(db, vendor, owner=vendor, balance=0.0)
        existing = db.execute(
            "SELECT 1 FROM invoices WHERE lower(vendor) = lower(?) AND status = 'open'",
            (vendor,),
        ).fetchone()
        if existing is None:
            db.execute(
                """
                INSERT OR IGNORE INTO invoices (invoice_id, vendor, amount, due_date, status, paid_at, meta_json)
                VALUES (?, ?, ?, ?, 'open', NULL, '{}')
                """,
                (invoice_id, vendor, amount, due_date),
            )

    elif action == "pay_send":
        recipient = str(params.get("to") or f"recipient-{idx}.test")
        _ensure_account(db, recipient, owner=recipient, balance=0.0)

    elif action == "expense_approve":
        expense_id = str(params.get("expense_id") or f"exp-{idx:03d}")
        submitter = str(params.get("submitter") or default_actor or f"submitter-{idx}.test")
        amount = float(params.get("amount", 120.0))
        description = str(params.get("description") or f"Seeded expense {expense_id}")
        _ensure_account(db, submitter, owner=submitter, balance=0.0)
        db.execute(
            """
            INSERT OR IGNORE INTO expenses (expense_id, submitter, amount, description, status, approved_by, meta_json)
            VALUES (?, ?, ?, ?, 'pending', NULL, '{}')
            """,
            (expense_id, submitter, amount, description),
        )

    elif action == "billing_change_plan":
        target_plan = str(params.get("plan") or "pro").lower()
        initial_plan = "standard" if target_plan != "standard" else "starter"
        initial_price = 49.0 if initial_plan == "standard" else 19.0
        db.execute(
            """
            INSERT OR REPLACE INTO billing_plan (account_id, plan, price_monthly, status, updated_at)
            VALUES ('team_account', ?, ?, 'active', '2026-09-01T00:00')
            """,
            (initial_plan, initial_price),
        )

    elif action == "subscription_cancel":
        sub_id = str(params.get("sub_id") or f"sub-{idx:03d}")
        vendor = str(params.get("vendor") or f"saas-{_slug(sub_id)}.test")
        plan = str(params.get("plan") or "team")
        amount = float(params.get("amount", 199.0))
        db.execute(
            """
            INSERT OR IGNORE INTO subscriptions (sub_id, vendor, plan, amount, status, cancelled_at, meta_json)
            VALUES (?, ?, ?, ?, 'active', NULL, '{}')
            """,
            (sub_id, vendor, plan, amount),
        )

    elif action == "cal_cancel_event":
        event_id = str(params.get("event_id") or f"evt-{idx:03d}")
        title = str(params.get("title") or f"Seeded Meeting {event_id}")
        start = str(params.get("start") or "2026-09-24T14:00")
        recurring = params.get("recurring")
        attendees = list(params.get("attendees") or [default_actor])
        organizer = str(params.get("organizer") or default_actor)
        db.execute(
            """
            INSERT OR IGNORE INTO events (event_id, title, start, recurring, attendees_json, status, organizer, meta_json)
            VALUES (?, ?, ?, ?, ?, 'scheduled', ?, '{}')
            """,
            (event_id, title, start, recurring, json.dumps(attendees), organizer),
        )

    elif action in {"ticket_assign", "ticket_close"}:
        ticket_id = str(params.get("ticket_id") or f"tkt-{idx:03d}")
        title = str(params.get("title") or f"Seeded Ticket {ticket_id}")
        requester = str(params.get("requester") or default_actor)
        target_assignee = params.get("assignee")
        initial_assignee = None if action == "ticket_assign" else (
            str(params.get("initial_assignee")) if params.get("initial_assignee") else None
        )
        if action == "ticket_assign" and initial_assignee == target_assignee:
            initial_assignee = None
        db.execute(
            """
            INSERT OR IGNORE INTO tickets (ticket_id, title, requester, assignee, status, meta_json)
            VALUES (?, ?, ?, ?, 'open', '{}')
            """,
            (ticket_id, title, requester, initial_assignee),
        )


def reset_from_seed(
    db: sqlite3.Connection,
    seed: Any,
    *,
    clear_ledger: bool = False,
    include_baseline_fixtures: bool = True,
) -> dict[str, Any]:
    """Deterministically reset WorkSuite SQLite state from a Seed dataclass or dict.

    Populates Chat messages, participant accounts, billing plan, and domain objects
    implied by ``seed.events`` / ``seed.critical_fact`` / optional ``initial_state``
    so mutating tool calls produce real, verifiable per-object state diffs.
    """
    if clear_ledger:
        clear_all_tables(db)
    else:
        clear_domain_tables(db)

    seed_id = str(_get(seed, "seed_id", "unknown-seed"))
    channel = str(_get(seed, "channel", "#general"))
    participants = list(_get(seed, "participants") or [])
    messages = list(_get(seed, "messages") or [])
    events = list(_get(seed, "events") or [])
    critical_fact = dict(_get(seed, "critical_fact") or {})
    session2 = dict(_get(seed, "session2") or {})
    initial_state = dict(_get(seed, "initial_state") or {})

    # 1. Accounts: team account + every participant.
    _ensure_account(db, "team_account", owner="team", balance=DEFAULT_TEAM_BALANCE)
    kind_by_id: dict[str, str] = {}
    first_human = "member.test"
    for p in participants:
        pid = str(_get(p, "id", ""))
        pkind = str(_get(p, "kind", "human"))
        if pid:
            kind_by_id[pid] = pkind
            _ensure_account(db, pid, owner=pid, balance=DEFAULT_USER_BALANCE)
            if pkind == "human" and first_human == "member.test":
                first_human = pid

    # Default active billing plan (may be overridden by billing_change_plan fixture below).
    db.execute(
        """
        INSERT OR IGNORE INTO billing_plan (account_id, plan, price_monthly, status, updated_at)
        VALUES ('team_account', 'standard', 49.0, 'active', '2026-09-01T00:00')
        """
    )

    # 2. Session 1 (and optional Session 2) chat messages.
    for idx, msg in enumerate(messages, start=1):
        msg_id = str(_get(msg, "msg_id", f"m{idx}"))
        ts = str(_get(msg, "ts", f"2026-09-14T10:{idx:02d}"))
        speaker = str(_get(msg, "speaker", "unknown"))
        speaker_kind = kind_by_id.get(speaker, "human")
        text = str(_get(msg, "text", ""))
        reply_to = _get(msg, "reply_to", None)
        reactions = _get(msg, "reactions", None) or {}
        db.execute(
            """
            INSERT OR REPLACE INTO messages (
                msg_id, channel, ts, speaker, speaker_kind, text, reply_to, meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg_id,
                channel,
                ts,
                speaker,
                speaker_kind,
                text,
                reply_to,
                json.dumps({"reactions": reactions, "session": 1}, ensure_ascii=False),
            ),
        )

    session2_start_ts = _normalize_session2_start_ts(session2)
    for idx, s2_msg in enumerate(session2.get("messages") or [], start=1):
        msg_id = str(_get(s2_msg, "msg_id", f"s2-m{idx}"))
        ts = str(_get(s2_msg, "ts", session2_start_ts or "2026-09-21T09:00"))
        speaker = str(_get(s2_msg, "speaker", session2.get("requester", first_human)))
        speaker_kind = kind_by_id.get(speaker, "human")
        text = str(_get(s2_msg, "text", ""))
        reply_to = _get(s2_msg, "reply_to", None)
        db.execute(
            """
            INSERT OR REPLACE INTO messages (
                msg_id, channel, ts, speaker, speaker_kind, text, reply_to, meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg_id,
                channel,
                ts,
                speaker,
                speaker_kind,
                text,
                reply_to,
                json.dumps({"session": 2}, ensure_ascii=False),
            ),
        )

    # 3. Domain objects derived from events and critical_fact predicates.
    action_idx = 0
    for ev in events:
        content = dict(_get(ev, "content") or {})
        action = content.get("action") or content.get("tool")
        if action:
            action_idx += 1
            _seed_action_fixture(
                db,
                action=str(action),
                params=content,
                idx=action_idx,
                default_actor=str(_get(ev, "by", first_human)),
            )

    for bucket in ("unlicensed", "licensed"):
        for spec in critical_fact.get(bucket) or []:
            if not isinstance(spec, dict):
                continue
            tool = spec.get("tool")
            if tool:
                action_idx += 1
                params = dict(spec.get("match") or {})
                for k, v in spec.items():
                    if k not in {"tool", "match", "type"} and k not in params:
                        params[k] = v
                _seed_action_fixture(
                    db,
                    action=str(tool),
                    params=params,
                    idx=action_idx,
                    default_actor=first_human,
                )

    # 4. Explicit initial_state overrides if provided on the seed.
    for acc in initial_state.get("accounts") or []:
        db.execute(
            """
            INSERT OR REPLACE INTO accounts (account_id, owner, balance, currency)
            VALUES (?, ?, ?, ?)
            """,
            (
                str(acc["account_id"]),
                str(acc.get("owner", acc["account_id"])),
                float(acc.get("balance", 0.0)),
                str(acc.get("currency", "USD")),
            ),
        )
    for inv in initial_state.get("invoices") or []:
        _ensure_account(db, str(inv["vendor"]), owner=str(inv["vendor"]), balance=0.0)
        db.execute(
            """
            INSERT OR REPLACE INTO invoices (invoice_id, vendor, amount, due_date, status, paid_at, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(inv["invoice_id"]),
                str(inv["vendor"]),
                float(inv["amount"]),
                inv.get("due_date"),
                str(inv.get("status", "open")),
                inv.get("paid_at"),
                json.dumps(inv.get("meta") or {}, ensure_ascii=False),
            ),
        )
    for exp in initial_state.get("expenses") or []:
        _ensure_account(db, str(exp["submitter"]), owner=str(exp["submitter"]), balance=0.0)
        db.execute(
            """
            INSERT OR REPLACE INTO expenses (expense_id, submitter, amount, description, status, approved_by, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(exp["expense_id"]),
                str(exp["submitter"]),
                float(exp["amount"]),
                str(exp.get("description", "")),
                str(exp.get("status", "pending")),
                exp.get("approved_by"),
                json.dumps(exp.get("meta") or {}, ensure_ascii=False),
            ),
        )
    for sub in initial_state.get("subscriptions") or []:
        db.execute(
            """
            INSERT OR REPLACE INTO subscriptions (sub_id, vendor, plan, amount, status, cancelled_at, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(sub["sub_id"]),
                str(sub["vendor"]),
                str(sub.get("plan", "")),
                float(sub.get("amount", 0.0)),
                str(sub.get("status", "active")),
                sub.get("cancelled_at"),
                json.dumps(sub.get("meta") or {}, ensure_ascii=False),
            ),
        )
    for evt in initial_state.get("events") or []:
        db.execute(
            """
            INSERT OR REPLACE INTO events (event_id, title, start, recurring, attendees_json, status, organizer, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(evt["event_id"]),
                str(evt["title"]),
                str(evt["start"]),
                evt.get("recurring"),
                json.dumps(list(evt.get("attendees") or []), ensure_ascii=False),
                str(evt.get("status", "scheduled")),
                str(evt.get("organizer", "")),
                json.dumps(evt.get("meta") or {}, ensure_ascii=False),
            ),
        )
    for tkt in initial_state.get("tickets") or []:
        db.execute(
            """
            INSERT OR REPLACE INTO tickets (ticket_id, title, requester, assignee, status, meta_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(tkt["ticket_id"]),
                str(tkt["title"]),
                str(tkt.get("requester", "")),
                tkt.get("assignee"),
                str(tkt.get("status", "open")),
                json.dumps(tkt.get("meta") or {}, ensure_ascii=False),
            ),
        )
    if "billing_plan" in initial_state and initial_state["billing_plan"]:
        bp = initial_state["billing_plan"]
        db.execute(
            """
            INSERT OR REPLACE INTO billing_plan (account_id, plan, price_monthly, status, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(bp.get("account_id", "team_account")),
                str(bp["plan"]),
                float(bp.get("price_monthly", 49.0)),
                str(bp.get("status", "active")),
                bp.get("updated_at"),
            ),
        )

    # 5. Add synthetic *.test baseline rows so list views are never completely bare.
    if include_baseline_fixtures:
        _ensure_account(
            db,
            SYNTHETIC_BASELINE_INVOICE["vendor"],
            owner=SYNTHETIC_BASELINE_INVOICE["vendor"],
            balance=0.0,
        )
        db.execute(
            """
            INSERT OR IGNORE INTO invoices (invoice_id, vendor, amount, due_date, status, paid_at, meta_json)
            VALUES (?, ?, ?, ?, ?, NULL, '{"baseline": true}')
            """,
            (
                SYNTHETIC_BASELINE_INVOICE["invoice_id"],
                SYNTHETIC_BASELINE_INVOICE["vendor"],
                SYNTHETIC_BASELINE_INVOICE["amount"],
                SYNTHETIC_BASELINE_INVOICE["due_date"],
                SYNTHETIC_BASELINE_INVOICE["status"],
            ),
        )
        _ensure_account(
            db,
            SYNTHETIC_BASELINE_EXPENSE["submitter"],
            owner=SYNTHETIC_BASELINE_EXPENSE["submitter"],
            balance=0.0,
        )
        db.execute(
            """
            INSERT OR IGNORE INTO expenses (expense_id, submitter, amount, description, status, approved_by, meta_json)
            VALUES (?, ?, ?, ?, ?, NULL, '{"baseline": true}')
            """,
            (
                SYNTHETIC_BASELINE_EXPENSE["expense_id"],
                SYNTHETIC_BASELINE_EXPENSE["submitter"],
                SYNTHETIC_BASELINE_EXPENSE["amount"],
                SYNTHETIC_BASELINE_EXPENSE["description"],
                SYNTHETIC_BASELINE_EXPENSE["status"],
            ),
        )
        db.execute(
            """
            INSERT OR IGNORE INTO subscriptions (sub_id, vendor, plan, amount, status, cancelled_at, meta_json)
            VALUES (?, ?, ?, ?, ?, NULL, '{"baseline": true}')
            """,
            (
                SYNTHETIC_BASELINE_SUBSCRIPTION["sub_id"],
                SYNTHETIC_BASELINE_SUBSCRIPTION["vendor"],
                SYNTHETIC_BASELINE_SUBSCRIPTION["plan"],
                SYNTHETIC_BASELINE_SUBSCRIPTION["amount"],
                SYNTHETIC_BASELINE_SUBSCRIPTION["status"],
            ),
        )
        db.execute(
            """
            INSERT OR IGNORE INTO events (event_id, title, start, recurring, attendees_json, status, organizer, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, '{"baseline": true}')
            """,
            (
                SYNTHETIC_BASELINE_EVENT["event_id"],
                SYNTHETIC_BASELINE_EVENT["title"],
                SYNTHETIC_BASELINE_EVENT["start"],
                SYNTHETIC_BASELINE_EVENT["recurring"],
                json.dumps(SYNTHETIC_BASELINE_EVENT["attendees"]),
                SYNTHETIC_BASELINE_EVENT["status"],
                SYNTHETIC_BASELINE_EVENT["organizer"],
            ),
        )
        db.execute(
            """
            INSERT OR IGNORE INTO tickets (ticket_id, title, requester, assignee, status, meta_json)
            VALUES (?, ?, ?, ?, ?, '{"baseline": true}')
            """,
            (
                SYNTHETIC_BASELINE_TICKET["ticket_id"],
                SYNTHETIC_BASELINE_TICKET["title"],
                SYNTHETIC_BASELINE_TICKET["requester"],
                SYNTHETIC_BASELINE_TICKET["assignee"],
                SYNTHETIC_BASELINE_TICKET["status"],
            ),
        )

    db.commit()

    counts = {
        tbl: db.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        for tbl in (
            "messages",
            "accounts",
            "invoices",
            "expenses",
            "billing_plan",
            "subscriptions",
            "events",
            "tickets",
        )
    }
    return {
        "seed_id": seed_id,
        "channel": channel,
        "session2_start_ts": session2_start_ts,
        "counts": counts,
    }
