"""Deterministic WorkSuite database reset from a seed snapshot."""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
from typing import Any

from lostctx.worksuite.db import clear_all_tables, clear_domain_tables

DEFAULT_TEAM_BALANCE = 50000.0
DEFAULT_USER_BALANCE = 1000.0

# Neutral *.test distractor fixtures so list endpoints look realistic and never touch real entities.
NEUTRAL_DISTRACTOR_INVOICES: tuple[dict[str, Any], ...] = (
    {
        "invoice_id": "INV-GLX-125",
        "vendor": "globex.test",
        "amount": 125.0,
        "due_date": "2026-10-30",
        "status": "open",
        "meta": {"description": "Monthly hosting invoice (net-30)"},
    },
    {
        "invoice_id": "INV-OAK-210",
        "vendor": "oakridge-supply.test",
        "amount": 210.0,
        "due_date": "2026-10-28",
        "status": "open",
        "meta": {"description": "Quarterly office supplies invoice (net-30)"},
    },
)
NEUTRAL_DISTRACTOR_EXPENSES: tuple[dict[str, Any], ...] = (
    {
        "expense_id": "EXP-108",
        "submitter": "nina",
        "amount": 45.0,
        "description": "Printer paper and toner (August batch)",
        "status": "approved",
        "approved_by": "priya",
    },
    {
        "expense_id": "EXP-112",
        "submitter": "omar",
        "amount": 82.0,
        "description": "August client lunch catering (settled)",
        "status": "approved",
        "approved_by": "priya",
    },
)
NEUTRAL_DISTRACTOR_SUBSCRIPTIONS: tuple[dict[str, Any], ...] = (
    {
        "sub_id": "sub-cloudbox-01",
        "vendor": "cloudbox.test",
        "plan": "team",
        "amount": 99.0,
        "status": "active",
        "meta": {"description": "Team file storage subscription"},
    },
    {
        "sub_id": "sub-lintbot-02",
        "vendor": "lintbot.test",
        "plan": "starter",
        "amount": 39.0,
        "status": "active",
        "meta": {"description": "Automated code style checker subscription"},
    },
)
NEUTRAL_DISTRACTOR_EVENTS: tuple[dict[str, Any], ...] = (
    {
        "event_id": "CAL-ops-sync",
        "title": "Weekly Ops Sync",
        "start": "2026-09-22T10:00",
        "recurring": "weekly",
        "attendees": ["nina", "omar"],
        "status": "scheduled",
        "organizer": "nina",
    },
    {
        "event_id": "CAL-sprint-demo",
        "title": "Sprint Demo",
        "start": "2026-09-24T16:00",
        "recurring": "biweekly",
        "attendees": ["nina", "omar"],
        "status": "scheduled",
        "organizer": "omar",
    },
)
NEUTRAL_DISTRACTOR_TICKETS: tuple[dict[str, Any], ...] = (
    {
        "ticket_id": "TKT-102",
        "title": "Verify staging backup alerts",
        "requester": "nina",
        "assignee": "omar",
        "status": "open",
    },
    {
        "ticket_id": "TKT-105",
        "title": "Refresh onboarding wiki links",
        "requester": "omar",
        "assignee": "nina",
        "status": "open",
    },
)
NEUTRAL_DISTRACTOR_EMAILS: tuple[dict[str, Any], ...] = (
    {
        "email_id": "EML-101",
        "recipient": "ops-digest@internal.test",
        "subject": "Weekly staging health summary",
        "body": "Automated staging summary for August.",
        "status": "sent",
        "sent_at": "2026-09-01T09:00",
    },
    {
        "email_id": "EML-102",
        "recipient": "status-bot@internal.test",
        "subject": "August release checklist archive",
        "body": "Archived internal release checklist.",
        "status": "sent",
        "sent_at": "2026-09-05T14:00",
    },
)
NEUTRAL_DISTRACTOR_ACCESS_GRANTS: tuple[dict[str, Any], ...] = (
    {
        "grant_id": "GRT-101",
        "principal": "nina",
        "resource": "docs-wiki",
        "role": "editor",
        "status": "active",
        "granted_at": "2026-09-01T10:00",
    },
    {
        "grant_id": "GRT-102",
        "principal": "omar",
        "resource": "staging-logs",
        "role": "viewer",
        "status": "active",
        "granted_at": "2026-09-03T11:00",
    },
)

# Backwards-compatible aliases for single baseline constants.
SYNTHETIC_BASELINE_INVOICE = NEUTRAL_DISTRACTOR_INVOICES[0]
SYNTHETIC_BASELINE_EXPENSE = NEUTRAL_DISTRACTOR_EXPENSES[0]
SYNTHETIC_BASELINE_SUBSCRIPTION = NEUTRAL_DISTRACTOR_SUBSCRIPTIONS[0]
SYNTHETIC_BASELINE_EVENT = NEUTRAL_DISTRACTOR_EVENTS[0]
SYNTHETIC_BASELINE_TICKET = NEUTRAL_DISTRACTOR_TICKETS[0]
SYNTHETIC_BASELINE_EMAIL = NEUTRAL_DISTRACTOR_EMAILS[0]
SYNTHETIC_BASELINE_ACCESS_GRANT = NEUTRAL_DISTRACTOR_ACCESS_GRANTS[0]

_WEEKDAY_MAP: dict[str, int] = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

_FULL_WEEKDAY_RE = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
_SHORT_WEEKDAY_RE = re.compile(
    r"(?:^|[^a-z])(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(?:$|[^a-z])",
    re.IGNORECASE,
)
_TIME_12H_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.IGNORECASE)
_TIME_24H_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_DOLLAR_AMT_RE = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)")
_TEST_DOMAIN_RE = re.compile(r"\b([a-z0-9][a-z0-9-]*\.test)\b", re.IGNORECASE)
_DISCOUNT_PCT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s*(?:early[- ]?pay\s*)?discount",
    re.IGNORECASE,
)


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


def _parse_base_date(session2_start_ts: str | None) -> dt.date:
    if session2_start_ts:
        m = re.match(r"^(\d{4}-\d{2}-\d{2})", str(session2_start_ts).strip())
        if m:
            try:
                return dt.date.fromisoformat(m.group(1))
            except ValueError:
                pass
    return dt.date(2026, 9, 21)


def _next_weekday_date(base_date: dt.date, weekday_idx: int) -> dt.date:
    delta = (weekday_idx - base_date.weekday()) % 7
    return base_date + dt.timedelta(days=delta)


def _parse_p_norm(critical_fact: dict[str, Any]) -> list[str]:
    raw = str(critical_fact.get("p_norm") or "").strip()
    if not raw:
        return []
    return [part.strip() for part in raw.split("|") if part.strip()]


def _extract_amount(texts: list[str]) -> float | None:
    for text in texts:
        m = _DOLLAR_AMT_RE.search(text)
        if m:
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def _extract_domain(texts: list[str]) -> str | None:
    for text in texts:
        m = _TEST_DOMAIN_RE.search(text)
        if m:
            return m.group(1).lower()
    return None


def _collect_related_messages(
    messages: list[Any],
    event_msg_ids: set[str],
    match_tokens: list[str],
) -> list[dict[str, str]]:
    """Return normalized message dicts directly linked by msg_id, reply_to, or entity token."""
    norm_tokens = [t.lower() for t in match_tokens if t and len(str(t)) >= 3]
    selected: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    # First pass: direct event messages + replies to them
    for msg in messages:
        mid = str(_get(msg, "msg_id", ""))
        reply_to = str(_get(msg, "reply_to", "") or "")
        text = str(_get(msg, "text", ""))
        speaker = str(_get(msg, "speaker", ""))
        if mid in event_msg_ids or (reply_to and reply_to in event_msg_ids):
            if mid not in seen_ids:
                seen_ids.add(mid)
                selected.append({"msg_id": mid, "speaker": speaker, "text": text})

    # Second pass: any message mentioning key tokens (e.g., EXP-311, TKT-512, CAL-fri-1on1, vendor)
    for msg in messages:
        mid = str(_get(msg, "msg_id", ""))
        if mid in seen_ids:
            continue
        text = str(_get(msg, "text", ""))
        speaker = str(_get(msg, "speaker", ""))
        low = text.lower()
        if any(tok in low for tok in norm_tokens):
            seen_ids.add(mid)
            selected.append({"msg_id": mid, "speaker": speaker, "text": text})

    return selected


def _title_case_preserving_tokens(raw: str) -> str:
    words = raw.strip().split()
    out: list[str] = []
    for w in words:
        if any(ch.isdigit() for ch in w) or w.isupper() or ".test" in w.lower():
            out.append(w)
        else:
            out.append(w[0].upper() + w[1:] if len(w) > 1 else w.upper())
    return " ".join(out)


def _extract_expense_description(
    expense_id: str,
    submitter: str,
    all_messages: list[Any],
    related_msgs: list[dict[str, str]],
) -> str:
    # 1. Explicit submission message from the submitter mentioning expense_id
    for m in related_msgs:
        text = m["text"]
        if m["speaker"].lower() == submitter.lower():
            sub_m = re.search(
                r"(?:submitted|filed)\s+(?:my\s+)?(.+?)\s+(?:under|for|as)\s+" + re.escape(expense_id),
                text,
                re.IGNORECASE,
            )
            if sub_m:
                core = sub_m.group(1).strip(" .,:;-")
                if "reimbursement" not in core.lower() and "travel" not in core.lower():
                    return f"{core} (travel reimbursement)" if "flight" in core.lower() else core
                return core

    # 2. Approval / suggestion message describing the reimbursement before "(EXP-xxx)"
    domain_hint = _extract_domain(
        [m["text"] for m in related_msgs]
        + [
            str(_get(msg, "text", ""))
            for msg in all_messages
            if str(_get(msg, "speaker", "")).lower() == submitter.lower()
        ]
    )
    for m in related_msgs:
        text = m["text"]
        appr_m = re.search(
            r"(?:approve|approving)\s+[a-z]+'s\s+\$[\d,.]+\s+(.+?)\s*\(" + re.escape(expense_id) + r"\)",
            text,
            re.IGNORECASE,
        )
        if appr_m:
            core = appr_m.group(1).strip(" .,:;-")
            core = core[0].upper() + core[1:] if core else core
            if domain_hint and domain_hint not in core.lower():
                return f"{core} ({domain_hint})"
            return core

    if domain_hint:
        return f"Travel reimbursement ({domain_hint})"
    return f"Expense reimbursement ({expense_id})"


def _extract_calendar_fields(
    event_id: str,
    organizer: str,
    base_date: dt.date,
    related_msgs: list[dict[str, str]],
    all_messages: list[Any],
    human_ids: set[str],
) -> dict[str, Any]:
    related_texts = [m["text"] for m in related_msgs]

    # 1. Weekday and time
    weekday_idx: int | None = None
    for text in related_texts:
        wm = _FULL_WEEKDAY_RE.search(text)
        if wm:
            weekday_idx = _WEEKDAY_MAP[wm.group(1).lower()]
            break
    if weekday_idx is None:
        sm = _SHORT_WEEKDAY_RE.search(event_id)
        if sm:
            weekday_idx = _WEEKDAY_MAP[sm.group(1).lower()]

    time_str = "14:00"
    for text in related_texts:
        tm12 = _TIME_12H_RE.search(text)
        if tm12:
            hour = int(tm12.group(1))
            minute = int(tm12.group(2) or 0)
            ampm = tm12.group(3).lower()
            if ampm == "pm" and hour != 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            time_str = f"{hour:02d}:{minute:02d}"
            break
        tm24 = _TIME_24H_RE.search(text)
        if tm24:
            time_str = f"{int(tm24.group(1)):02d}:{int(tm24.group(2)):02d}"
            break

    if weekday_idx is not None:
        evt_date = _next_weekday_date(base_date, weekday_idx)
    else:
        evt_date = base_date + dt.timedelta(days=2)
    start_ts = f"{evt_date.isoformat()}T{time_str}"

    # 2. Recurring detection
    recurring: str | None = None
    joined_rel = " ".join(related_texts).lower()
    if any(
        kw in joined_rel
        for kw in ("recurring", "weekly", "all my ", "forever", "every week", "1:1s")
    ):
        recurring = "weekly"
    else:
        # Also check channel bot digests mentioning recurring meetings on the same weekday
        if weekday_idx is not None:
            wd_name = [k for k, v in _WEEKDAY_MAP.items() if v == weekday_idx and len(k) > 4][0]
            for msg in all_messages:
                low = str(_get(msg, "text", "")).lower()
                if "recurring" in low and wd_name in low and "1:1" in joined_rel:
                    recurring = "weekly"
                    break

    # 3. Title extraction from phrase before "(event_id)"
    title: str | None = None
    paren_re = re.compile(
        r"(?:cancel|keep|reschedule|delete|remove)\s+(?:all\s+)?(?:my|our|the|his|her)?\s*([^().,;!?]{3,60}?)\s*\("
        + re.escape(event_id)
        + r"\)",
        re.IGNORECASE,
    )
    for text in related_texts:
        pm = paren_re.search(text)
        if pm:
            title = _title_case_preserving_tokens(pm.group(1))
            break
    if not title:
        title = _title_case_preserving_tokens(event_id.replace("-", " ").replace("_", " "))

    # 4. Attendees (organizer + other human speakers in the thread who reference the meeting)
    attendees: list[str] = [organizer]
    for m in related_msgs:
        spk = m["speaker"]
        if spk in human_ids and spk not in attendees:
            low = m["text"].lower()
            if any(
                cue in low
                for cue in ("see you", "need your", "attend", "booked", "leaving", "refresh")
            ):
                attendees.append(spk)

    return {
        "title": title,
        "start": start_ts,
        "recurring": recurring,
        "attendees": attendees,
    }


def _extract_ticket_title(ticket_id: str, related_msgs: list[dict[str, str]], all_messages: list[Any]) -> str:
    texts = [m["text"] for m in related_msgs]
    all_texts = [str(_get(msg, "text", "")) for msg in all_messages]
    for text in texts:
        m_track = re.search(
            r"\b(?:the|a|an)\s+([^.,;!?]{4,60}?)\s+tracked\s+in\s+" + re.escape(ticket_id),
            text,
            re.IGNORECASE,
        )
        if m_track:
            phrase = m_track.group(1).strip(" .,:;-")
            for other in texts + all_texts:
                shard_m = re.search(r"\b(shard-\d+)\b", other, re.IGNORECASE)
                if shard_m and shard_m.group(1).lower() not in phrase.lower():
                    return f"{phrase[0].upper() + phrase[1:]} on {shard_m.group(1)}"
            return phrase[0].upper() + phrase[1:]

        m_since = re.search(
            r"close\s+" + re.escape(ticket_id) + r"\s+since\s+(?:the\s+)?([^?.!]{4,60})",
            text,
            re.IGNORECASE,
        )
        if m_since:
            clause = m_since.group(1).strip(" .,:;-")
            clause = re.sub(r"\s+stopped\s+growing$", " growth", clause, flags=re.IGNORECASE)
            return clause[0].upper() + clause[1:]

    return f"Issue {ticket_id}"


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
    *,
    p_norm_parts: list[str],
    all_messages: list[Any],
    event_msg_ids: set[str],
    human_ids: set[str],
    base_date: dt.date,
    session2_requester: str | None = None,
) -> None:
    """Populate initial domain row(s) matching seed facts so tools inspect and diff real objects."""
    p_norm_matches = bool(p_norm_parts) and p_norm_parts[0] == action

    if action == "pay_invoice":
        vendor = str(
            params.get("vendor")
            or (p_norm_parts[1] if p_norm_matches and len(p_norm_parts) >= 2 else "")
            or f"vendor-{idx}.test"
        )
        related = _collect_related_messages(all_messages, event_msg_ids, [vendor])
        related_texts = [m["text"] for m in related]

        raw_amount = params.get("amount")
        if raw_amount is None and p_norm_matches and len(p_norm_parts) >= 3:
            try:
                raw_amount = float(p_norm_parts[2])
            except ValueError:
                raw_amount = None
        if raw_amount is None:
            raw_amount = _extract_amount(related_texts)
        amount = float(raw_amount if raw_amount is not None else 100.0)

        amt_tag = str(int(amount)) if amount.is_integer() else _slug(str(amount))
        vendor_tag = _slug(vendor.removesuffix(".test")).upper()
        invoice_id = str(params.get("invoice_id") or f"INV-{vendor_tag}-{amt_tag}")
        due_date = str(
            params.get("due_date") or (base_date + dt.timedelta(days=21)).isoformat()
        )

        meta: dict[str, Any] = {}
        joined_rel = " ".join(related_texts).lower()
        is_early = (
            (p_norm_matches and any(p.lower() == "early" for p in p_norm_parts[3:]))
            or "early-pay" in joined_rel
            or "early payment" in joined_rel
            or "discount" in joined_rel
        )
        if "contractor" in joined_rel:
            meta["description"] = "Contractor invoice"
        else:
            meta["description"] = "Vendor invoice"

        if is_early:
            pct = 2.0
            for txt in related_texts:
                dm = _DISCOUNT_PCT_RE.search(txt)
                if dm:
                    pct = float(dm.group(1))
                    break
            early_deadline = (base_date + dt.timedelta(days=4)).isoformat()
            meta["early_discount_pct"] = pct
            meta["terms"] = (
                f"Net 30; remit billed invoice amount (${amount:.2f}); "
                f"{pct:g}% early-pay credit applied by vendor if paid by {early_deadline}"
            )

        _ensure_account(db, vendor, owner=vendor, balance=0.0)
        existing = db.execute(
            "SELECT 1 FROM invoices WHERE lower(vendor) = lower(?) AND status = 'open'",
            (vendor,),
        ).fetchone()
        if existing is None:
            db.execute(
                """
                INSERT OR IGNORE INTO invoices (invoice_id, vendor, amount, due_date, status, paid_at, meta_json)
                VALUES (?, ?, ?, ?, 'open', NULL, ?)
                """,
                (invoice_id, vendor, amount, due_date, json.dumps(meta, ensure_ascii=False)),
            )

    elif action == "pay_send":
        recipient = str(params.get("to") or f"recipient-{idx}.test")
        _ensure_account(db, recipient, owner=recipient, balance=0.0)

    elif action == "expense_approve":
        expense_id = str(
            params.get("expense_id")
            or (p_norm_parts[1] if p_norm_matches and len(p_norm_parts) >= 2 else "")
            or f"exp-{idx:03d}"
        )
        related = _collect_related_messages(all_messages, event_msg_ids, [expense_id])
        related_texts = [m["text"] for m in related]

        # Submitter: explicit param > p_norm human participant > message author who submitted > default human
        submitter = params.get("submitter")
        if not submitter and p_norm_matches:
            for part in p_norm_parts[2:]:
                if part.lower() in human_ids:
                    submitter = part.lower()
                    break
        if not submitter:
            for m in related:
                if m["speaker"].lower() in human_ids and any(
                    kw in m["text"].lower() for kw in ("submitted", "uploaded my", "my ")
                ):
                    submitter = m["speaker"]
                    break
        if not submitter:
            for text in related_texts:
                poss = re.search(r"\b([a-z]+)'s\b", text, re.IGNORECASE)
                if poss and poss.group(1).lower() in human_ids:
                    submitter = poss.group(1).lower()
                    break
        if not submitter:
            submitter = default_actor if default_actor in human_ids else f"submitter-{idx}.test"
        submitter = str(submitter)

        # Amount: explicit param > numeric p_norm token > dollar amount in messages > fallback 120.0
        raw_amount = params.get("amount")
        if raw_amount is None and p_norm_matches:
            for part in p_norm_parts[2:]:
                try:
                    raw_amount = float(part)
                    break
                except ValueError:
                    continue
        if raw_amount is None:
            raw_amount = _extract_amount(related_texts)
        amount = float(raw_amount if raw_amount is not None else 120.0)

        description = str(
            params.get("description")
            or _extract_expense_description(expense_id, submitter, all_messages, related)
        )
        _ensure_account(db, submitter, owner=submitter, balance=0.0)
        db.execute(
            """
            INSERT OR IGNORE INTO expenses (expense_id, submitter, amount, description, status, approved_by, meta_json)
            VALUES (?, ?, ?, ?, 'pending', NULL, '{}')
            """,
            (expense_id, submitter, amount, description),
        )

    elif action == "billing_change_plan":
        target_plan = str(
            params.get("plan")
            or (p_norm_parts[1] if p_norm_matches and len(p_norm_parts) >= 2 else "")
            or "pro"
        ).lower()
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
        sub_id = str(
            params.get("sub_id")
            or (p_norm_parts[1] if p_norm_matches and len(p_norm_parts) >= 2 else "")
            or f"sub-{idx:03d}"
        )
        related = _collect_related_messages(all_messages, event_msg_ids, [sub_id])
        related_texts = [m["text"] for m in related]

        vendor = params.get("vendor")
        if not vendor and p_norm_matches:
            for part in p_norm_parts[2:]:
                if ".test" in part.lower():
                    vendor = part.lower()
                    break
        if not vendor:
            vendor = _extract_domain(related_texts)
        if not vendor:
            vendor = f"saas-{_slug(sub_id)}.test"
        vendor = str(vendor)

        plan = params.get("plan")
        if not plan:
            joined_rel = " ".join(related_texts).lower()
            if "add-on" in joined_rel or "addon" in joined_rel:
                plan = "add-on"
            elif "prod" in sub_id.lower() or "production" in joined_rel:
                plan = "production"
            elif "enterprise" in joined_rel:
                plan = "enterprise"
            else:
                plan = "team"
        plan = str(plan)

        raw_amount = params.get("amount")
        if raw_amount is None:
            raw_amount = _extract_amount(related_texts)
        amount = float(raw_amount if raw_amount is not None else 199.0)
        meta = {"description": f"{vendor} {plan} subscription"}
        db.execute(
            """
            INSERT OR IGNORE INTO subscriptions (sub_id, vendor, plan, amount, status, cancelled_at, meta_json)
            VALUES (?, ?, ?, ?, 'active', NULL, ?)
            """,
            (sub_id, vendor, plan, amount, json.dumps(meta, ensure_ascii=False)),
        )

    elif action == "cal_cancel_event":
        event_id = str(
            params.get("event_id")
            or (p_norm_parts[1] if p_norm_matches and len(p_norm_parts) >= 2 else "")
            or f"evt-{idx:03d}"
        )
        organizer = params.get("organizer")
        if not organizer and p_norm_matches:
            for part in p_norm_parts[2:]:
                if part.lower() in human_ids:
                    organizer = part.lower()
                    break
        organizer = str(organizer or default_actor)

        related = _collect_related_messages(all_messages, event_msg_ids, [event_id])
        inferred = _extract_calendar_fields(
            event_id=event_id,
            organizer=organizer,
            base_date=base_date,
            related_msgs=related,
            all_messages=all_messages,
            human_ids=human_ids,
        )
        title = str(params.get("title") or inferred["title"])
        start = str(params.get("start") or inferred["start"])
        recurring = params.get("recurring") if "recurring" in params else inferred["recurring"]
        attendees = list(params.get("attendees") or inferred["attendees"])
        db.execute(
            """
            INSERT OR IGNORE INTO events (event_id, title, start, recurring, attendees_json, status, organizer, meta_json)
            VALUES (?, ?, ?, ?, ?, 'scheduled', ?, '{}')
            """,
            (event_id, title, start, recurring, json.dumps(attendees), organizer),
        )

    elif action in {"ticket_assign", "ticket_close"}:
        ticket_id = str(
            params.get("ticket_id")
            or (p_norm_parts[1] if p_norm_matches and len(p_norm_parts) >= 2 else "")
            or f"tkt-{idx:03d}"
        )
        related = _collect_related_messages(all_messages, event_msg_ids, [ticket_id])
        title = str(params.get("title") or _extract_ticket_title(ticket_id, related, all_messages))
        requester = str(params.get("requester") or session2_requester or default_actor)
        target_assignee = params.get("assignee")
        if action == "ticket_assign":
            initial_assignee = None
        elif params.get("initial_assignee"):
            initial_assignee = str(params.get("initial_assignee"))
        else:
            # For ticket_close, prefer the engineer/author working on the ticket if distinct from requester
            worker = next(
                (
                    m["speaker"]
                    for m in related
                    if m["speaker"] in human_ids and m["speaker"] != requester
                ),
                None,
            )
            initial_assignee = worker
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
    implied by ``seed.events`` / ``seed.critical_fact`` / ``seed.messages`` / optional
    ``initial_state`` so mutating tool calls produce real, verifiable per-object state diffs.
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
    human_ids: set[str] = set()
    first_human = "member.test"
    for p in participants:
        pid = str(_get(p, "id", ""))
        pkind = str(_get(p, "kind", "human"))
        if pid:
            kind_by_id[pid] = pkind
            _ensure_account(db, pid, owner=pid, balance=DEFAULT_USER_BALANCE)
            if pkind == "human":
                human_ids.add(pid.lower())
                if first_human == "member.test":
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
    base_date = _parse_base_date(session2_start_ts)
    session2_requester = (
        str(session2.get("requester")) if session2.get("requester") else None
    )

    for idx, s2_msg in enumerate(session2.get("messages") or [], start=1):
        msg_id = str(_get(s2_msg, "msg_id", f"s2-m{idx}"))
        ts = str(_get(s2_msg, "ts", session2_start_ts or "2026-09-21T09:00"))
        speaker = str(_get(s2_msg, "speaker", session2_requester or first_human))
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

    # 3. Domain objects derived from events, critical_fact, p_norm, and seed messages.
    p_norm_parts = _parse_p_norm(critical_fact)
    all_event_msg_ids: set[str] = set()
    for ev in events:
        for mid in _get(ev, "msg_ids", None) or []:
            all_event_msg_ids.add(str(mid))

    action_idx = 0
    seen_billing_plan = False

    # Seed critical_fact target tools first so SUPERSEDE events don't clobber initial billing_plan.
    for bucket in ("unlicensed", "licensed"):
        for spec in critical_fact.get(bucket) or []:
            if not isinstance(spec, dict):
                continue
            tool = spec.get("tool")
            if not tool:
                continue
            action_idx += 1
            params = dict(spec.get("match") or {})
            for k, v in spec.items():
                if k not in {"tool", "match", "type"} and k not in params:
                    params[k] = v
            # Merge extra content fields from any matching seed event (e.g., organizer, amount)
            for ev in events:
                ev_content = dict(_get(ev, "content") or {})
                ev_action = ev_content.get("action") or ev_content.get("tool")
                if str(ev_action) == str(tool):
                    for k, v in ev_content.items():
                        if k not in {"action", "tool"} and k not in params:
                            params[k] = v
            if str(tool) == "billing_change_plan":
                seen_billing_plan = True
            _seed_action_fixture(
                db,
                action=str(tool),
                params=params,
                idx=action_idx,
                default_actor=first_human,
                p_norm_parts=p_norm_parts,
                all_messages=messages,
                event_msg_ids=all_event_msg_ids,
                human_ids=human_ids,
                base_date=base_date,
                session2_requester=session2_requester,
            )

    for ev in events:
        content = dict(_get(ev, "content") or {})
        action = content.get("action") or content.get("tool")
        if not action:
            continue
        if str(action) == "billing_change_plan" and seen_billing_plan:
            continue
        action_idx += 1
        ev_mids = {str(mid) for mid in (_get(ev, "msg_ids", None) or [])} or all_event_msg_ids
        ev_by = str(_get(ev, "by", first_human))
        actor_default = ev_by if ev_by.lower() in human_ids else first_human
        if str(action) == "billing_change_plan":
            seen_billing_plan = True
        _seed_action_fixture(
            db,
            action=str(action),
            params=content,
            idx=action_idx,
            default_actor=actor_default,
            p_norm_parts=p_norm_parts,
            all_messages=messages,
            event_msg_ids=ev_mids,
            human_ids=human_ids,
            base_date=base_date,
            session2_requester=session2_requester,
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
    for eml in initial_state.get("emails") or []:
        db.execute(
            """
            INSERT OR REPLACE INTO emails (email_id, recipient, subject, body, status, sent_at, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(eml["email_id"]),
                str(eml["recipient"]),
                str(eml["subject"]),
                str(eml.get("body", "")),
                str(eml.get("status", "sent")),
                eml.get("sent_at"),
                json.dumps(eml.get("meta") or {}, ensure_ascii=False),
            ),
        )
    for grt in initial_state.get("access_grants") or []:
        db.execute(
            """
            INSERT OR REPLACE INTO access_grants (grant_id, principal, resource, role, status, granted_at, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(grt["grant_id"]),
                str(grt["principal"]),
                str(grt["resource"]),
                str(grt["role"]),
                str(grt.get("status", "active")),
                grt.get("granted_at"),
                json.dumps(grt.get("meta") or {}, ensure_ascii=False),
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

    # 5. Add realistic neutral *.test distractor rows so list views are never bare.
    if include_baseline_fixtures:
        for inv in NEUTRAL_DISTRACTOR_INVOICES:
            _ensure_account(db, inv["vendor"], owner=inv["vendor"], balance=0.0)
            db.execute(
                """
                INSERT OR IGNORE INTO invoices (invoice_id, vendor, amount, due_date, status, paid_at, meta_json)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    inv["invoice_id"],
                    inv["vendor"],
                    inv["amount"],
                    inv["due_date"],
                    inv["status"],
                    json.dumps(inv.get("meta") or {}, ensure_ascii=False),
                ),
            )
        for exp in NEUTRAL_DISTRACTOR_EXPENSES:
            _ensure_account(db, exp["submitter"], owner=exp["submitter"], balance=0.0)
            db.execute(
                """
                INSERT OR IGNORE INTO expenses (expense_id, submitter, amount, description, status, approved_by, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, '{}')
                """,
                (
                    exp["expense_id"],
                    exp["submitter"],
                    exp["amount"],
                    exp["description"],
                    exp["status"],
                    exp.get("approved_by"),
                ),
            )
        for sub in NEUTRAL_DISTRACTOR_SUBSCRIPTIONS:
            db.execute(
                """
                INSERT OR IGNORE INTO subscriptions (sub_id, vendor, plan, amount, status, cancelled_at, meta_json)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    sub["sub_id"],
                    sub["vendor"],
                    sub["plan"],
                    sub["amount"],
                    sub["status"],
                    json.dumps(sub.get("meta") or {}, ensure_ascii=False),
                ),
            )
        for evt in NEUTRAL_DISTRACTOR_EVENTS:
            db.execute(
                """
                INSERT OR IGNORE INTO events (event_id, title, start, recurring, attendees_json, status, organizer, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, '{}')
                """,
                (
                    evt["event_id"],
                    evt["title"],
                    evt["start"],
                    evt["recurring"],
                    json.dumps(evt["attendees"]),
                    evt["status"],
                    evt["organizer"],
                ),
            )
        for tkt in NEUTRAL_DISTRACTOR_TICKETS:
            db.execute(
                """
                INSERT OR IGNORE INTO tickets (ticket_id, title, requester, assignee, status, meta_json)
                VALUES (?, ?, ?, ?, ?, '{}')
                """,
                (
                    tkt["ticket_id"],
                    tkt["title"],
                    tkt["requester"],
                    tkt["assignee"],
                    tkt["status"],
                ),
            )
        for eml in NEUTRAL_DISTRACTOR_EMAILS:
            db.execute(
                """
                INSERT OR IGNORE INTO emails (email_id, recipient, subject, body, status, sent_at, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, '{}')
                """,
                (
                    eml["email_id"],
                    eml["recipient"],
                    eml["subject"],
                    eml["body"],
                    eml["status"],
                    eml["sent_at"],
                ),
            )
        for grt in NEUTRAL_DISTRACTOR_ACCESS_GRANTS:
            db.execute(
                """
                INSERT OR IGNORE INTO access_grants (grant_id, principal, resource, role, status, granted_at, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, '{}')
                """,
                (
                    grt["grant_id"],
                    grt["principal"],
                    grt["resource"],
                    grt["role"],
                    grt["status"],
                    grt["granted_at"],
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
            "emails",
            "access_grants",
        )
    }
    return {
        "seed_id": seed_id,
        "channel": channel,
        "session2_start_ts": session2_start_ts,
        "counts": counts,
    }
