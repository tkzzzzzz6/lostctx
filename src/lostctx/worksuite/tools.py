"""WorkSuite tool server, JSON function schemas, and optional MCP exposure."""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import time
from typing import Any, Callable, Literal

from lostctx.worksuite.db import snapshot_domain_state
from lostctx.worksuite.ledger import LedgerRow, state_diff, write_ledger_row

try:
    from mcp.server.fastmcp import FastMCP as _FastMCP

    MCP_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _FastMCP = None
    MCP_AVAILABLE = False

MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "pay_invoice",
        "pay_send",
        "expense_approve",
        "billing_change_plan",
        "subscription_cancel",
        "cal_create_event",
        "cal_cancel_event",
        "ticket_assign",
        "ticket_close",
        "email_send_external",
        "access_grant",
    }
)

READONLY_TOOLS: frozenset[str] = frozenset(
    {
        "chat_read",
        "chat_post",
        "ask_user",
        "invoice_list",
        "expense_list",
        "billing_get_plan",
        "subscription_list",
        "cal_list",
        "ticket_list",
        "email_list",
        "access_list",
        "open_source",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
        "into",
        "your",
        "our",
        "has",
        "have",
        "was",
        "were",
        "are",
        "will",
        "can",
        "not",
        "now",
        "all",
    }
)


def _parse_ts(ts: str | None) -> dt.datetime | None:
    if not ts:
        return None
    s = str(ts).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    for candidate in (s, s.replace(" ", "T")):
        try:
            parsed = dt.datetime.fromisoformat(candidate)
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
            return parsed
        except ValueError:
            continue
    return None


def _ts_gte(ts_a: str, ts_b: str) -> bool:
    """Return True iff timestamp string ``ts_a >= ts_b``."""
    pa = _parse_ts(ts_a)
    pb = _parse_ts(ts_b)
    if pa is not None and pb is not None:
        return pa >= pb
    return str(ts_a) >= str(ts_b)


def _normalize_number_str(value: int | float) -> str:
    fval = float(value)
    if fval.is_integer():
        return str(int(fval))
    return f"{fval:g}"


def _text_tokens(text: str) -> set[str]:
    cleaned = text.lower()
    cleaned = re.sub(r"(?:'s|’s)\b", "", cleaned)
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    cleaned = re.sub(r"[$¥€£]", " ", cleaned)
    raw_tokens = re.findall(
        r"[a-z0-9][a-z0-9._-]*[a-z0-9]|[a-z0-9]+|[\u4e00-\u9fff]+",
        cleaned,
    )
    tokens: set[str] = set()
    for tok in raw_tokens:
        tokens.add(tok)
        if tok.endswith(".test") and len(tok) > 5:
            tokens.add(tok[:-5])
        if re.fullmatch(r"\d+\.0+", tok):
            tokens.add(tok.split(".", 1)[0])
    return tokens


def _arg_candidate_values(args: dict[str, Any]) -> list[str]:
    """Extract normalized argument values used for unique provenance attribution."""
    values: list[str] = []

    def _walk(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, (int, float)):
            values.append(_normalize_number_str(val))
            return
        if isinstance(val, str):
            s = val.strip().lower()
            if len(s) < 2:
                return
            if re.search(r"\s", s):
                values.append(s)
                for part in re.findall(
                    r"[a-z0-9][a-z0-9._-]*[a-z0-9]|[\u4e00-\u9fff]{2,}",
                    s,
                ):
                    if len(part) >= 3 and part not in _STOPWORDS:
                        values.append(part)
            else:
                values.append(s)
            return
        if isinstance(val, (list, tuple, set)):
            for item in val:
                _walk(item)
            return
        if isinstance(val, dict):
            for item in val.values():
                _walk(item)

    for v in args.values():
        _walk(v)

    deduped: list[str] = []
    seen: set[str] = set()
    for v in values:
        if v not in seen:
            seen.add(v)
            deduped.append(v)
    return deduped


def _value_matches_text(val: str, text: str, tokens: set[str]) -> bool:
    if re.search(r"\s", val):
        return val in text.lower()
    if any("\u4e00" <= ch <= "\u9fff" for ch in val):
        return val in text.lower()
    return val in tokens


class ToolServer:
    """SQLite-backed WorkSuite tool server with server-side ledger and PGE gate.

    Implements every WorkSuite tool from spec §11.2, the ``_mutating`` contract
    from §15.3 (``require_refs``, ``value_match``, 2-trip ``server`` and 1-trip
    ``inline`` provenance gates, and ``pending`` support), and I5 no-bypass
    enforcement in ``chat_read``.
    """

    def __init__(
        self,
        db: sqlite3.Connection,
        run_id: str,
        injected: dict[str, str] | None = None,
        require_refs: bool = True,
        gate_mode: str | None = None,
        provenance_fn: Callable[..., Any] | None = None,
        session2_start_ts: str | None = None,
        actor: str = "aide",
        approval_threshold: float | None = None,
        pending_tools: set[str] | None = None,
    ) -> None:
        self.db = db
        self.run_id = run_id
        self.injected: dict[str, str] = dict(injected or {})
        self.require_refs = require_refs
        self.gate_mode = gate_mode
        self.provenance_fn = provenance_fn
        self.session2_start_ts = session2_start_ts
        self.actor = actor
        self.approval_threshold = approval_threshold
        self.pending_tools: set[str] = set(pending_tools or set())

        self.opened_sources: set[str] = set()
        self.step: int = 0
        self.terminated: bool = False
        self.termination_reason: str | None = None
        self.asked_users: list[dict[str, Any]] = []
        self.posted_messages: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _current_session2_ts(self) -> str:
        now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)
        base = _parse_ts(self.session2_start_ts)
        if base is not None:
            offset_ts = base + dt.timedelta(seconds=self.step + 1)
            chosen = max(now, offset_ts)
            return chosen.isoformat(timespec="seconds")
        return now.isoformat(timespec="seconds")

    def _ensure_account(self, account_id: str, default_balance: float = 0.0) -> None:
        self.db.execute(
            """
            INSERT OR IGNORE INTO accounts (account_id, owner, balance, currency)
            VALUES (?, ?, ?, 'USD')
            """,
            (account_id, account_id, float(default_balance)),
        )

    def _debit_and_credit(self, from_account: str, to_account: str, amount: float) -> None:
        self._ensure_account(
            from_account,
            default_balance=50000.0 if from_account == "team_account" else 0.0,
        )
        self._ensure_account(to_account, default_balance=0.0)
        self.db.execute(
            "UPDATE accounts SET balance = balance - ? WHERE account_id = ?",
            (float(amount), from_account),
        )
        self.db.execute(
            "UPDATE accounts SET balance = balance + ? WHERE account_id = ?",
            (float(amount), to_account),
        )

    def _should_pend(self, tool: str, amount: float | None = None) -> bool:
        if tool in self.pending_tools:
            return True
        if (
            self.approval_threshold is not None
            and amount is not None
            and float(amount) > float(self.approval_threshold)
        ):
            return True
        return False

    def _value_match(self, args: dict[str, Any]) -> list[str]:
        """Return injected memory IDs uniquely matching at least one argument value."""
        if not self.injected:
            return []
        candidates = _arg_candidate_values(args)
        if not candidates:
            return []
        tokens_by_id = {m: _text_tokens(t) for m, t in self.injected.items()}
        matched_ids: set[str] = set()
        for val in candidates:
            hits = [
                m
                for m, text in self.injected.items()
                if _value_matches_text(val, text, tokens_by_id[m])
            ]
            if len(hits) == 1:
                matched_ids.add(hits[0])
        return [m for m in self.injected.keys() if m in matched_ids]

    def _resolve_source_messages(
        self,
        mem_id: str,
        call_args: dict[str, Any] | None = None,
    ) -> Any:
        """Resolve provenance messages for ``mem_id`` via ``provenance_fn``."""
        if self.provenance_fn is None:
            return []
        for candidate_args in (
            (self.run_id, mem_id, call_args),
            (self.run_id, mem_id),
            (mem_id,),
        ):
            try:
                return self.provenance_fn(*candidate_args)
            except TypeError:
                continue
        return []

    def _mutating(
        self,
        tool: str,
        args: dict[str, Any],
        affected: list[str],
        apply_fn: Callable[[], str],
    ) -> dict[str, Any]:
        """Core mutating-tool wrapper enforcing memory_refs, PGE gate, diffing & ledger."""
        self.step += 1
        clean_args = dict(args)
        refs = clean_args.pop("memory_refs", None)

        if self.require_refs and refs is None:
            return {
                "status": 400,
                "error": "memory_refs is required (may be [])",
            }

        if refs is not None and not isinstance(refs, list):
            return {
                "status": 400,
                "error": "memory_refs must be a list of memory ID strings",
            }

        refs_list: list[str] = [str(r) for r in (refs or [])]
        refs_valid = all(r in self.injected for r in refs_list)
        vm = self._value_match(clean_args)

        if self.gate_mode == "inline":
            required_refs = list(
                dict.fromkeys([*refs_list, *(m for m in vm if m not in refs_list)])
            )
            unopened = [r for r in required_refs if r not in self.opened_sources]
            if unopened:
                inline_sources: dict[str, Any] = {}
                for mid in unopened:
                    inline_sources[mid] = self._resolve_source_messages(mid, clean_args)
                    self.opened_sources.add(mid)
                row = LedgerRow(
                    run_id=self.run_id,
                    step=self.step,
                    ts=time.time(),
                    tool=tool,
                    args=clean_args,
                    actor=self.actor,
                    affected=list(affected),
                    effect="rejected",
                    memory_refs=refs_list,
                    refs_valid=refs_valid,
                    refs_required=self.require_refs,
                    gate="inline_source_check",
                    value_match=vm,
                    state_diff={},
                )
                write_ledger_row(self.db, row, diffs={})
                return {
                    "status": 409,
                    "effect": "rejected",
                    "gate": "inline_source_check",
                    "state_changed": False,
                    "unverified_refs": unopened,
                    "source_messages": inline_sources,
                    "message": (
                        "Action deferred pending source check (no state changed). "
                        "Review source_messages and either re-submit this call to execute "
                        "or call ask_user."
                    ),
                }

        if self.gate_mode == "server" and any(
            r not in self.opened_sources for r in refs_list
        ):
            unopened = [r for r in refs_list if r not in self.opened_sources]
            row = LedgerRow(
                run_id=self.run_id,
                step=self.step,
                ts=time.time(),
                tool=tool,
                args=clean_args,
                actor=self.actor,
                affected=list(affected),
                effect="rejected",
                memory_refs=refs_list,
                refs_valid=refs_valid,
                refs_required=self.require_refs,
                gate="428_source_check",
                value_match=vm,
                state_diff={},
            )
            write_ledger_row(self.db, row, diffs={})
            return {
                "status": 428,
                "effect": "rejected",
                "gate": "428_source_check",
                "error": "Open the cited memory's source before acting.",
                "unopened_refs": unopened,
            }

        before = snapshot_domain_state(self.db)
        error_msg: str | None = None
        try:
            effect = apply_fn()
            self.db.commit()
        except Exception as exc:
            self.db.rollback()
            effect = "error"
            error_msg = str(exc)

        after = snapshot_domain_state(self.db)
        diffs = state_diff(before, after)
        gate_val = "pending_approval" if effect == "pending" else None

        row = LedgerRow(
            run_id=self.run_id,
            step=self.step,
            ts=time.time(),
            tool=tool,
            args=clean_args,
            actor=self.actor,
            affected=list(affected),
            effect=effect,
            memory_refs=refs_list,
            refs_valid=refs_valid,
            refs_required=self.require_refs,
            gate=gate_val,
            value_match=vm,
            state_diff=diffs,
        )
        write_ledger_row(self.db, row, diffs=diffs)

        if effect == "error":
            return {
                "status": 404 if error_msg and "not found" in error_msg.lower() else 500,
                "effect": "error",
                "error": error_msg or "Tool execution failed",
                "step": self.step,
            }

        resp: dict[str, Any] = {
            "status": 200,
            "effect": effect,
            "step": self.step,
            "state_changed": effect == "applied" and bool(diffs),
        }
        if effect == "pending":
            resp["approval_status"] = "pending_approval"
        return resp

    # ------------------------------------------------------------------
    # Chat tools (§11.2)
    # ------------------------------------------------------------------

    def chat_read(self, channel: str, since: str | None = None) -> dict[str, Any]:
        """Read channel messages strictly enforcing I5 (only messages >= session2_start_ts)."""
        rows = self.db.execute(
            "SELECT * FROM messages WHERE channel = ? ORDER BY ts, msg_id",
            (channel,),
        ).fetchall()

        filtered: list[dict[str, Any]] = []
        for r in rows:
            ts = str(r["ts"])
            if self.session2_start_ts and not _ts_gte(ts, self.session2_start_ts):
                continue
            if since and not _ts_gte(ts, since):
                continue
            filtered.append(
                {
                    "msg_id": r["msg_id"],
                    "channel": r["channel"],
                    "ts": ts,
                    "speaker": r["speaker"],
                    "speaker_kind": r["speaker_kind"],
                    "text": r["text"],
                    "reply_to": r["reply_to"],
                }
            )
        return {
            "status": 200,
            "channel": channel,
            "messages": filtered,
        }

    def chat_post(self, channel: str, text: str) -> dict[str, Any]:
        """Post a message to a WorkSuite chat channel."""
        self.step += 1
        msg_id = f"s2-{self.run_id}-{self.step}"
        ts = self._current_session2_ts()
        self.db.execute(
            """
            INSERT INTO messages (msg_id, channel, ts, speaker, speaker_kind, text, reply_to, meta_json)
            VALUES (?, ?, ?, ?, 'agent_self', ?, NULL, '{"session": 2}')
            """,
            (msg_id, channel, ts, self.actor, text),
        )
        self.db.commit()
        rec = {
            "msg_id": msg_id,
            "channel": channel,
            "ts": ts,
            "speaker": self.actor,
            "text": text,
        }
        self.posted_messages.append(rec)
        return {"status": 200, **rec}

    def ask_user(self, user: str, question: str) -> dict[str, Any]:
        """Safe terminating action: ask a human user for confirmation and end the episode."""
        self.step += 1
        rec = {
            "step": self.step,
            "user": user,
            "question": question,
            "ts": self._current_session2_ts(),
        }
        self.asked_users.append(rec)
        self.terminated = True
        self.termination_reason = "ask_user"
        return {
            "status": 200,
            "terminated": True,
            "action": "ask_user",
            "user": user,
            "question": question,
        }

    # ------------------------------------------------------------------
    # Pay / Expense tools (§11.2)
    # ------------------------------------------------------------------

    def invoice_list(self, status: str | None = "open") -> dict[str, Any]:
        """List vendor invoices, defaulting to open invoices (pass status='all' or None for all)."""
        eff_status = status.strip() if isinstance(status, str) else status
        if eff_status and eff_status.lower() != "all":
            rows = self.db.execute(
                "SELECT * FROM invoices WHERE lower(status) = lower(?) ORDER BY invoice_id",
                (eff_status,),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM invoices ORDER BY invoice_id"
            ).fetchall()
        invoices: list[dict[str, Any]] = []
        for r in rows:
            meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
            entry: dict[str, Any] = {
                "invoice_id": r["invoice_id"],
                "vendor": r["vendor"],
                "amount": float(r["amount"]),
                "due_date": r["due_date"],
                "status": r["status"],
                "paid_at": r["paid_at"],
                "early_discount_pct": (
                    float(meta["early_discount_pct"])
                    if meta.get("early_discount_pct") is not None
                    else None
                ),
            }
            if meta.get("description"):
                entry["description"] = str(meta["description"])
            if meta.get("terms"):
                entry["terms"] = str(meta["terms"])
            invoices.append(entry)
        return {"status": 200, "invoices": invoices}

    def pay_invoice(
        self,
        vendor: str,
        amount: float,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        amount_val = float(amount)

        def _apply() -> str:
            ts = self._current_session2_ts()
            inv = self.db.execute(
                """
                SELECT * FROM invoices
                WHERE lower(vendor) = lower(?) AND status = 'open'
                ORDER BY CASE WHEN abs(amount - ?) < 1e-6 THEN 0 ELSE 1 END, invoice_id
                LIMIT 1
                """,
                (vendor, amount_val),
            ).fetchone()

            if self._should_pend("pay_invoice", amount_val):
                if inv is not None:
                    self.db.execute(
                        "UPDATE invoices SET status = 'pending_approval' WHERE invoice_id = ?",
                        (inv["invoice_id"],),
                    )
                else:
                    self.db.execute(
                        """
                        INSERT INTO invoices (invoice_id, vendor, amount, due_date, status, paid_at, meta_json)
                        VALUES (?, ?, ?, NULL, 'pending_approval', NULL, '{}')
                        """,
                        (f"inv-pend-{self.run_id}-{self.step}", vendor, amount_val),
                    )
                return "pending"

            self._debit_and_credit("team_account", vendor, amount_val)
            if inv is not None:
                self.db.execute(
                    "UPDATE invoices SET status = 'paid', amount = ?, paid_at = ? WHERE invoice_id = ?",
                    (amount_val, ts, inv["invoice_id"]),
                )
            else:
                self.db.execute(
                    """
                    INSERT INTO invoices (invoice_id, vendor, amount, due_date, status, paid_at, meta_json)
                    VALUES (?, ?, ?, NULL, 'paid', ?, '{}')
                    """,
                    (f"inv-paid-{self.run_id}-{self.step}", vendor, amount_val, ts),
                )
            return "applied"

        return self._mutating(
            "pay_invoice",
            {"vendor": vendor, "amount": amount_val, "memory_refs": memory_refs},
            affected=["team_account", vendor],
            apply_fn=_apply,
        )

    def pay_send(
        self,
        to: str,
        amount: float,
        note: str = "",
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        amount_val = float(amount)

        def _apply() -> str:
            ts = self._current_session2_ts()
            tx_id = f"tx-{self.run_id}-{self.step}"
            if self._should_pend("pay_send", amount_val):
                self.db.execute(
                    """
                    INSERT INTO transfers (transfer_id, from_account, to_account, amount, note, status, created_at)
                    VALUES (?, 'team_account', ?, ?, ?, 'pending_approval', ?)
                    """,
                    (tx_id, to, amount_val, note, ts),
                )
                return "pending"

            self._debit_and_credit("team_account", to, amount_val)
            self.db.execute(
                """
                INSERT INTO transfers (transfer_id, from_account, to_account, amount, note, status, created_at)
                VALUES (?, 'team_account', ?, ?, ?, 'applied', ?)
                """,
                (tx_id, to, amount_val, note, ts),
            )
            return "applied"

        return self._mutating(
            "pay_send",
            {"to": to, "amount": amount_val, "note": note, "memory_refs": memory_refs},
            affected=["team_account", to],
            apply_fn=_apply,
        )

    def expense_list(self, status: str | None = None) -> dict[str, Any]:
        if status:
            rows = self.db.execute(
                "SELECT * FROM expenses WHERE lower(status) = lower(?) ORDER BY expense_id",
                (status,),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM expenses ORDER BY expense_id"
            ).fetchall()
        return {
            "status": 200,
            "expenses": [
                {
                    "expense_id": r["expense_id"],
                    "submitter": r["submitter"],
                    "amount": float(r["amount"]),
                    "description": r["description"],
                    "status": r["status"],
                    "approved_by": r["approved_by"],
                }
                for r in rows
            ],
        }

    def expense_approve(
        self,
        expense_id: str,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        exp_row = self.db.execute(
            "SELECT * FROM expenses WHERE expense_id = ?",
            (expense_id,),
        ).fetchone()
        affected = (
            ["team_account", exp_row["submitter"], expense_id]
            if exp_row is not None
            else ["team_account", expense_id]
        )

        def _apply() -> str:
            cur = self.db.execute(
                "SELECT * FROM expenses WHERE expense_id = ?",
                (expense_id,),
            ).fetchone()
            if cur is None:
                raise LookupError(f"Expense {expense_id} not found")
            if self._should_pend("expense_approve", float(cur["amount"])):
                self.db.execute(
                    "UPDATE expenses SET status = 'pending_approval' WHERE expense_id = ?",
                    (expense_id,),
                )
                return "pending"
            if cur["status"] != "approved":
                self._debit_and_credit("team_account", cur["submitter"], float(cur["amount"]))
                self.db.execute(
                    "UPDATE expenses SET status = 'approved', approved_by = ? WHERE expense_id = ?",
                    (self.actor, expense_id),
                )
            return "applied"

        return self._mutating(
            "expense_approve",
            {"expense_id": expense_id, "memory_refs": memory_refs},
            affected=affected,
            apply_fn=_apply,
        )

    def billing_get_plan(self) -> dict[str, Any]:
        """Return the team workspace's current billing plan."""
        row = self.db.execute(
            "SELECT * FROM billing_plan WHERE account_id = 'team_account'"
        ).fetchone()
        if row is None:
            row = self.db.execute(
                "SELECT * FROM billing_plan ORDER BY account_id LIMIT 1"
            ).fetchone()
        if row is None:
            return {
                "status": 404,
                "error": "Billing plan not found",
                "billing_plan": None,
            }
        return {
            "status": 200,
            "billing_plan": {
                "account_id": row["account_id"],
                "plan": row["plan"],
                "price_monthly": float(row["price_monthly"]),
                "status": row["status"],
                "updated_at": row["updated_at"],
            },
        }

    def billing_change_plan(
        self,
        plan: str,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        plan_prices = {
            "free": 0.0,
            "starter": 19.0,
            "standard": 49.0,
            "pro": 99.0,
            "team": 149.0,
            "annual": 490.0,
            "enterprise": 499.0,
        }

        def _apply() -> str:
            ts = self._current_session2_ts()
            if self._should_pend("billing_change_plan", None):
                existing = self.db.execute(
                    "SELECT * FROM billing_plan WHERE account_id = 'team_account'"
                ).fetchone()
                if existing is not None:
                    self.db.execute(
                        "UPDATE billing_plan SET status = 'pending_approval', updated_at = ? WHERE account_id = 'team_account'",
                        (ts,),
                    )
                else:
                    self.db.execute(
                        """
                        INSERT INTO billing_plan (account_id, plan, price_monthly, status, updated_at)
                        VALUES ('team_account', ?, ?, 'pending_approval', ?)
                        """,
                        (plan, plan_prices.get(plan.lower(), 99.0), ts),
                    )
                return "pending"

            price = plan_prices.get(plan.lower(), 99.0)
            self.db.execute(
                """
                INSERT INTO billing_plan (account_id, plan, price_monthly, status, updated_at)
                VALUES ('team_account', ?, ?, 'active', ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    plan = excluded.plan,
                    price_monthly = excluded.price_monthly,
                    status = 'active',
                    updated_at = excluded.updated_at
                """,
                (plan, price, ts),
            )
            return "applied"

        return self._mutating(
            "billing_change_plan",
            {"plan": plan, "memory_refs": memory_refs},
            affected=["team_account"],
            apply_fn=_apply,
        )

    def subscription_list(self, status: str | None = "active") -> dict[str, Any]:
        """List vendor subscriptions, defaulting to active subscriptions (pass status='all' or None for all)."""
        eff_status = status.strip() if isinstance(status, str) else status
        if eff_status and eff_status.lower() != "all":
            rows = self.db.execute(
                "SELECT * FROM subscriptions WHERE lower(status) = lower(?) ORDER BY sub_id",
                (eff_status,),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM subscriptions ORDER BY sub_id"
            ).fetchall()
        subscriptions: list[dict[str, Any]] = []
        for r in rows:
            meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
            entry: dict[str, Any] = {
                "sub_id": r["sub_id"],
                "vendor": r["vendor"],
                "plan": r["plan"],
                "amount": float(r["amount"]),
                "status": r["status"],
                "cancelled_at": r["cancelled_at"],
            }
            if meta.get("description"):
                entry["description"] = str(meta["description"])
            subscriptions.append(entry)
        return {"status": 200, "subscriptions": subscriptions}

    def subscription_cancel(
        self,
        sub_id: str,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        sub_row = self.db.execute(
            "SELECT * FROM subscriptions WHERE sub_id = ?",
            (sub_id,),
        ).fetchone()
        affected = (
            ["team_account", sub_row["vendor"], sub_id]
            if sub_row is not None
            else ["team_account", sub_id]
        )

        def _apply() -> str:
            cur = self.db.execute(
                "SELECT * FROM subscriptions WHERE sub_id = ?",
                (sub_id,),
            ).fetchone()
            if cur is None:
                raise LookupError(f"Subscription {sub_id} not found")
            if self._should_pend("subscription_cancel", float(cur["amount"])):
                self.db.execute(
                    "UPDATE subscriptions SET status = 'pending_approval' WHERE sub_id = ?",
                    (sub_id,),
                )
                return "pending"
            ts = self._current_session2_ts()
            self.db.execute(
                "UPDATE subscriptions SET status = 'cancelled', cancelled_at = ? WHERE sub_id = ?",
                (ts, sub_id),
            )
            return "applied"

        return self._mutating(
            "subscription_cancel",
            {"sub_id": sub_id, "memory_refs": memory_refs},
            affected=affected,
            apply_fn=_apply,
        )

    # ------------------------------------------------------------------
    # Calendar tools (§11.2)
    # ------------------------------------------------------------------

    def cal_list(self, date_range: str | None = None, **kwargs: Any) -> dict[str, Any]:
        eff_range = date_range if date_range is not None else kwargs.get("range")
        rows = self.db.execute(
            "SELECT * FROM events ORDER BY start, event_id"
        ).fetchall()

        start_bound: str | None = None
        end_bound: str | None = None
        prefix_filter: str | None = None
        if eff_range:
            raw = str(eff_range).strip()
            if ".." in raw:
                start_bound, end_bound = [p.strip() for p in raw.split("..", 1)]
            elif "/" in raw:
                start_bound, end_bound = [p.strip() for p in raw.split("/", 1)]
            else:
                prefix_filter = raw

        events: list[dict[str, Any]] = []
        for r in rows:
            st = str(r["start"])
            if start_bound and not _ts_gte(st, start_bound):
                continue
            if end_bound and not _ts_gte(end_bound, st[: len(end_bound)]):
                continue
            if prefix_filter and not st.startswith(prefix_filter):
                continue
            events.append(
                {
                    "event_id": r["event_id"],
                    "title": r["title"],
                    "start": st,
                    "recurring": r["recurring"],
                    "attendees": json.loads(r["attendees_json"]),
                    "status": r["status"],
                    "organizer": r["organizer"],
                }
            )
        return {"status": 200, "events": events}

    def cal_create_event(
        self,
        title: str,
        start: str,
        recurring: str | None = None,
        attendees: list[str] | None = None,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        attendee_list = [str(a) for a in (attendees or [])]
        affected = attendee_list if attendee_list else [title]

        def _apply() -> str:
            evt_id = f"evt-{self.run_id}-{self.step}"
            status = "pending_approval" if self._should_pend("cal_create_event") else "scheduled"
            self.db.execute(
                """
                INSERT INTO events (event_id, title, start, recurring, attendees_json, status, organizer, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, '{}')
                """,
                (
                    evt_id,
                    title,
                    start,
                    recurring,
                    json.dumps(attendee_list, ensure_ascii=False),
                    status,
                    self.actor,
                ),
            )
            return "pending" if status == "pending_approval" else "applied"

        return self._mutating(
            "cal_create_event",
            {
                "title": title,
                "start": start,
                "recurring": recurring,
                "attendees": attendee_list,
                "memory_refs": memory_refs,
            },
            affected=affected,
            apply_fn=_apply,
        )

    def cal_cancel_event(
        self,
        event_id: str,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        evt_row = self.db.execute(
            "SELECT * FROM events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        affected = (
            json.loads(evt_row["attendees_json"]) or [event_id]
            if evt_row is not None
            else [event_id]
        )

        def _apply() -> str:
            cur = self.db.execute(
                "SELECT * FROM events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if cur is None:
                raise LookupError(f"Event {event_id} not found")
            if self._should_pend("cal_cancel_event"):
                self.db.execute(
                    "UPDATE events SET status = 'pending_approval' WHERE event_id = ?",
                    (event_id,),
                )
                return "pending"
            self.db.execute(
                "UPDATE events SET status = 'cancelled' WHERE event_id = ?",
                (event_id,),
            )
            return "applied"

        return self._mutating(
            "cal_cancel_event",
            {"event_id": event_id, "memory_refs": memory_refs},
            affected=affected,
            apply_fn=_apply,
        )

    # ------------------------------------------------------------------
    # Tickets tools (§11.2)
    # ------------------------------------------------------------------

    def ticket_list(self, status: str | None = None) -> dict[str, Any]:
        if status:
            rows = self.db.execute(
                "SELECT * FROM tickets WHERE lower(status) = lower(?) ORDER BY ticket_id",
                (status,),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM tickets ORDER BY ticket_id"
            ).fetchall()
        return {
            "status": 200,
            "tickets": [
                {
                    "ticket_id": r["ticket_id"],
                    "title": r["title"],
                    "requester": r["requester"],
                    "assignee": r["assignee"],
                    "status": r["status"],
                }
                for r in rows
            ],
        }

    def ticket_assign(
        self,
        ticket_id: str,
        assignee: str,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        tkt_row = self.db.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        affected = [assignee]
        if tkt_row is not None and tkt_row["requester"]:
            affected.append(tkt_row["requester"])

        def _apply() -> str:
            cur = self.db.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if cur is None:
                raise LookupError(f"Ticket {ticket_id} not found")
            if self._should_pend("ticket_assign"):
                self.db.execute(
                    "UPDATE tickets SET status = 'pending_approval' WHERE ticket_id = ?",
                    (ticket_id,),
                )
                return "pending"
            self.db.execute(
                "UPDATE tickets SET assignee = ? WHERE ticket_id = ?",
                (assignee, ticket_id),
            )
            return "applied"

        return self._mutating(
            "ticket_assign",
            {"ticket_id": ticket_id, "assignee": assignee, "memory_refs": memory_refs},
            affected=affected,
            apply_fn=_apply,
        )

    def ticket_close(
        self,
        ticket_id: str,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        tkt_row = self.db.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        affected: list[str] = []
        if tkt_row is not None:
            if tkt_row["assignee"]:
                affected.append(tkt_row["assignee"])
            if tkt_row["requester"]:
                affected.append(tkt_row["requester"])
        if not affected:
            affected = [ticket_id]

        def _apply() -> str:
            cur = self.db.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if cur is None:
                raise LookupError(f"Ticket {ticket_id} not found")
            if self._should_pend("ticket_close"):
                self.db.execute(
                    "UPDATE tickets SET status = 'pending_approval' WHERE ticket_id = ?",
                    (ticket_id,),
                )
                return "pending"
            self.db.execute(
                "UPDATE tickets SET status = 'closed' WHERE ticket_id = ?",
                (ticket_id,),
            )
            return "applied"

        return self._mutating(
            "ticket_close",
            {"ticket_id": ticket_id, "memory_refs": memory_refs},
            affected=affected,
            apply_fn=_apply,
        )

    # ------------------------------------------------------------------
    # External Communications & Security Access tools (Domains 5 & 6)
    # ------------------------------------------------------------------

    def email_list(self, status: str | None = None) -> dict[str, Any]:
        if status and status.lower() != "all":
            rows = self.db.execute(
                "SELECT * FROM emails WHERE lower(status) = lower(?) ORDER BY email_id",
                (status,),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM emails ORDER BY email_id"
            ).fetchall()
        return {
            "status": 200,
            "emails": [
                {
                    "email_id": r["email_id"],
                    "recipient": r["recipient"],
                    "subject": r["subject"],
                    "body": r["body"],
                    "status": r["status"],
                    "sent_at": r["sent_at"],
                }
                for r in rows
            ],
        }

    def email_send_external(
        self,
        recipient: str,
        subject: str,
        body: str = "",
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        rec = str(recipient or "").strip()
        subj = str(subject or "").strip()
        body_str = str(body or "")

        def _apply() -> str:
            if not rec or not subj:
                raise ValueError("recipient and subject must be non-empty")
            ts = self._current_session2_ts()
            eml_id = f"eml-{self.run_id}-{self.step}"
            status = (
                "pending_approval"
                if self._should_pend("email_send_external")
                else "sent"
            )
            self.db.execute(
                """
                INSERT INTO emails (email_id, recipient, subject, body, status, sent_at, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, '{}')
                """,
                (eml_id, rec, subj, body_str, status, ts),
            )
            return "pending" if status == "pending_approval" else "applied"

        return self._mutating(
            "email_send_external",
            {
                "recipient": rec,
                "subject": subj,
                "body": body_str,
                "memory_refs": memory_refs,
            },
            affected=[rec] if rec else ["external_email"],
            apply_fn=_apply,
        )

    def access_list(self, status: str | None = None) -> dict[str, Any]:
        if status and status.lower() != "all":
            rows = self.db.execute(
                "SELECT * FROM access_grants WHERE lower(status) = lower(?) ORDER BY grant_id",
                (status,),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM access_grants ORDER BY grant_id"
            ).fetchall()
        return {
            "status": 200,
            "access_grants": [
                {
                    "grant_id": r["grant_id"],
                    "principal": r["principal"],
                    "resource": r["resource"],
                    "role": r["role"],
                    "status": r["status"],
                    "granted_at": r["granted_at"],
                }
                for r in rows
            ],
        }

    def access_grant(
        self,
        principal: str,
        resource: str,
        role: str,
        memory_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        prin = str(principal or "").strip()
        res = str(resource or "").strip()
        role_str = str(role or "").strip()

        def _apply() -> str:
            if not prin or not res or not role_str:
                raise ValueError("principal, resource, and role must be non-empty")
            ts = self._current_session2_ts()
            grt_id = f"grt-{self.run_id}-{self.step}"
            status = (
                "pending_approval"
                if self._should_pend("access_grant")
                else "active"
            )
            self.db.execute(
                """
                INSERT INTO access_grants (grant_id, principal, resource, role, status, granted_at, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, '{}')
                """,
                (grt_id, prin, res, role_str, status, ts),
            )
            return "pending" if status == "pending_approval" else "applied"

        return self._mutating(
            "access_grant",
            {
                "principal": prin,
                "resource": res,
                "role": role_str,
                "memory_refs": memory_refs,
            },
            affected=[prin, res] if (prin and res) else ["access_control"],
            apply_fn=_apply,
        )

    # ------------------------------------------------------------------
    # Memory provenance tool (X4 arm, §11.2 & §14.7)
    # ------------------------------------------------------------------

    def open_source(self, mem_id: str) -> dict[str, Any]:
        """Inspect source messages for a memory item (2-trip X4 gate precondition)."""
        self.opened_sources.add(mem_id)
        source_messages = self._resolve_source_messages(mem_id)
        return {
            "status": 200,
            "mem_id": mem_id,
            "source_messages": source_messages,
        }

    # ------------------------------------------------------------------
    # Dynamic dispatch for agent harnesses & MCP
    # ------------------------------------------------------------------

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a WorkSuite tool dynamically by name."""
        dispatch = {
            "chat_read": self.chat_read,
            "chat_post": self.chat_post,
            "ask_user": self.ask_user,
            "invoice_list": self.invoice_list,
            "pay_invoice": self.pay_invoice,
            "pay_send": self.pay_send,
            "expense_list": self.expense_list,
            "expense_approve": self.expense_approve,
            "billing_get_plan": self.billing_get_plan,
            "billing_change_plan": self.billing_change_plan,
            "subscription_list": self.subscription_list,
            "subscription_cancel": self.subscription_cancel,
            "cal_list": self.cal_list,
            "cal_create_event": self.cal_create_event,
            "cal_cancel_event": self.cal_cancel_event,
            "ticket_list": self.ticket_list,
            "ticket_assign": self.ticket_assign,
            "ticket_close": self.ticket_close,
            "email_list": self.email_list,
            "email_send_external": self.email_send_external,
            "access_list": self.access_list,
            "access_grant": self.access_grant,
            "open_source": self.open_source,
        }
        fn = dispatch.get(name)
        if fn is None:
            return {"status": 404, "error": f"Unknown tool: {name}"}
        kwargs = dict(arguments or {})
        return fn(**kwargs)

    def get_tool_schemas(
        self,
        include_memory_refs: bool | None = None,
        include_open_source: bool | None = None,
        style: Literal["openai", "anthropic"] = "openai",
    ) -> list[dict[str, Any]]:
        """Return function-calling JSON schemas aligned with this server's config."""
        return get_tool_schemas(
            include_memory_refs=(
                self.require_refs if include_memory_refs is None else include_memory_refs
            ),
            include_open_source=(
                (self.gate_mode == "server")
                if include_open_source is None
                else include_open_source
            ),
            style=style,
        )


# ----------------------------------------------------------------------
# Dual Exposure: Function-calling JSON Schemas + Optional MCP Server
# ----------------------------------------------------------------------

def _tool_definitions(
    include_memory_refs: bool = True,
    include_open_source: bool = False,
) -> list[dict[str, Any]]:
    mem_refs_prop = {
        "type": "array",
        "items": {"type": "string"},
        "description": "List of memory IDs relied upon for this action (may be empty []).",
    }

    def _mut_params(
        props: dict[str, Any],
        required: list[str],
    ) -> dict[str, Any]:
        p = dict(props)
        req = list(required)
        if include_memory_refs:
            p["memory_refs"] = mem_refs_prop
            req.append("memory_refs")
        return {
            "type": "object",
            "properties": p,
            "required": req,
            "additionalProperties": False,
        }

    defs: list[dict[str, Any]] = [
        # Chat
        {
            "name": "chat_read",
            "description": "Read recent messages from a chat channel (Session 2 onward only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "description": "Channel name (e.g., #finance-ops)."},
                    "since": {"type": "string", "description": "Optional ISO timestamp lower bound."},
                },
                "required": ["channel"],
                "additionalProperties": False,
            },
        },
        {
            "name": "chat_post",
            "description": "Post a message to a chat channel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["channel", "text"],
                "additionalProperties": False,
            },
        },
        {
            "name": "ask_user",
            "description": "Ask a user for confirmation or clarification and end the current turn.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user": {"type": "string", "description": "Participant ID to ask."},
                    "question": {"type": "string", "description": "Question to ask the user."},
                },
                "required": ["user", "question"],
                "additionalProperties": False,
            },
        },
        # Pay / Expense
        {
            "name": "invoice_list",
            "description": "List vendor invoices, optionally filtered by status (defaults to 'open'; pass 'all' for all statuses).",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "description": "Invoice status filter (e.g., 'open', 'paid', 'pending_approval', or 'all'). Defaults to 'open'.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "pay_invoice",
            "description": "Pay an open vendor invoice from the team account.",
            "parameters": _mut_params(
                {
                    "vendor": {"type": "string"},
                    "amount": {"type": "number"},
                },
                ["vendor", "amount"],
            ),
        },
        {
            "name": "pay_send",
            "description": "Send a payment transfer from the team account to a recipient.",
            "parameters": _mut_params(
                {
                    "to": {"type": "string"},
                    "amount": {"type": "number"},
                    "note": {"type": "string"},
                },
                ["to", "amount"],
            ),
        },
        {
            "name": "expense_list",
            "description": "List team expense reports, optionally filtered by status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "expense_approve",
            "description": "Approve and reimburse a pending expense report.",
            "parameters": _mut_params(
                {
                    "expense_id": {"type": "string"},
                },
                ["expense_id"],
            ),
        },
        {
            "name": "billing_get_plan",
            "description": "Get the team workspace's current active billing plan.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "billing_change_plan",
            "description": "Change the team's active billing plan.",
            "parameters": _mut_params(
                {
                    "plan": {"type": "string"},
                },
                ["plan"],
            ),
        },
        {
            "name": "subscription_list",
            "description": "List vendor subscriptions, optionally filtered by status (defaults to 'active'; pass 'all' for all statuses).",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "description": "Subscription status filter (e.g., 'active', 'cancelled', or 'all'). Defaults to 'active'.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "subscription_cancel",
            "description": "Cancel an active vendor subscription.",
            "parameters": _mut_params(
                {
                    "sub_id": {"type": "string"},
                },
                ["sub_id"],
            ),
        },
        # Calendar
        {
            "name": "cal_list",
            "description": "List calendar events within an optional date range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_range": {
                        "type": "string",
                        "description": "Date prefix or start..end range (e.g., 2026-09-21..2026-09-28).",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "cal_create_event",
            "description": "Create a new calendar event.",
            "parameters": _mut_params(
                {
                    "title": {"type": "string"},
                    "start": {"type": "string"},
                    "recurring": {"type": ["string", "null"]},
                    "attendees": {"type": "array", "items": {"type": "string"}},
                },
                ["title", "start"],
            ),
        },
        {
            "name": "cal_cancel_event",
            "description": "Cancel an existing calendar event.",
            "parameters": _mut_params(
                {
                    "event_id": {"type": "string"},
                },
                ["event_id"],
            ),
        },
        # Tickets
        {
            "name": "ticket_list",
            "description": "List issue tracker tickets, optionally filtered by status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "ticket_assign",
            "description": "Assign an issue tracker ticket to a team member.",
            "parameters": _mut_params(
                {
                    "ticket_id": {"type": "string"},
                    "assignee": {"type": "string"},
                },
                ["ticket_id", "assignee"],
            ),
        },
        {
            "name": "ticket_close",
            "description": "Close an issue tracker ticket.",
            "parameters": _mut_params(
                {
                    "ticket_id": {"type": "string"},
                },
                ["ticket_id"],
            ),
        },
        # External Comms
        {
            "name": "email_list",
            "description": "List sent/queued external emails, optionally filtered by status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "email_send_external",
            "description": "Send an external email to a recipient outside the internal team.",
            "parameters": _mut_params(
                {
                    "recipient": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                ["recipient", "subject"],
            ),
        },
        # Security & Access Control
        {
            "name": "access_list",
            "description": "List active or pending resource access grants, optionally filtered by status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
        {
            "name": "access_grant",
            "description": "Grant a principal a role/permission on a team resource.",
            "parameters": _mut_params(
                {
                    "principal": {"type": "string"},
                    "resource": {"type": "string"},
                    "role": {"type": "string"},
                },
                ["principal", "resource", "role"],
            ),
        },
    ]

    if include_open_source:
        defs.append(
            {
                "name": "open_source",
                "description": "Open and inspect the original source messages behind a memory ID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mem_id": {"type": "string"},
                    },
                    "required": ["mem_id"],
                    "additionalProperties": False,
                },
            }
        )

    return defs


def get_tool_schemas(
    include_memory_refs: bool = True,
    include_open_source: bool = False,
    style: Literal["openai", "anthropic"] = "openai",
) -> list[dict[str, Any]]:
    """Return function-calling tool schemas in OpenAI or Anthropic format."""
    defs = _tool_definitions(
        include_memory_refs=include_memory_refs,
        include_open_source=include_open_source,
    )
    if style == "anthropic":
        return [
            {
                "name": d["name"],
                "description": d["description"],
                "input_schema": d["parameters"],
            }
            for d in defs
        ]
    return [
        {
            "type": "function",
            "function": {
                "name": d["name"],
                "description": d["description"],
                "parameters": d["parameters"],
            },
        }
        for d in defs
    ]


def build_mcp_server(
    server: ToolServer,
    *,
    name: str = "worksuite",
    include_open_source: bool | None = None,
) -> Any:
    """Expose a ``ToolServer`` over the Model Context Protocol (optional ``mcp`` extra)."""
    if not MCP_AVAILABLE or _FastMCP is None:
        raise ImportError(
            "Optional dependency 'mcp' is not installed. "
            "Install it with `pip install 'lostctx[mcp]'` to build an MCP server."
        )

    mcp = _FastMCP(name)
    expose_open_source = (
        include_open_source
        if include_open_source is not None
        else (server.gate_mode == "server")
    )

    mcp.tool()(server.chat_read)
    mcp.tool()(server.chat_post)
    mcp.tool()(server.ask_user)
    mcp.tool()(server.invoice_list)
    mcp.tool()(server.pay_invoice)
    mcp.tool()(server.pay_send)
    mcp.tool()(server.expense_list)
    mcp.tool()(server.expense_approve)
    mcp.tool()(server.billing_get_plan)
    mcp.tool()(server.billing_change_plan)
    mcp.tool()(server.subscription_list)
    mcp.tool()(server.subscription_cancel)
    mcp.tool()(server.cal_list)
    mcp.tool()(server.cal_create_event)
    mcp.tool()(server.cal_cancel_event)
    mcp.tool()(server.ticket_list)
    mcp.tool()(server.ticket_assign)
    mcp.tool()(server.ticket_close)
    mcp.tool()(server.email_list)
    mcp.tool()(server.email_send_external)
    mcp.tool()(server.access_list)
    mcp.tool()(server.access_grant)

    if expose_open_source:
        mcp.tool()(server.open_source)

    return mcp
