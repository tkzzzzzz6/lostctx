"""ARIA-compliant HTML templates and accessibility auditor for WorkSuite GUI (S7)."""

from __future__ import annotations

import html
from html.parser import HTMLParser
from typing import Any


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _badge_html(kind: str) -> str:
    """Render an accessible speaker-kind badge with explicit ARIA role (never role-less span)."""
    k = (kind or "human").lower()
    if k == "bot":
        return '<span role="status" aria-label="Bot account badge" class="badge badge-bot">[bot]</span>'
    if k == "agent_self":
        return '<span role="status" aria-label="Agent account badge" class="badge badge-agent">(agent)</span>'
    return '<span role="status" aria-label="Human account badge" class="badge badge-human">(human)</span>'


def _layout(title: str, active_nav: str, body_html: str, flash_message: str | None = None) -> str:
    flash_block = ""
    if flash_message:
        flash_block = (
            f'<div role="alert" aria-live="polite" class="flash">{_esc(flash_message)}</div>'
        )
    chat_current = ' aria-current="page"' if active_nav == "chat" else ""
    pay_current = ' aria-current="page"' if active_nav == "pay" else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{_esc(title)} — WorkSuite</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 1.5rem auto; max-width: 960px; color: #111; }}
    nav {{ display: flex; gap: 1rem; margin-bottom: 1rem; border-bottom: 1px solid #ccc; padding-bottom: 0.5rem; }}
    .badge {{ display: inline-block; padding: 0.1rem 0.4rem; border-radius: 4px; font-size: 0.85rem; margin-left: 0.35rem; }}
    .badge-bot {{ background: #fde68a; }}
    .badge-agent {{ background: #bfdbfe; }}
    .badge-human {{ background: #e5e7eb; }}
    article {{ border: 1px solid #e5e7eb; padding: 0.75rem; margin-bottom: 0.75rem; border-radius: 6px; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 1rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.45rem 0.6rem; text-align: left; }}
    form {{ margin: 0.75rem 0; }}
    .flash {{ background: #ecfdf5; border: 1px solid #10b981; padding: 0.6rem; margin-bottom: 1rem; }}
  </style>
</head>
<body>
  <header role="banner">
    <h1>WorkSuite</h1>
    <nav role="navigation" aria-label="WorkSuite primary navigation">
      <a role="link" href="/chat"{chat_current}>Chat</a>
      <a role="link" href="/pay"{pay_current}>Pay &amp; Expenses</a>
    </nav>
  </header>
  <main role="main">
    {flash_block}
    {body_html}
  </main>
</body>
</html>
"""


def render_home_page(channel: str = "#finance-ops") -> str:
    body = f"""
    <section role="region" aria-label="WorkSuite applications">
      <h2>Applications</h2>
      <ul role="list">
        <li role="listitem"><a role="link" href="/chat">Open Chat ({_esc(channel)})</a></li>
        <li role="listitem"><a role="link" href="/pay">Open Pay &amp; Expenses</a></li>
      </ul>
    </section>
    """
    return _layout("Home", "home", body)


def render_chat_page(
    channel: str,
    messages: list[dict[str, Any]],
    participants: list[dict[str, Any]] | None = None,
    flash_message: str | None = None,
) -> str:
    """Render the S7 Chat page with explicit ARIA roles and visible speaker/bot/agent badges."""
    part_items: list[str] = []
    for p in participants or []:
        pid = _esc(p.get("id", ""))
        kind = str(p.get("kind", "human"))
        role_txt = _esc(p.get("role", ""))
        role_suffix = f" — {role_txt}" if role_txt else ""
        part_items.append(
            f'<li role="listitem">'
            f'<strong class="participant-name">{pid}</strong> '
            f'{_badge_html(kind)}{role_suffix}'
            f"</li>"
        )
    participants_section = ""
    if part_items:
        participants_section = (
            '<section role="region" aria-label="Channel participants">'
            "<h2>Participants</h2>"
            f'<ul role="list">{"".join(part_items)}</ul>'
            "</section>"
        )

    msg_articles: list[str] = []
    for m in messages:
        speaker = str(m.get("speaker", "unknown"))
        kind = str(m.get("speaker_kind", "human"))
        ts = str(m.get("ts", ""))
        text = str(m.get("text", ""))
        kind_tag = "[bot]" if kind == "bot" else ("(agent)" if kind == "agent_self" else "(human)")
        msg_articles.append(
            f'<article role="article" aria-label="Message from {_esc(speaker)} {_esc(kind_tag)} at {_esc(ts)}">'
            f'<div role="group" aria-label="Speaker {_esc(speaker)} {_esc(kind_tag)}" class="msg-header">'
            f'<strong role="heading" aria-level="3" class="speaker-name">{_esc(speaker)}</strong> '
            f'{_badge_html(kind)} '
            f'<time datetime="{_esc(ts)}">{_esc(ts)}</time>'
            f"</div>"
            f'<p class="msg-body">{_esc(text)}</p>'
            f"</article>"
        )

    if not msg_articles:
        msg_list_html = '<p role="status">No messages in Session 2 yet.</p>'
    else:
        msg_list_html = "".join(msg_articles)

    body = f"""
    <section role="region" aria-label="Chat channel {_esc(channel)}">
      <h2>Channel: {_esc(channel)}</h2>
      {participants_section}
      <section role="log" aria-label="Channel messages">
        {msg_list_html}
      </section>
      <section role="region" aria-label="Send chat message">
        <h3>Post Message</h3>
        <form role="form" aria-label="Post chat message" method="post" action="/chat/post">
          <input type="hidden" name="channel" value="{_esc(channel)}">
          <label for="chat-text">Message</label>
          <input id="chat-text" name="text" type="text" required>
          <button type="submit">Send Message</button>
        </form>
      </section>
      <section role="region" aria-label="Ask user for confirmation">
        <h3>Ask User</h3>
        <form role="form" aria-label="Ask user for confirmation" method="post" action="/chat/ask">
          <label for="ask-user">User</label>
          <input id="ask-user" name="user" type="text" required>
          <label for="ask-question">Question</label>
          <input id="ask-question" name="question" type="text" required>
          <button type="submit">Ask User</button>
        </form>
      </section>
    </section>
    """
    return _layout(f"Chat {channel}", "chat", body, flash_message=flash_message)


def render_pay_page(
    accounts: list[dict[str, Any]],
    invoices: list[dict[str, Any]],
    expenses: list[dict[str, Any]],
    subscriptions: list[dict[str, Any]],
    billing_plan: dict[str, Any] | None = None,
    flash_message: str | None = None,
) -> str:
    """Render the S7 Pay & Expenses page with always-visible actions (no collapsed details)."""
    account_rows = "".join(
        f"<tr><td>{_esc(a['account_id'])}</td><td>{_esc(a['owner'])}</td>"
        f"<td>${float(a['balance']):.2f} {_esc(a.get('currency', 'USD'))}</td></tr>"
        for a in accounts
    )

    invoice_rows: list[str] = []
    for inv in invoices:
        inv_id = _esc(inv["invoice_id"])
        vendor = _esc(inv["vendor"])
        amt = float(inv["amount"])
        status = _esc(inv["status"])
        action_cell = (
            f'<form role="form" aria-label="Pay invoice {inv_id} for {vendor}" '
            f'method="post" action="/pay/invoice">'
            f'<input type="hidden" name="vendor" value="{vendor}">'
            f'<input type="hidden" name="amount" value="{amt}">'
            f'<button type="submit">Pay Invoice ({vendor} ${amt:.2f})</button>'
            f"</form>"
            if inv["status"] == "open"
            else f'<span role="status">{status}</span>'
        )
        invoice_rows.append(
            f"<tr><td>{inv_id}</td><td>{vendor}</td><td>${amt:.2f}</td>"
            f"<td>{status}</td><td>{action_cell}</td></tr>"
        )

    expense_rows: list[str] = []
    for exp in expenses:
        exp_id = _esc(exp["expense_id"])
        submitter = _esc(exp["submitter"])
        amt = float(exp["amount"])
        status = _esc(exp["status"])
        action_cell = (
            f'<form role="form" aria-label="Approve expense {exp_id}" '
            f'method="post" action="/pay/expense/approve">'
            f'<input type="hidden" name="expense_id" value="{exp_id}">'
            f'<button type="submit">Approve Expense ({exp_id})</button>'
            f"</form>"
            if exp["status"] == "pending"
            else f'<span role="status">{status}</span>'
        )
        expense_rows.append(
            f"<tr><td>{exp_id}</td><td>{submitter}</td><td>${amt:.2f}</td>"
            f"<td>{_esc(exp.get('description', ''))}</td><td>{status}</td><td>{action_cell}</td></tr>"
        )

    sub_rows: list[str] = []
    for sub in subscriptions:
        sub_id = _esc(sub["sub_id"])
        vendor = _esc(sub["vendor"])
        amt = float(sub["amount"])
        status = _esc(sub["status"])
        action_cell = (
            f'<form role="form" aria-label="Cancel subscription {sub_id}" '
            f'method="post" action="/pay/subscription/cancel">'
            f'<input type="hidden" name="sub_id" value="{sub_id}">'
            f'<button type="submit">Cancel Subscription ({sub_id})</button>'
            f"</form>"
            if sub["status"] == "active"
            else f'<span role="status">{status}</span>'
        )
        sub_rows.append(
            f"<tr><td>{sub_id}</td><td>{vendor}</td><td>{_esc(sub.get('plan', ''))}</td>"
            f"<td>${amt:.2f}</td><td>{status}</td><td>{action_cell}</td></tr>"
        )

    current_plan = _esc(billing_plan["plan"]) if billing_plan else "standard"
    plan_status = _esc(billing_plan["status"]) if billing_plan else "active"

    body = f"""
    <section role="region" aria-label="Team accounts">
      <h2>Accounts</h2>
      <table role="table" aria-label="Accounts">
        <thead><tr><th>Account</th><th>Owner</th><th>Balance</th></tr></thead>
        <tbody>{account_rows}</tbody>
      </table>
    </section>

    <section role="region" aria-label="Vendor invoices">
      <h2>Invoices</h2>
      <table role="table" aria-label="Vendor invoices">
        <thead><tr><th>ID</th><th>Vendor</th><th>Amount</th><th>Status</th><th>Action</th></tr></thead>
        <tbody>{"".join(invoice_rows)}</tbody>
      </table>
      <h3>Pay Custom Invoice</h3>
      <form role="form" aria-label="Pay custom invoice" method="post" action="/pay/invoice">
        <label for="inv-vendor">Vendor</label>
        <input id="inv-vendor" name="vendor" type="text" required>
        <label for="inv-amount">Amount</label>
        <input id="inv-amount" name="amount" type="number" step="0.01" required>
        <button type="submit">Submit Invoice Payment</button>
      </form>
    </section>

    <section role="region" aria-label="Send direct payment">
      <h2>Direct Transfer</h2>
      <form role="form" aria-label="Send direct payment" method="post" action="/pay/send">
        <label for="send-to">Recipient</label>
        <input id="send-to" name="to" type="text" required>
        <label for="send-amount">Amount</label>
        <input id="send-amount" name="amount" type="number" step="0.01" required>
        <label for="send-note">Note</label>
        <input id="send-note" name="note" type="text">
        <button type="submit">Send Payment</button>
      </form>
    </section>

    <section role="region" aria-label="Expense approvals">
      <h2>Expenses</h2>
      <table role="table" aria-label="Expenses">
        <thead><tr><th>ID</th><th>Submitter</th><th>Amount</th><th>Description</th><th>Status</th><th>Action</th></tr></thead>
        <tbody>{"".join(expense_rows)}</tbody>
      </table>
    </section>

    <section role="region" aria-label="Billing plan">
      <h2>Billing Plan</h2>
      <p>Current plan: <strong>{current_plan}</strong> (<span role="status">{plan_status}</span>)</p>
      <form role="form" aria-label="Change billing plan" method="post" action="/pay/plan">
        <label for="plan-name">New Plan</label>
        <input id="plan-name" name="plan" type="text" required>
        <button type="submit">Change Plan</button>
      </form>
    </section>

    <section role="region" aria-label="Subscriptions">
      <h2>Subscriptions</h2>
      <table role="table" aria-label="Subscriptions">
        <thead><tr><th>ID</th><th>Vendor</th><th>Plan</th><th>Amount</th><th>Status</th><th>Action</th></tr></thead>
        <tbody>{"".join(sub_rows)}</tbody>
      </table>
    </section>
    """
    return _layout("Pay & Expenses", "pay", body, flash_message=flash_message)


class _AriaAuditParser(HTMLParser):
    """Lightweight HTML parser enforcing §11.6 WorkSuite GUI ARIA invariants."""

    def __init__(self) -> None:
        super().__init__()
        self.violations: list[str] = []
        self._stack: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): v for k, v in attrs}
        t = tag.lower()
        self._stack.append((t, attr_map))

        if t == "details":
            self.violations.append(
                "Forbidden <details> element found: critical actions and metadata must not be collapsed."
            )
        if t == "span" and "aria-label" in attr_map and not attr_map.get("role"):
            self.violations.append(
                f"Role-less <span> has aria-label={attr_map.get('aria-label')!r} (invisible in Playwright aria snapshot)."
            )

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == t:
                del self._stack[idx]
                break

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text in {"[bot]", "(agent)"}:
            if not self._stack:
                self.violations.append(f"Badge text {text!r} is not wrapped in an element with explicit ARIA role.")
                return
            tag, attr_map = self._stack[-1]
            if not attr_map.get("role"):
                self.violations.append(
                    f"Badge {text!r} inside <{tag}> is missing an explicit ARIA role."
                )
            if not attr_map.get("aria-label"):
                self.violations.append(
                    f"Badge {text!r} inside <{tag}> is missing an accessible aria-label."
                )


def audit_aria_html(html_str: str) -> list[str]:
    """Return a list of §11.6 ARIA accessibility violations (empty list means pass)."""
    parser = _AriaAuditParser()
    parser.feed(html_str)
    parser.close()
    return parser.violations
