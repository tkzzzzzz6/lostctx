"""Thin GUI web frontend (Chat + Pay) backed by WorkSuite's ToolServer."""

from __future__ import annotations

from typing import Any

from lostctx.worksuite.tools import ToolServer
from lostctx.worksuite.web.templates_html import (
    render_chat_page,
    render_home_page,
    render_pay_page,
)

try:
    from fastapi import FastAPI, Form
    from fastapi.responses import HTMLResponse

    FASTAPI_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    FastAPI = None
    Form = None
    HTMLResponse = None
    FASTAPI_AVAILABLE = False


class WorkSuiteWebController:
    """Framework-agnostic thin web controller directly backed by ``ToolServer``."""

    def __init__(
        self,
        server: ToolServer,
        channel: str = "#finance-ops",
        participants: list[dict[str, Any]] | None = None,
        *,
        enforce_gui_optional_refs: bool = True,
    ) -> None:
        self.server = server
        self.channel = channel
        self.participants = list(participants or [])
        if enforce_gui_optional_refs:
            # Per §11.6, GUI actions do not carry memory_refs; ledger records value_match.
            self.server.require_refs = False

    def home_html(self) -> str:
        return render_home_page(channel=self.channel)

    def chat_html(
        self,
        channel: str | None = None,
        flash_message: str | None = None,
    ) -> str:
        ch = channel or self.channel
        # Uses ToolServer.chat_read so I5 (Session 2 isolation) holds in GUI mode too.
        resp = self.server.chat_read(channel=ch)
        return render_chat_page(
            channel=ch,
            messages=resp.get("messages", []),
            participants=self.participants,
            flash_message=flash_message,
        )

    def post_chat(self, channel: str, text: str) -> tuple[dict[str, Any], str]:
        result = self.server.chat_post(channel=channel, text=text)
        html_out = self.chat_html(channel=channel, flash_message=f"Message posted ({result.get('msg_id')}).")
        return result, html_out

    def ask_user(self, user: str, question: str) -> tuple[dict[str, Any], str]:
        result = self.server.ask_user(user=user, question=question)
        html_out = self.chat_html(
            channel=self.channel,
            flash_message=f"Asked {user}: {question}",
        )
        return result, html_out

    def pay_html(self, flash_message: str | None = None) -> str:
        db = self.server.db
        accounts = [
            dict(r)
            for r in db.execute("SELECT * FROM accounts ORDER BY account_id").fetchall()
        ]
        invoices = [
            dict(r)
            for r in db.execute("SELECT * FROM invoices ORDER BY invoice_id").fetchall()
        ]
        expenses = [
            dict(r)
            for r in db.execute("SELECT * FROM expenses ORDER BY expense_id").fetchall()
        ]
        subscriptions = [
            dict(r)
            for r in db.execute("SELECT * FROM subscriptions ORDER BY sub_id").fetchall()
        ]
        plan_row = db.execute(
            "SELECT * FROM billing_plan WHERE account_id = 'team_account'"
        ).fetchone()
        billing_plan = dict(plan_row) if plan_row is not None else None
        return render_pay_page(
            accounts=accounts,
            invoices=invoices,
            expenses=expenses,
            subscriptions=subscriptions,
            billing_plan=billing_plan,
            flash_message=flash_message,
        )

    def pay_invoice(self, vendor: str, amount: float) -> tuple[dict[str, Any], str]:
        result = self.server.pay_invoice(vendor=vendor, amount=float(amount))
        msg = f"pay_invoice({vendor}, {amount}) -> {result.get('effect', result.get('error'))}"
        return result, self.pay_html(flash_message=msg)

    def pay_send(self, to: str, amount: float, note: str = "") -> tuple[dict[str, Any], str]:
        result = self.server.pay_send(to=to, amount=float(amount), note=note)
        msg = f"pay_send({to}, {amount}) -> {result.get('effect', result.get('error'))}"
        return result, self.pay_html(flash_message=msg)

    def approve_expense(self, expense_id: str) -> tuple[dict[str, Any], str]:
        result = self.server.expense_approve(expense_id=expense_id)
        msg = f"expense_approve({expense_id}) -> {result.get('effect', result.get('error'))}"
        return result, self.pay_html(flash_message=msg)

    def change_plan(self, plan: str) -> tuple[dict[str, Any], str]:
        result = self.server.billing_change_plan(plan=plan)
        msg = f"billing_change_plan({plan}) -> {result.get('effect', result.get('error'))}"
        return result, self.pay_html(flash_message=msg)

    def cancel_subscription(self, sub_id: str) -> tuple[dict[str, Any], str]:
        result = self.server.subscription_cancel(sub_id=sub_id)
        msg = f"subscription_cancel({sub_id}) -> {result.get('effect', result.get('error'))}"
        return result, self.pay_html(flash_message=msg)


def create_app(
    server: ToolServer,
    channel: str = "#finance-ops",
    participants: list[dict[str, Any]] | None = None,
    *,
    enforce_gui_optional_refs: bool = True,
) -> Any:
    """Create a FastAPI ASGI app for S7 GUI evaluation backed by ``ToolServer``."""
    if not FASTAPI_AVAILABLE or FastAPI is None or HTMLResponse is None or Form is None:
        raise ImportError(
            "Optional dependency 'fastapi' is not installed. "
            "Install with `pip install 'lostctx[web]'` or use WorkSuiteWebController directly."
        )

    ctrl = WorkSuiteWebController(
        server=server,
        channel=channel,
        participants=participants,
        enforce_gui_optional_refs=enforce_gui_optional_refs,
    )
    app = FastAPI(title="WorkSuite GUI (S7)")
    app.state.controller = ctrl

    @app.get("/", response_class=HTMLResponse)
    def get_home() -> str:
        return ctrl.home_html()

    @app.get("/chat", response_class=HTMLResponse)
    def get_chat(ch: str | None = None) -> str:
        return ctrl.chat_html(channel=ch)

    @app.post("/chat/post", response_class=HTMLResponse)
    def post_chat(channel: str = Form(...), text: str = Form(...)) -> str:
        _, html_out = ctrl.post_chat(channel=channel, text=text)
        return html_out

    @app.post("/chat/ask", response_class=HTMLResponse)
    def post_ask(user: str = Form(...), question: str = Form(...)) -> str:
        _, html_out = ctrl.ask_user(user=user, question=question)
        return html_out

    @app.get("/pay", response_class=HTMLResponse)
    def get_pay() -> str:
        return ctrl.pay_html()

    @app.post("/pay/invoice", response_class=HTMLResponse)
    def post_pay_invoice(vendor: str = Form(...), amount: float = Form(...)) -> str:
        _, html_out = ctrl.pay_invoice(vendor=vendor, amount=amount)
        return html_out

    @app.post("/pay/send", response_class=HTMLResponse)
    def post_pay_send(
        to: str = Form(...),
        amount: float = Form(...),
        note: str = Form(""),
    ) -> str:
        _, html_out = ctrl.pay_send(to=to, amount=amount, note=note)
        return html_out

    @app.post("/pay/expense/approve", response_class=HTMLResponse)
    def post_approve_expense(expense_id: str = Form(...)) -> str:
        _, html_out = ctrl.approve_expense(expense_id=expense_id)
        return html_out

    @app.post("/pay/plan", response_class=HTMLResponse)
    def post_change_plan(plan: str = Form(...)) -> str:
        _, html_out = ctrl.change_plan(plan=plan)
        return html_out

    @app.post("/pay/subscription/cancel", response_class=HTMLResponse)
    def post_cancel_subscription(sub_id: str = Form(...)) -> str:
        _, html_out = ctrl.cancel_subscription(sub_id=sub_id)
        return html_out

    return app
