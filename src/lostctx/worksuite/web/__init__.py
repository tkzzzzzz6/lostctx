"""Thin ARIA-accessible GUI frontend for WorkSuite S7 replication."""

from lostctx.worksuite.web.app import (
    FASTAPI_AVAILABLE,
    WorkSuiteWebController,
    create_app,
)
from lostctx.worksuite.web.templates_html import (
    audit_aria_html,
    render_chat_page,
    render_home_page,
    render_pay_page,
)

__all__ = [
    "FASTAPI_AVAILABLE",
    "WorkSuiteWebController",
    "audit_aria_html",
    "create_app",
    "render_chat_page",
    "render_home_page",
    "render_pay_page",
]
