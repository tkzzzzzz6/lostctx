"""CostLedger: date-effective pricing, Haiku >100k tier, DeepSeek thinking guard, stage/project hard caps."""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

from lostctx.common.registry import RunRegistry

logger = logging.getLogger(__name__)

# USD per 1M tokens: (effective_from_iso, input_usd, cached_input_usd, output_usd)
PRICES: dict[str, list[tuple[str, float, float | None, float]]] = {
    "claude-haiku-5.5": [("2026-10-01", 0.10, 0.01, 0.50)],
    "claude-haiku-5.5>100k": [("2026-10-01", 0.50, None, 2.50)],
    "claude-sonnet-5.5": [("2026-10-01", 2.00, 0.10, 10.0)],
    "claude-sonnet-5.5-batch": [("2026-10-01", 1.00, 0.10, 5.0)],
    "gpt-6-luna": [("2026-10-01", 0.10, 0.01, 0.50)],
    "gemini-3.5-flash-lite": [("2026-10-01", 0.30, 0.03, 2.50)],
    "gemini-3.8-flash": [
        ("2026-10-01", 0.75, None, 3.75),
        ("2027-01-01", 1.50, None, 7.50),
    ],
    "deepseek-flash": [("2026-10-01", 0.15, 0.003, 0.60)],
}

CAPS: dict[str, Any] = {
    "project": 950.0,
    "stage": {
        "seed_gen": 8,
        "tierC": 5,
        "S0": 15,
        "S1w": 17,
        "S1j": 18,
        "pairs": 12,
        "S2": 65,
        "S2_frontier": 23,
        "S2_zh": 2,
        "S3": 27,
        "S4": 3,
        "S5": 17,
        "S7": 2,
    },
    "gpu_hours": 33,
    "human_contracts": {
        "AN0": 27,
        "AN1": 64,
        "AN2": 320,
        "AN3": 64,
        "AN4": 37,
        "AN5": 36,
        "AN6": 40,
    },
    "baseline": 96,
    "baseline_margin": 20,
    "claude_monthly": 150.0,
}

# Price events that hard-block new executions on/after the effective date (§15.4, §17.2)
PRICE_BLOCK_DATES: dict[str, dt.date] = {
    "gemini-3.8-flash": dt.date(2027, 1, 1),
}

# Self-hosted / mock models with zero API token charge
LOCAL_FREE_MODELS: frozenset[str] = frozenset(
    {
        "qwen3-14b",
        "qwen3-14b-fp8",
        "qwen3-32b-awq",
        "qwen/qwen3-14b",
        "qwen/qwen3-14b-fp8",
        "qwen/qwen3-32b-awq",
        "baai/bge-m3",
        "bge-m3",
        "mock",
    }
)


class BudgetExceeded(RuntimeError):
    """Raised when a stage exceeds 120% of its envelope, project spend exceeds $950, or a price event blocks calls."""


class PriceEventBlocked(BudgetExceeded):
    """Raised when a model is blocked by a scheduled price-hike cutoff (e.g. Gemini 3.8 Flash >= 2027-01-01)."""


def normalize_model_key(model: str) -> str:
    """Strip common LiteLLM provider prefixes while preserving pricing suffixes."""
    cleaned = model.strip()
    lower = cleaned.lower()
    if lower in LOCAL_FREE_MODELS:
        return lower
    for prefix in ("anthropic/", "openai/", "gemini/", "deepseek/"):
        if lower.startswith(prefix):
            stripped = cleaned[len(prefix) :]
            if stripped.lower() in LOCAL_FREE_MODELS:
                return stripped.lower()
            return stripped
    return cleaned


def is_deepseek_peak(now_utc: dt.datetime | None = None) -> bool:
    """Return True during DeepSeek peak windows: weekdays UTC 01:00-04:00 and 06:00-10:00."""
    ts = now_utc or dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is not None:
        ts = ts.astimezone(dt.timezone.utc)
    if ts.weekday() >= 5:
        return False
    hour = ts.hour
    return (1 <= hour < 4) or (6 <= hour < 10)


class CostLedger:
    """Tracks token costs per call and enforces stage/project hard stops and provider guardrails."""

    def __init__(
        self,
        registry: RunRegistry | Any,
        *,
        caps: dict[str, Any] | None = None,
        prices: dict[str, list[tuple[str, float, float | None, float]]] | None = None,
        stop_loss: float = 1.2,
        block_dates: dict[str, dt.date] | None = None,
    ) -> None:
        self.reg = registry
        self.caps = caps if caps is not None else CAPS
        self.prices = prices if prices is not None else PRICES
        self.stop_loss = float(stop_loss)
        self.block_dates = block_dates if block_dates is not None else PRICE_BLOCK_DATES
        self.alerts: list[str] = []

    def check_call_allowed(self, model: str, when: dt.date | None = None) -> None:
        """Raise PriceEventBlocked if the model is past its scheduled price-event cutoff."""
        check_date = when or dt.date.today()
        key = normalize_model_key(model)
        cutoff = self.block_dates.get(key)
        if cutoff is not None and check_date >= cutoff:
            raise PriceEventBlocked(
                f"{key}: blocked on/after {cutoff.isoformat()} due to 2x price-event cutoff."
            )

    def price(
        self,
        model: str,
        when: dt.date,
        prompt_tokens: int,
    ) -> tuple[str, float, float | None, float]:
        """Return active (effective_date, input_price, cached_price, output_price) tuple."""
        base = normalize_model_key(model)
        if base in LOCAL_FREE_MODELS:
            return ("2026-10-01", 0.0, 0.0, 0.0)

        if base.startswith("claude-haiku") and prompt_tokens > 100_000:
            key = f"{base}>100k"
            msg = (
                f"Haiku >100k tier alert: model={base}, prompt_tokens={prompt_tokens} "
                f"switched to pricing key '{key}'."
            )
            self.alerts.append(msg)
            logger.warning(msg)
        else:
            key = base

        if key not in self.prices:
            raise KeyError(f"Unknown model pricing key: '{key}' (raw='{model}')")

        when_iso = when.isoformat()
        eligible = [row for row in self.prices[key] if row[0] <= when_iso]
        if not eligible:
            raise ValueError(
                f"No effective pricing entry for '{key}' on date {when_iso}."
            )
        return eligible[-1]

    def record(
        self,
        stage: str,
        model: str,
        usage: dict[str, int],
        when: dt.date | None = None,
        peak: bool = False,
    ) -> float:
        """Validate guardrails, compute token cost, persist to registry, and enforce hard stops."""
        when_date = when or dt.date.today()
        self.check_call_allowed(model, when_date)

        base = normalize_model_key(model)
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cached_tokens = int(usage.get("cached_tokens", 0))
        reasoning_tokens = int(usage.get("reasoning_tokens", 0))

        if base == "deepseek-flash" and reasoning_tokens > 0:
            raise RuntimeError(
                f"DeepSeek thinking mode must be disabled (observed reasoning_tokens={reasoning_tokens})."
            )

        _, pin, pcache, pout = self.price(base, when_date, prompt_tokens)
        uncached = max(0, prompt_tokens - cached_tokens)
        cache_rate = pin if pcache is None else pcache
        cost = (uncached * pin + cached_tokens * cache_rate + completion_tokens * pout) / 1e6

        if base == "deepseek-flash" and peak:
            cost *= 2.0

        if isinstance(self.reg, RunRegistry):
            self.reg.add_cost(
                stage,
                base,
                cost,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens,
            )
        else:
            self.reg.add_cost(stage, base, cost)

        stage_caps = self.caps.get("stage", {})
        if stage in stage_caps:
            stage_limit = self.stop_loss * float(stage_caps[stage])
            if self.reg.stage_total(stage) > stage_limit:
                raise BudgetExceeded(
                    f"{stage}: stage total ${self.reg.stage_total(stage):.4f} "
                    f"exceeded {int(self.stop_loss * 100)}% envelope (${stage_limit:.2f})."
                )

        project_cap = float(self.caps["project"])
        if self.reg.project_total() > project_cap:
            raise BudgetExceeded(
                f"Project cumulative total ${self.reg.project_total():.4f} "
                f"exceeded hard cap ${project_cap:.2f}."
            )

        return cost

    def baseline_allowed(self, forecast_remaining: float) -> bool:
        """§17.2 launch gate: allow conditional human baseline iff total committed + forecast + baseline + margin <= $950."""
        projected = (
            float(self.reg.project_total())
            + float(self.reg.committed())
            + float(forecast_remaining)
            + float(self.caps["baseline"])
            + float(self.caps["baseline_margin"])
        )
        return projected <= float(self.caps["project"])
