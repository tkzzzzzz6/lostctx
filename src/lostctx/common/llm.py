"""LiteLLM wrapper with CostLedger accounting, model-version capture, no-thinking enforcement, disk cache, and retries."""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lostctx.common.cost import (
    BudgetExceeded,
    CostLedger,
    PriceEventBlocked,
    is_deepseek_peak,
    normalize_model_key,
)
from lostctx.common.manifest import canonical_json, sha256_bytes


@dataclass
class LLMResponse:
    """Normalized LLM completion output with provider version string and accounting metadata."""

    text: str
    model: str
    model_version: str
    usage: dict[str, int]
    cost_usd: float
    cached: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


def _extract_usage(resp: Any) -> dict[str, int]:
    usage_obj = resp.get("usage", {}) if isinstance(resp, dict) else getattr(resp, "usage", None)
    if usage_obj is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}

    def _get(obj: Any, key: str, default: int = 0) -> int:
        if isinstance(obj, dict):
            val = obj.get(key, default)
        else:
            val = getattr(obj, key, default)
        return int(val or 0)

    prompt_tokens = _get(usage_obj, "prompt_tokens")
    completion_tokens = _get(usage_obj, "completion_tokens")
    cached_tokens = _get(usage_obj, "cached_tokens")
    reasoning_tokens = _get(usage_obj, "reasoning_tokens")

    # Handle nested OpenAI/LiteLLM usage detail dicts if top-level fields are absent
    prompt_details = (
        usage_obj.get("prompt_tokens_details")
        if isinstance(usage_obj, dict)
        else getattr(usage_obj, "prompt_tokens_details", None)
    )
    if cached_tokens == 0 and prompt_details is not None:
        cached_tokens = _get(prompt_details, "cached_tokens")

    comp_details = (
        usage_obj.get("completion_tokens_details")
        if isinstance(usage_obj, dict)
        else getattr(usage_obj, "completion_tokens_details", None)
    )
    if reasoning_tokens == 0 and comp_details is not None:
        reasoning_tokens = _get(comp_details, "reasoning_tokens")

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def _extract_text_and_version(resp: Any, fallback_model: str) -> tuple[str, str, dict[str, Any]]:
    if isinstance(resp, dict):
        model_version = str(resp.get("model") or fallback_model)
        if "text" in resp:
            return str(resp["text"]), model_version, resp
        choices = resp.get("choices") or []
        if choices:
            first = choices[0]
            msg = first.get("message", {}) if isinstance(first, dict) else getattr(first, "message", {})
            content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
            return str(content or ""), model_version, resp
        return "", model_version, resp

    model_version = str(getattr(resp, "model", None) or fallback_model)
    choices = getattr(resp, "choices", None) or []
    content = ""
    if choices:
        msg = getattr(choices[0], "message", None)
        content = str(getattr(msg, "content", "") or "")
    raw_dict: dict[str, Any]
    if hasattr(resp, "model_dump"):
        raw_dict = resp.model_dump()
    else:
        raw_dict = {"model": model_version, "text": content}
    return content, model_version, raw_dict


class LLMClient:
    """Cost-tracked LLM client wrapping LiteLLM with injectable mock support for offline tests."""

    def __init__(
        self,
        ledger: CostLedger | None = None,
        *,
        default_model: str = "gpt-6-luna",
        default_stage: str = "S0",
        cache_dir: str | Path | None = None,
        max_retries: int = 3,
        retry_backoff: float = 0.5,
        client_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.ledger = ledger
        self.default_model = default_model
        self.default_stage = default_stage
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff = float(retry_backoff)
        self._client_fn = client_fn

    def _resolve_backend(self) -> Callable[..., Any]:
        if self._client_fn is not None:
            return self._client_fn
        try:
            import litellm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'litellm' is not installed. "
                "Install it with `uv sync --extra llm`, or inject `client_fn` for offline tests."
            ) from exc
        return litellm.completion

    def _cache_path(self, key_payload: dict[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = sha256_bytes(canonical_json(key_payload).encode("utf-8"))
        return self.cache_dir / f"{digest}.json"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        stage: str | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        when: dt.date | None = None,
        peak: bool | None = None,
        deepseek_thinking: bool = False,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> LLMResponse:
        target_model = model or self.default_model
        target_stage = stage or self.default_stage
        base_model = normalize_model_key(target_model)

        if base_model == "deepseek-flash" and deepseek_thinking:
            raise ValueError("DeepSeek thinking mode is forbidden (must pass deepseek_thinking=False).")

        if self.ledger is not None:
            self.ledger.check_call_allowed(target_model, when)

        call_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            **kwargs,
        }
        if seed is not None:
            call_kwargs["seed"] = seed

        if base_model == "deepseek-flash":
            extra_body = dict(call_kwargs.get("extra_body") or {})
            extra_body["thinking"] = {"type": "disabled"}
            call_kwargs["extra_body"] = extra_body

        cache_file = (
            self._cache_path({"stage": target_stage, "call": call_kwargs})
            if use_cache
            else None
        )
        if cache_file is not None and cache_file.is_file():
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            return LLMResponse(
                text=str(cached_data["text"]),
                model=str(cached_data["model"]),
                model_version=str(cached_data["model_version"]),
                usage=dict(cached_data["usage"]),
                cost_usd=0.0,
                cached=True,
                raw=dict(cached_data.get("raw") or {}),
            )

        backend = self._resolve_backend()
        last_exc: Exception | None = None
        raw_resp: Any = None
        for attempt in range(self.max_retries):
            try:
                raw_resp = backend(**call_kwargs)
                break
            except (BudgetExceeded, PriceEventBlocked, ValueError, ImportError):
                raise
            except Exception as exc:  # pragma: no cover - exercised in retry test
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    raise
                if self.retry_backoff > 0:
                    time.sleep(self.retry_backoff * (2**attempt))

        if raw_resp is None and last_exc is not None:  # pragma: no cover
            raise last_exc

        usage = _extract_usage(raw_resp)
        text, model_version, raw_dict = _extract_text_and_version(raw_resp, target_model)

        if base_model == "deepseek-flash" and usage.get("reasoning_tokens", 0) > 0:
            raise RuntimeError(
                f"DeepSeek returned reasoning_tokens={usage['reasoning_tokens']} despite thinking disabled."
            )

        effective_peak = is_deepseek_peak() if (peak is None and base_model == "deepseek-flash") else bool(peak)
        cost_usd = 0.0
        if self.ledger is not None:
            cost_usd = self.ledger.record(
                target_stage,
                target_model,
                usage,
                when=when,
                peak=effective_peak,
            )

        response = LLMResponse(
            text=text,
            model=target_model,
            model_version=model_version,
            usage=usage,
            cost_usd=cost_usd,
            cached=False,
            raw=raw_dict,
        )

        if cache_file is not None:
            cache_file.write_text(
                json.dumps(
                    {
                        "text": response.text,
                        "model": response.model,
                        "model_version": response.model_version,
                        "usage": response.usage,
                        "raw": response.raw,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

        return response

    def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        stage: str | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Convenience single-prompt completion returning text (matches pairs/builder.py interface)."""
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, model=model, stage=stage, **kwargs).text

    def json(
        self,
        prompt: str,
        *,
        model: str | None = None,
        stage: str | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Convenience JSON completion parsing the response body into a dict (matches fixes/variants.py interface)."""
        # Allow template kwargs (e.g. item=..., window=..., keys=...) when called from schema fillers
        extra_context = {
            k: kwargs.pop(k)
            for k in list(kwargs.keys())
            if k not in {"temperature", "seed", "when", "peak", "deepseek_thinking", "use_cache", "extra_body"}
        }
        full_prompt = prompt
        if extra_context:
            full_prompt = f"{prompt}\n\nINPUT:\n{json.dumps(extra_context, ensure_ascii=False, sort_keys=True)}"
        text = self.complete(full_prompt, model=model, stage=stage, system=system, **kwargs).strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}.")
        return parsed
