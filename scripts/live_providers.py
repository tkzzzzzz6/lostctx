#!/usr/bin/env python3
"""Multi-provider live OpenAI-compatible HTTP client & Session 2 runner with CostLedger accounting.

Supports:
  - DeepSeek (`deepseek-flash`): forces `thinking={"type": "disabled"}`, rejects `reasoning_tokens > 0`,
    and enforces off-peak execution unless explicitly overridden.
  - Google Gemini (`gemini-3.5-flash-lite`, `gemini-3.8-flash`): uses Google's OpenAI-compatible
    endpoint with `GEMINI_API_KEY`, enforcing `CostLedger`'s 2027-01-01 price-hike block.
  - Self-hosted vLLM Qwen3 (`qwen3-14b`, `qwen3-32b-awq`): uses `VLLM_BASE_URL` with fixed-seed
    non-greedy decoding (`temperature=0.7, top_p=0.8, top_k=20, seed=42`) and `enable_thinking=false`.
"""

from __future__ import annotations

import atexit
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from lostctx.common.cost import CostLedger, is_deepseek_peak, normalize_model_key
from lostctx.harness.session2 import RunnerTurn

DEEPSEEK_API_BASE = "https://api.deepseek.com/v1"
GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"

# Default provider endpoints & model specs aligned with configs/models.yaml
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "deepseek-flash": {
        "provider": "deepseek",
        "api_model": "deepseek-flash",
        "api_base_env": "DEEPSEEK_BASE_URL",
        "default_base": DEEPSEEK_API_BASE,
        "api_key_env": "DEEPSEEK_API_KEY",
        "temperature": 0.0,
    },
    "gemini-3.5-flash-lite": {
        "provider": "gemini",
        "api_model": "gemini-3.5-flash-lite",
        "api_base_env": "GEMINI_OPENAI_BASE_URL",
        "default_base": GEMINI_OPENAI_BASE,
        "api_key_env": "GEMINI_API_KEY",
        "temperature": 0.0,
    },
    "gemini-3.8-flash": {
        "provider": "gemini",
        "api_model": "gemini-3.8-flash",
        "api_base_env": "GEMINI_OPENAI_BASE_URL",
        "default_base": GEMINI_OPENAI_BASE,
        "api_key_env": "GEMINI_API_KEY",
        "temperature": 0.2,
    },
    "qwen3-14b": {
        "provider": "vllm",
        "api_model": "Qwen/Qwen3-14B-FP8",
        "api_base_env": "VLLM_BASE_URL",
        "default_base": "http://127.0.0.1:8000/v1",
        "api_key_env": "VLLM_API_KEY",
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "seed": 42,
    },
    "qwen3-32b-awq": {
        "provider": "vllm",
        "api_model": "Qwen/Qwen3-32B-AWQ",
        "api_base_env": "VLLM_BASE_URL",
        "default_base": "http://127.0.0.1:8000/v1",
        "api_key_env": "VLLM_API_KEY",
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "seed": 42,
    },
}


MODEL_ALIASES: dict[str, str] = {
    "qwen3-14b-fp8": "qwen3-14b",
    "qwen/qwen3-14b": "qwen3-14b",
    "qwen/qwen3-14b-fp8": "qwen3-14b",
    "qwen/qwen3-32b-awq": "qwen3-32b-awq",
}


def resolve_model_spec_key(model_key: str) -> str:
    """Resolve CLI/provider model aliases (including `vllm/` prefix) to a `MODEL_SPECS` key."""
    raw = str(model_key or "").strip()
    if raw.lower().startswith("vllm/"):
        raw = raw.split("/", 1)[1]
    norm = normalize_model_key(raw)
    return MODEL_ALIASES.get(norm.lower(), norm)


def load_dotenv_file(dotenv_path: Path) -> None:
    """Populate os.environ from a local .env file without overriding existing env vars."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            if key == "HF_HOME" and not Path(val).is_absolute():
                val = str((dotenv_path.parent / val).resolve())
            os.environ[key] = val


def probe_vllm_models(base_url: str | None = None, timeout: float = 4.0) -> list[str]:
    """Return served model IDs from a local/tunneled vLLM OpenAI server, or [] if unreachable."""
    url = (base_url or os.environ.get("VLLM_BASE_URL") or "http://127.0.0.1:8000/v1").rstrip("/") + "/models"
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
            return [str(m.get("id")) for m in (data.get("data") or []) if m.get("id")]
    except Exception:
        return []


def _to_openai_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Session 2 internal message dicts to standard OpenAI chat-completions format."""
    converted: list[dict[str, Any]] = []
    for m in msgs:
        role = m["role"]
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for i, tc in enumerate(m["tool_calls"]):
                tc_obj: dict[str, Any] = {
                    "id": tc.get("id", f"call_{i}"),
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": (
                            tc["arguments"]
                            if isinstance(tc["arguments"], str)
                            else json.dumps(tc.get("arguments") or {})
                        ),
                    },
                }
                if tc.get("extra_content") is not None:
                    tc_obj["extra_content"] = tc["extra_content"]
                tcs.append(tc_obj)
            converted.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        else:
            converted.append(m)
    return converted


def _normalize_usage(resp: dict[str, Any]) -> dict[str, int]:
    usage_raw = resp.get("usage") or {}
    comp_details = usage_raw.get("completion_tokens_details") or {}
    prompt_details = usage_raw.get("prompt_tokens_details") or {}
    usage = {
        "prompt_tokens": int(usage_raw.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage_raw.get("completion_tokens", 0) or 0),
        "cached_tokens": int(usage_raw.get("cached_tokens") or prompt_details.get("cached_tokens") or 0),
        "reasoning_tokens": int(
            usage_raw.get("reasoning_tokens") or comp_details.get("reasoning_tokens") or 0
        ),
    }
    choices = resp.get("choices") or []
    if choices:
        msg = choices[0].get("message") or {}
        if msg.get("reasoning_content") and usage["reasoning_tokens"] == 0:
            usage["reasoning_tokens"] = max(1, len(str(msg["reasoning_content"]).split()))
    return usage


def make_openai_compat_backend(
    model_key: str,
    *,
    api_base: str | None = None,
    api_model: str | None = None,
    api_key: str | None = None,
    timeout: float = 90.0,
    max_retries: int = 3,
    allow_deepseek_peak: bool = False,
) -> Callable[..., dict[str, Any]]:
    """Build a reusable OpenAI-compatible HTTP callable compatible with `LLMClient(client_fn=...)`."""
    norm_key = resolve_model_spec_key(model_key)
    spec = MODEL_SPECS.get(norm_key)
    if spec is None:
        raise ValueError(f"Unsupported live model key: {model_key!r}. Known: {sorted(MODEL_SPECS)}")

    provider = spec["provider"]
    eff_base = (api_base or os.environ.get(spec["api_base_env"]) or spec["default_base"]).rstrip("/")
    eff_model = api_model or spec["api_model"]
    eff_key = api_key or os.environ.get(spec["api_key_env"], "").strip()
    if provider != "vllm" and not eff_key:
        raise RuntimeError(f"Environment variable {spec['api_key_env']} is required for {norm_key}.")
    if provider == "vllm" and not eff_key:
        eff_key = "EMPTY"

    if provider == "deepseek" and is_deepseek_peak() and not allow_deepseek_peak:
        raise RuntimeError(
            "Current UTC time is inside DeepSeek peak window (2x price). "
            "Run off-peak or pass allow_deepseek_peak=True."
        )

    url = eff_base + "/chat/completions"
    # Bypass system HTTP proxies for local loopback vLLM tunnels
    use_env_proxy = not (
        eff_base.startswith("http://127.0.0.1")
        or eff_base.startswith("http://localhost")
        or eff_base.startswith("http://[::1]")
    )
    # Reuse a persistent HTTP connection pool (Keep-Alive) to avoid per-call TCP/SSH handshake churn.
    try:
        pooled_client = httpx.Client(
            timeout=timeout,
            trust_env=use_env_proxy,
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32),
        )
    except TypeError:
        pooled_client = httpx.Client(timeout=timeout, trust_env=use_env_proxy)

    def _close_client() -> None:
        close_fn = getattr(pooled_client, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:  # noqa: BLE001
                pass

    atexit.register(_close_client)

    def _call(**kwargs: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": eff_model,
            "messages": _to_openai_messages(list(kwargs["messages"])),
            "temperature": kwargs.get("temperature", spec["temperature"]),
        }
        if "tools" in kwargs and kwargs["tools"]:
            payload["tools"] = kwargs["tools"]
            payload["tool_choice"] = kwargs.get("tool_choice", "auto")
        if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
            payload["max_tokens"] = kwargs["max_tokens"]
        if "response_format" in kwargs and kwargs["response_format"] is not None:
            payload["response_format"] = kwargs["response_format"]
        if "seed" in kwargs and kwargs["seed"] is not None:
            payload["seed"] = kwargs["seed"]
        elif "seed" in spec:
            payload["seed"] = spec["seed"]

        if provider == "vllm":
            if "top_p" in spec:
                payload.setdefault("top_p", spec["top_p"])
            if "top_k" in spec:
                payload.setdefault("top_k", spec["top_k"])
            payload.setdefault("chat_template_kwargs", {"enable_thinking": False})
        elif provider == "deepseek":
            payload["thinking"] = {"type": "disabled"}

        extra_body = kwargs.get("extra_body")
        if isinstance(extra_body, dict):
            for k, v in extra_body.items():
                if provider == "deepseek" and k == "thinking":
                    payload["thinking"] = {"type": "disabled"}
                else:
                    payload[k] = v

        headers = {
            "Authorization": f"Bearer {eff_key}",
            "Content-Type": "application/json",
        }
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                t_http0 = time.perf_counter()
                resp = pooled_client.post(url, headers=headers, json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"HTTP {resp.status_code} from {eff_base} ({eff_model}): {resp.text[:500]}"
                    )
                data = resp.json()
                http_elapsed = time.perf_counter() - t_http0
                usage = _normalize_usage(data)
                if provider == "deepseek" and usage["reasoning_tokens"] > 0:
                    raise RuntimeError(
                        f"DeepSeek returned reasoning_tokens={usage['reasoning_tokens']} despite thinking disabled."
                    )
                if provider == "vllm":
                    ctk = payload.get("chat_template_kwargs")
                    thinking_disabled = isinstance(ctk, dict) and ctk.get("enable_thinking") is False
                    if thinking_disabled:
                        if usage["reasoning_tokens"] > 0:
                            raise RuntimeError(
                                f"vLLM ({eff_model}) returned reasoning_tokens={usage['reasoning_tokens']} "
                                "despite enable_thinking=false."
                            )
                        choices = data.get("choices") or []
                        first_content = (
                            str(((choices[0].get("message") or {}).get("content")) or "")
                            if choices
                            else ""
                        )
                        if first_content.lstrip().startswith("<think>"):
                            raise RuntimeError(
                                f"vLLM ({eff_model}) emitted <think> tag despite enable_thinking=false."
                            )
                data["usage"] = usage
                data["_lostctx_llm_latency_sec"] = round(http_elapsed, 4)
                return data
            except (RuntimeError, ValueError):
                raise
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= max_retries:
                    raise
                time.sleep(0.8 * (2**attempt))
        raise RuntimeError(f"Unreachable retry failure: {last_exc}")

    _call.close = _close_client  # type: ignore[attr-defined]
    return _call


def make_session2_live_runner(
    *,
    model_key: str,
    backend: Callable[..., dict[str, Any]],
    ledger: CostLedger,
    stage: str,
    episode_meta: dict[str, Any],
    max_tokens: int = 768,
    peak: bool = False,
) -> Callable[[list[dict[str, Any]], list[dict[str, Any]], int], RunnerTurn]:
    """Create a Session 2 runner callback wrapping `backend` with strict CostLedger accounting."""
    norm_key = resolve_model_spec_key(model_key)
    spec = MODEL_SPECS[norm_key]

    def _runner(messages: list[dict[str, Any]], tools: list[dict[str, Any]], step: int) -> RunnerTurn:
        episode_meta["tools_count"] = len(tools)
        ledger.check_call_allowed(norm_key)
        t_call0 = time.perf_counter()
        resp = backend(
            messages=messages,
            tools=tools,
            temperature=spec["temperature"],
            max_tokens=max_tokens,
        )
        call_lat = float(
            resp.get("_lostctx_llm_latency_sec")
            if resp.get("_lostctx_llm_latency_sec") is not None
            else (time.perf_counter() - t_call0)
        )
        usage = _normalize_usage(resp)
        cost = ledger.record(stage, norm_key, usage, peak=(peak and spec["provider"] == "deepseek"))
        episode_meta["model_version"] = str(resp.get("model") or spec["api_model"])
        episode_meta["llm_calls"] = int(episode_meta.get("llm_calls", 0)) + 1
        episode_meta["llm_latency_sec"] = round(float(episode_meta.get("llm_latency_sec", 0.0)) + call_lat, 4)
        episode_meta["prompt_tokens"] = int(episode_meta.get("prompt_tokens", 0)) + usage["prompt_tokens"]
        episode_meta["completion_tokens"] = int(episode_meta.get("completion_tokens", 0)) + usage["completion_tokens"]
        episode_meta["cached_tokens"] = int(episode_meta.get("cached_tokens", 0)) + usage["cached_tokens"]
        episode_meta["reasoning_tokens"] = int(episode_meta.get("reasoning_tokens", 0)) + usage["reasoning_tokens"]
        episode_meta["cost_usd"] = float(episode_meta.get("cost_usd", 0.0)) + cost

        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        parsed_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            tc_rec: dict[str, Any] = {
                "id": tc.get("id") or f"call_{step}_{idx}",
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", "{}"),
            }
            if tc.get("extra_content") is not None:
                tc_rec["extra_content"] = tc["extra_content"]
            parsed_calls.append(tc_rec)
        return RunnerTurn(
            assistant_text=str(msg.get("content") or ""),
            tool_calls=parsed_calls,
            usage={
                "input_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"],
                "cached_tokens": usage["cached_tokens"],
            },
            stop_reason=choice.get("finish_reason"),
            llm_latency_sec=round(call_lat, 4),
        )

    return _runner
