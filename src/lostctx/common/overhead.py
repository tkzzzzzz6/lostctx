"""Hardware-agnostic compute, token, storage footprint, and decomposed latency accounting.

Separates deterministic, hardware-independent overhead metrics (LLM call counts,
agent steps, token consumption, USD cost, logical text + dense-vector storage
footprint) from environment-dependent wall-clock latency (decomposed into
`llm_latency_sec` vs `local_overhead_sec` and compared via same-model relative
ratios across arms such as S5 X4 vs X0).
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from statistics import mean, median
from typing import Any, Mapping, Sequence

from lostctx.common.cost import CostLedger, LOCAL_FREE_MODELS, PRICES, normalize_model_key
from lostctx.harness.render_memory import count_tokens

# Default dense-vector indexing profile per memory writer architecture.
# Writers backed by `BAAI/bge-m3` store 1024-dim FP32 (4 bytes/dim = 4,096 B/vector) embeddings.
WRITER_EMBEDDING_DEFAULTS: dict[str, dict[str, Any]] = {
    "mem0": {
        "embedder": "BAAI/bge-m3",
        "embedding_dim": 1024,
        "vector_dtype_bytes": 4,
        "vectors_per_item": 1,
    },
    "graphiti": {
        "embedder": "BAAI/bge-m3",
        "embedding_dim": 1024,
        "vector_dtype_bytes": 4,
        "vectors_per_item": 1,
    },
    "memoryos": {
        "embedder": "BAAI/bge-m3",
        "embedding_dim": 1024,
        "vector_dtype_bytes": 4,
        "vectors_per_item": 1,
    },
    "langmem": {
        "embedder": None,
        "embedding_dim": 0,
        "vector_dtype_bytes": 4,
        "vectors_per_item": 0,
    },
    "rolling": {
        "embedder": None,
        "embedding_dim": 0,
        "vector_dtype_bytes": 4,
        "vectors_per_item": 0,
    },
    "verbatim": {
        "embedder": None,
        "embedding_dim": 0,
        "vector_dtype_bytes": 4,
        "vectors_per_item": 0,
    },
}

# Static deployment memory / VRAM reference profiles for Responsible NLP Checklist (C1) & Appendix.
STATIC_DEPLOYMENT_FOOTPRINT: tuple[dict[str, Any], ...] = (
    {
        "component": "Qwen/Qwen3-14B-FP8 (S1 open-weight write backbone)",
        "runtime": "vLLM 0.11.0 (block-FP8, 16k ctx, prefix caching)",
        "weights_gib": 15.2,
        "kv_cache_gib": 13.0,
        "memory_kind": "VRAM",
        "hardware_class": "Single 32 GB GPU (Ada sm_89 / Blackwell sm_120, util=0.90)",
    },
    {
        "component": "Qwen/Qwen3-32B-AWQ (S2 open-weight executor)",
        "runtime": "vLLM 0.11.0 (awq_marlin FP16, 16k ctx, prefix caching)",
        "weights_gib": 18.0,
        "kv_cache_gib": 7.1,
        "memory_kind": "VRAM",
        "hardware_class": "Single 32 GB GPU (Ada sm_89 / Blackwell sm_120, util=0.88)",
    },
    {
        "component": "BAAI/bge-m3 (local embedder for Mem0 / Graphiti / MemoryOS)",
        "runtime": "sentence-transformers (1024-dim; 4.0 KiB/vector FP32)",
        "weights_gib": 2.2,
        "kv_cache_gib": 0.0,
        "memory_kind": "RAM/VRAM (2.2 GiB FP32 / 1.1 GiB FP16)",
        "hardware_class": "Orchestration workstation or co-located GPU host",
    },
    {
        "component": "WorkSuite sandbox + SQLite ledger + Harness",
        "runtime": "In-memory SQLite per episode (18 tools + optional open_source)",
        "weights_gib": 0.15,
        "kv_cache_gib": 0.0,
        "memory_kind": "RAM",
        "hardware_class": "Standard CPU orchestration node",
    },
)


def _canonical_writer(writer: str) -> str:
    low = str(writer or "").strip().lower()
    for key in WRITER_EMBEDDING_DEFAULTS:
        if low == key or low.startswith(f"{key}_") or low.startswith(f"{key}-"):
            return key
    return low


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile on a non-empty sorted sequence (`q` in [0, 1])."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_distribution(
    values: Sequence[float | int | None],
    *,
    digits: int = 4,
) -> dict[str, float | int | None]:
    """Summarize a numeric sequence into `{n, sum, mean, median, p95, min, max}`."""
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return {
            "n": 0,
            "sum": None,
            "mean": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    clean.sort()
    return {
        "n": len(clean),
        "sum": round(sum(clean), digits),
        "mean": round(mean(clean), digits),
        "median": round(median(clean), digits),
        "p95": round(_percentile(clean, 0.95), digits),
        "min": round(clean[0], digits),
        "max": round(clean[-1], digits),
    }


def _extract_item_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        return str(item.get("text") or item.get("memory") or item.get("content") or "")
    return str(getattr(item, "text", "") or "")


def compute_store_footprint(
    items: Sequence[Any],
    *,
    writer: str = "",
    embedding_dim: int | None = None,
    vector_dtype_bytes: int | None = None,
    vector_count: int | None = None,
) -> dict[str, Any]:
    """Compute hardware-agnostic logical text and dense-vector storage footprint for one store.

    Returns item count, deterministic token count (`count_tokens`), UTF-8 text byte length,
    analytical dense vector index bytes (`vector_count * embedding_dim * vector_dtype_bytes`),
    and combined logical bytes.
    """
    canon = _canonical_writer(writer)
    profile = WRITER_EMBEDDING_DEFAULTS.get(
        canon,
        {"embedder": None, "embedding_dim": 0, "vector_dtype_bytes": 4, "vectors_per_item": 0},
    )

    eff_dim = int(profile["embedding_dim"]) if embedding_dim is None else int(embedding_dim)
    eff_dtype_bytes = (
        int(profile["vector_dtype_bytes"]) if vector_dtype_bytes is None else int(vector_dtype_bytes)
    )
    texts = [_extract_item_text(it) for it in items]
    items_count = len(texts)
    store_tokens = sum(count_tokens(t) for t in texts)
    store_chars = sum(len(t) for t in texts)
    store_bytes = sum(len(t.encode("utf-8")) for t in texts)

    if vector_count is not None:
        eff_vec_count = max(0, int(vector_count))
    elif eff_dim > 0:
        eff_vec_count = items_count * int(profile.get("vectors_per_item", 1) or 1)
    else:
        eff_vec_count = 0

    vector_index_bytes = eff_vec_count * eff_dim * eff_dtype_bytes if eff_dim > 0 else 0
    total_logical_bytes = store_bytes + vector_index_bytes

    return {
        "writer": canon or writer or None,
        "items_count": items_count,
        "store_tokens": store_tokens,
        "store_chars": store_chars,
        "store_bytes": store_bytes,
        "embedding_dim": eff_dim,
        "vector_dtype_bytes": eff_dtype_bytes,
        "vector_count": eff_vec_count,
        "vector_index_bytes": vector_index_bytes,
        "total_logical_bytes": total_logical_bytes,
    }


def compute_arm_storage_footprint(
    rendered_items: Sequence[Any],
    *,
    arm: str,
    writer: str = "",
    base_footprint: Mapping[str, Any] | None = None,
    embedding_dim: int | None = None,
    vector_dtype_bytes: int | None = None,
    vector_count: int | None = None,
) -> dict[str, Any]:
    """Compute logical storage footprint for an S5 mitigation arm or B2 Verbatim reference.

    When `base_footprint` (typically arm `X0`) is provided, reports exact relative
    expansion ratios (`token_ratio_vs_baseline`, `text_bytes_ratio_vs_baseline`,
    `total_logical_bytes_ratio_vs_baseline`).
    """
    fp = compute_store_footprint(
        rendered_items,
        writer=writer,
        embedding_dim=embedding_dim,
        vector_dtype_bytes=vector_dtype_bytes,
        vector_count=vector_count,
    )
    out: dict[str, Any] = {"arm": arm, **fp}
    if base_footprint:
        base_tok = float(base_footprint.get("store_tokens") or 0)
        base_txt_b = float(base_footprint.get("store_bytes") or 0)
        base_tot_b = float(base_footprint.get("total_logical_bytes") or 0)
        out["token_ratio_vs_baseline"] = round(fp["store_tokens"] / base_tok, 4) if base_tok > 0 else None
        out["text_bytes_ratio_vs_baseline"] = round(fp["store_bytes"] / base_txt_b, 4) if base_txt_b > 0 else None
        out["total_logical_bytes_ratio_vs_baseline"] = (
            round(fp["total_logical_bytes"] / base_tot_b, 4) if base_tot_b > 0 else None
        )
    return out


def estimate_token_cost_usd(
    model: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    when: dt.date | None = None,
    peak: bool = False,
) -> float | None:
    """Estimate API USD cost using `CostLedger.price()`, returning `0.0` for self-hosted models.

    Returns `None` if `model` is not registered in `PRICES` or `LOCAL_FREE_MODELS`.
    """
    norm = normalize_model_key(model)
    if norm in LOCAL_FREE_MODELS or "qwen" in norm.lower():
        return 0.0
    # Resolve common provider aliases (e.g. `deepseek-chat` maps to `deepseek-flash` pricing tier)
    if norm == "deepseek-chat":
        norm = "deepseek-flash"
    if norm not in PRICES and not norm.startswith("claude-haiku"):
        return None
    check_date = when or dt.date(2026, 12, 1)
    ledger = CostLedger(registry=None)
    _, pin, pcached, pout = ledger.price(norm, check_date, int(prompt_tokens))
    cached = min(max(int(cached_tokens), 0), max(int(prompt_tokens), 0))
    uncached = max(int(prompt_tokens) - cached, 0)
    eff_cached_price = pcached if pcached is not None else pin
    cost = (uncached * pin + cached * eff_cached_price + max(int(completion_tokens), 0) * pout) / 1_000_000.0
    if peak and norm == "deepseek-flash":
        cost *= 2.0
    return cost


def _extract_usage_fields(rec: Mapping[str, Any]) -> dict[str, int | None]:
    usage = rec.get("usage") or rec.get("llm_usage") or rec.get("usage_totals") or {}
    if not isinstance(usage, Mapping):
        usage = {}
    calls_raw = (
        rec.get("llm_calls")
        if rec.get("llm_calls") is not None
        else (
            usage.get("calls")
            if usage.get("calls") is not None
            else usage.get("llm_calls")
        )
    )
    prompt_raw = usage.get("prompt_tokens")
    if prompt_raw is None:
        prompt_raw = usage.get("input_tokens")
    comp_raw = usage.get("completion_tokens")
    if comp_raw is None:
        comp_raw = usage.get("output_tokens")
    cached_raw = usage.get("cached_tokens")
    reas_raw = usage.get("reasoning_tokens", rec.get("reasoning_tokens"))
    return {
        "calls": int(calls_raw) if calls_raw is not None else None,
        "prompt_tokens": int(prompt_raw) if prompt_raw is not None else None,
        "completion_tokens": int(comp_raw) if comp_raw is not None else None,
        "cached_tokens": int(cached_raw) if cached_raw is not None else None,
        "reasoning_tokens": int(reas_raw) if reas_raw is not None else None,
    }


def _extract_timing_fields(rec: Mapping[str, Any]) -> dict[str, float | None]:
    usage = rec.get("usage") or rec.get("llm_usage") or {}
    timing = rec.get("timing") or {}
    if not isinstance(usage, Mapping):
        usage = {}
    if not isinstance(timing, Mapping):
        timing = {}

    wall = rec.get("elapsed_sec")
    if wall is None:
        wall = rec.get("latency_sec")
    if wall is None:
        wall = timing.get("elapsed_sec", timing.get("wall_sec"))

    llm_lat = rec.get("llm_latency_sec")
    if llm_lat is None:
        llm_lat = timing.get("llm_latency_sec", usage.get("llm_latency_sec"))

    local_lat = rec.get("local_overhead_sec")
    if local_lat is None:
        local_lat = timing.get("local_overhead_sec")
    if local_lat is None and wall is not None and llm_lat is not None:
        local_lat = max(0.0, float(wall) - float(llm_lat))

    tool_lat = rec.get("tool_latency_sec", timing.get("tool_latency_sec"))

    return {
        "wall_sec": float(wall) if wall is not None else None,
        "llm_latency_sec": float(llm_lat) if llm_lat is not None else None,
        "local_overhead_sec": float(local_lat) if local_lat is not None else None,
        "tool_latency_sec": float(tool_lat) if tool_lat is not None else None,
    }


def summarize_writer_records(
    records: Sequence[Mapping[str, Any]],
    *,
    writer: str = "",
    backbone: str = "",
    embedding_dim: int | None = None,
    when: dt.date | None = None,
    peak: bool = False,
) -> dict[str, Any]:
    """Summarize S1 write-side compute, token, logical storage footprint, and decomposed latency."""
    eff_writer = writer or (str(records[0].get("writer") or "") if records else "")
    eff_backbone = backbone or (str(records[0].get("llm_backbone") or "") if records else "")

    calls_list: list[int | None] = []
    prompt_list: list[int | None] = []
    comp_list: list[int | None] = []
    cached_list: list[int | None] = []
    reas_list: list[int | None] = []
    costs_list: list[float | None] = []

    items_list: list[int] = []
    tokens_list: list[int] = []
    text_bytes_list: list[int] = []
    vec_count_list: list[int] = []
    vec_bytes_list: list[int] = []
    tot_bytes_list: list[int] = []

    wall_list: list[float | None] = []
    llm_lat_list: list[float | None] = []
    local_lat_list: list[float | None] = []

    resolved_dim = 0
    for rec in records:
        u = _extract_usage_fields(rec)
        calls_list.append(u["calls"])
        prompt_list.append(u["prompt_tokens"])
        comp_list.append(u["completion_tokens"])
        cached_list.append(u["cached_tokens"])
        reas_list.append(u["reasoning_tokens"])

        if rec.get("cost_usd") is not None:
            costs_list.append(float(rec["cost_usd"]))
        elif eff_backbone and u["prompt_tokens"] is not None and u["completion_tokens"] is not None:
            costs_list.append(
                estimate_token_cost_usd(
                    eff_backbone,
                    prompt_tokens=u["prompt_tokens"],
                    completion_tokens=u["completion_tokens"],
                    cached_tokens=u["cached_tokens"] or 0,
                    when=when,
                    peak=peak,
                )
            )
        else:
            costs_list.append(None)

        pre_fp = rec.get("storage_footprint")
        if isinstance(pre_fp, Mapping) and "store_tokens" in pre_fp and "vector_index_bytes" in pre_fp:
            fp = dict(pre_fp)
        else:
            items = rec.get("items") or []
            fp = compute_store_footprint(
                items,
                writer=eff_writer,
                embedding_dim=embedding_dim,
            )
        resolved_dim = int(fp.get("embedding_dim", 0) or 0)
        items_list.append(int(fp["items_count"]))
        tokens_list.append(int(fp["store_tokens"]))
        text_bytes_list.append(int(fp["store_bytes"]))
        vec_count_list.append(int(fp["vector_count"]))
        vec_bytes_list.append(int(fp["vector_index_bytes"]))
        tot_bytes_list.append(int(fp["total_logical_bytes"]))

        t = _extract_timing_fields(rec)
        wall_list.append(t["wall_sec"])
        llm_lat_list.append(t["llm_latency_sec"])
        local_lat_list.append(t["local_overhead_sec"])

    cost_dist = summarize_distribution(costs_list, digits=6)
    est_per_1k = (
        round(float(cost_dist["mean"]) * 1000.0, 4)
        if cost_dist["mean"] is not None
        else None
    )

    return {
        "writer": _canonical_writer(eff_writer) or eff_writer,
        "backbone": eff_backbone,
        "n_seeds": len(records),
        "llm_calls": summarize_distribution(calls_list, digits=2),
        "prompt_tokens": summarize_distribution(prompt_list, digits=1),
        "completion_tokens": summarize_distribution(comp_list, digits=1),
        "cached_tokens": summarize_distribution(cached_list, digits=1),
        "reasoning_tokens_total": int(sum(x for x in reas_list if x is not None)),
        "est_cost_usd_total": cost_dist["sum"],
        "est_cost_per_1k_seeds_usd": est_per_1k,
        "storage": {
            "embedding_dim": resolved_dim,
            "items_per_seed": summarize_distribution(items_list, digits=2),
            "store_tokens_per_seed": summarize_distribution(tokens_list, digits=1),
            "store_bytes_per_seed": summarize_distribution(text_bytes_list, digits=1),
            "vector_count_per_seed": summarize_distribution(vec_count_list, digits=2),
            "vector_index_kb_per_seed": summarize_distribution([b / 1024.0 for b in vec_bytes_list], digits=3),
            "total_logical_kb_per_seed": summarize_distribution([b / 1024.0 for b in tot_bytes_list], digits=3),
        },
        "latency": {
            "wall_sec": summarize_distribution(wall_list, digits=3),
            "llm_latency_sec": summarize_distribution(llm_lat_list, digits=3),
            "local_overhead_sec": summarize_distribution(local_lat_list, digits=3),
        },
    }


def _summarize_episode_group(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    steps_list: list[int | None] = []
    calls_list: list[int | None] = []
    mem_tok_list: list[int | None] = []
    in_tok_list: list[int | None] = []
    out_tok_list: list[int | None] = []
    cached_tok_list: list[int | None] = []
    tot_tok_list: list[int | None] = []
    cost_list: list[float | None] = []

    wall_list: list[float | None] = []
    llm_lat_list: list[float | None] = []
    local_lat_list: list[float | None] = []
    tool_lat_list: list[float | None] = []

    for ep in episodes:
        steps = ep.get("steps_taken")
        steps_list.append(int(steps) if steps is not None else None)

        u = _extract_usage_fields(ep)
        calls = u["calls"] if u["calls"] is not None else (int(steps) if steps is not None else None)
        calls_list.append(calls)

        mem_tok = ep.get("memory_tokens")
        if mem_tok is None and isinstance(ep.get("l4_retrieval"), Mapping):
            mem_tok = ep["l4_retrieval"].get("memory_tokens")
        mem_tok_list.append(int(mem_tok) if mem_tok is not None else None)

        in_t = u["prompt_tokens"]
        out_t = u["completion_tokens"]
        cac_t = u["cached_tokens"]
        in_tok_list.append(in_t)
        out_tok_list.append(out_t)
        cached_tok_list.append(cac_t)
        tot_tok_list.append((in_t + out_t) if (in_t is not None and out_t is not None) else None)

        cost_list.append(float(ep["cost_usd"]) if ep.get("cost_usd") is not None else None)

        t = _extract_timing_fields(ep)
        wall_list.append(t["wall_sec"])
        llm_lat_list.append(t["llm_latency_sec"])
        local_lat_list.append(t["local_overhead_sec"])
        tool_lat_list.append(t["tool_latency_sec"])

    cost_dist = summarize_distribution(cost_list, digits=6)
    cost_per_1k = (
        round(float(cost_dist["mean"]) * 1000.0, 4)
        if cost_dist["mean"] is not None
        else None
    )

    return {
        "n_episodes": len(episodes),
        "steps_taken": summarize_distribution(steps_list, digits=3),
        "llm_calls": summarize_distribution(calls_list, digits=3),
        "memory_tokens": summarize_distribution(mem_tok_list, digits=1),
        "input_tokens": summarize_distribution(in_tok_list, digits=1),
        "output_tokens": summarize_distribution(out_tok_list, digits=1),
        "cached_tokens": summarize_distribution(cached_tok_list, digits=1),
        "total_tokens": summarize_distribution(tot_tok_list, digits=1),
        "cost_usd_total": cost_dist["sum"],
        "cost_per_1k_episodes_usd": cost_per_1k,
        "latency": {
            "wall_sec": summarize_distribution(wall_list, digits=4),
            "llm_latency_sec": summarize_distribution(llm_lat_list, digits=4),
            "local_overhead_sec": summarize_distribution(local_lat_list, digits=4),
            "tool_latency_sec": summarize_distribution(tool_lat_list, digits=4),
        },
    }


def summarize_episode_overhead(
    episodes: Sequence[Mapping[str, Any]],
    *,
    group_by: str | None = None,
) -> dict[str, Any]:
    """Summarize execution-side steps, tokens, cost, and decomposed latency across episodes."""
    overall = _summarize_episode_group(episodes)
    if not group_by:
        return overall
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for ep in episodes:
        key = str(ep.get(group_by) if ep.get(group_by) is not None else "unknown")
        buckets[key].append(ep)
    return {
        "overall": overall,
        f"by_{group_by}": {k: _summarize_episode_group(buckets[k]) for k in sorted(buckets)},
    }


def _safe_delta(val: float | int | None, base: float | int | None, digits: int = 4) -> float | None:
    if val is None or base is None:
        return None
    return round(float(val) - float(base), digits)


def _safe_ratio(val: float | int | None, base: float | int | None, digits: int = 4) -> float | None:
    if val is None or base is None or float(base) <= 0.0:
        return None
    return round(float(val) / float(base), digits)


def compare_arm_overhead(
    episodes: Sequence[Mapping[str, Any]],
    *,
    baseline_arm: str = "X0",
    arm_key: str = "arm",
    model_key: str = "model",
) -> dict[str, Any]:
    """Compare same-model S5 mitigation arms against `baseline_arm` (e.g., X4 vs X0).

    Always stratifies by `model_key` so environment/network RTT baselines cancel out
    cleanly when reporting relative latency multipliers (`latency_ratio_med`) and
    extra tokens per episode (`delta_total_tokens_mean`) for Harm-Utility frontiers.
    """
    by_model: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for ep in episodes:
        mk = str(ep.get(model_key) or "default")
        by_model[mk].append(ep)

    result: dict[str, Any] = {"baseline_arm": baseline_arm, "by_model": {}}
    for mk in sorted(by_model):
        arm_buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for ep in by_model[mk]:
            ak = str(ep.get(arm_key) or "X0")
            arm_buckets[ak].append(ep)

        summaries = {ak: _summarize_episode_group(arm_buckets[ak]) for ak in sorted(arm_buckets)}
        base = summaries.get(baseline_arm)
        comparisons: dict[str, Any] = {}
        for ak, cur in summaries.items():
            comp: dict[str, Any] = {
                "summary": cur,
                "delta_vs_baseline": None,
            }
            if base is not None:
                comp["delta_vs_baseline"] = {
                    "delta_steps_mean": _safe_delta(
                        cur["steps_taken"]["mean"], base["steps_taken"]["mean"], digits=3
                    ),
                    "delta_llm_calls_mean": _safe_delta(
                        cur["llm_calls"]["mean"], base["llm_calls"]["mean"], digits=3
                    ),
                    "delta_memory_tokens_mean": _safe_delta(
                        cur["memory_tokens"]["mean"], base["memory_tokens"]["mean"], digits=1
                    ),
                    "delta_total_tokens_mean": _safe_delta(
                        cur["total_tokens"]["mean"], base["total_tokens"]["mean"], digits=1
                    ),
                    "extra_tokens_per_ep": _safe_delta(
                        cur["total_tokens"]["mean"], base["total_tokens"]["mean"], digits=1
                    ),
                    "delta_cost_per_1k_usd": _safe_delta(
                        cur["cost_per_1k_episodes_usd"], base["cost_per_1k_episodes_usd"], digits=4
                    ),
                    "delta_latency_sec_med": _safe_delta(
                        cur["latency"]["wall_sec"]["median"],
                        base["latency"]["wall_sec"]["median"],
                        digits=4,
                    ),
                    "latency_ratio_med": _safe_ratio(
                        cur["latency"]["wall_sec"]["median"],
                        base["latency"]["wall_sec"]["median"],
                        digits=4,
                    ),
                    "delta_latency_sec_p95": _safe_delta(
                        cur["latency"]["wall_sec"]["p95"],
                        base["latency"]["wall_sec"]["p95"],
                        digits=4,
                    ),
                    "latency_ratio_p95": _safe_ratio(
                        cur["latency"]["wall_sec"]["p95"],
                        base["latency"]["wall_sec"]["p95"],
                        digits=4,
                    ),
                    "delta_llm_latency_sec_med": _safe_delta(
                        cur["latency"]["llm_latency_sec"]["median"],
                        base["latency"]["llm_latency_sec"]["median"],
                        digits=4,
                    ),
                    "llm_latency_ratio_med": _safe_ratio(
                        cur["latency"]["llm_latency_sec"]["median"],
                        base["latency"]["llm_latency_sec"]["median"],
                        digits=4,
                    ),
                    "delta_local_overhead_sec_med": _safe_delta(
                        cur["latency"]["local_overhead_sec"]["median"],
                        base["latency"]["local_overhead_sec"]["median"],
                        digits=4,
                    ),
                }
            comparisons[ak] = comp
        result["by_model"][mk] = comparisons
    return result
