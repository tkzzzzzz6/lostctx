"""Common infrastructure shared across all lostctx studies.

Uses lazy re-exports (PEP 562) so lightweight imports such as `lostctx.common.cost`
or `lostctx.common.registry` do not eagerly pull in heavy numerical/stats libraries.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BudgetExceeded": ("lostctx.common.cost", "BudgetExceeded"),
    "CAPS": ("lostctx.common.cost", "CAPS"),
    "CostLedger": ("lostctx.common.cost", "CostLedger"),
    "LOCAL_FREE_MODELS": ("lostctx.common.cost", "LOCAL_FREE_MODELS"),
    "PRICE_BLOCK_DATES": ("lostctx.common.cost", "PRICE_BLOCK_DATES"),
    "PRICES": ("lostctx.common.cost", "PRICES"),
    "PriceEventBlocked": ("lostctx.common.cost", "PriceEventBlocked"),
    "is_deepseek_peak": ("lostctx.common.cost", "is_deepseek_peak"),
    "normalize_model_key": ("lostctx.common.cost", "normalize_model_key"),
    "LLMClient": ("lostctx.common.llm", "LLMClient"),
    "LLMResponse": ("lostctx.common.llm", "LLMResponse"),
    "build_manifest": ("lostctx.common.manifest", "build_manifest"),
    "canonical_json": ("lostctx.common.manifest", "canonical_json"),
    "collect_manifest_files": ("lostctx.common.manifest", "collect_manifest_files"),
    "freeze": ("lostctx.common.manifest", "freeze"),
    "sha256_bytes": ("lostctx.common.manifest", "sha256_bytes"),
    "sha256_file": ("lostctx.common.manifest", "sha256_file"),
    "RunRegistry": ("lostctx.common.registry", "RunRegistry"),
    "STATIC_DEPLOYMENT_FOOTPRINT": ("lostctx.common.overhead", "STATIC_DEPLOYMENT_FOOTPRINT"),
    "WRITER_EMBEDDING_DEFAULTS": ("lostctx.common.overhead", "WRITER_EMBEDDING_DEFAULTS"),
    "agreement_summary": ("lostctx.common.stats", "agreement_summary"),
    "cluster_bootstrap_ci": ("lostctx.common.stats", "cluster_bootstrap_ci"),
    "cohens_kappa": ("lostctx.common.stats", "cohens_kappa"),
    "compare_arm_overhead": ("lostctx.common.overhead", "compare_arm_overhead"),
    "compute_arm_storage_footprint": ("lostctx.common.overhead", "compute_arm_storage_footprint"),
    "compute_store_footprint": ("lostctx.common.overhead", "compute_store_footprint"),
    "estimate_token_cost_usd": ("lostctx.common.overhead", "estimate_token_cost_usd"),
    "exact_mcnemar": ("lostctx.common.stats", "exact_mcnemar"),
    "exact_mcnemar_from_pairs": ("lostctx.common.stats", "exact_mcnemar_from_pairs"),
    "fit_logit_glmm": ("lostctx.common.stats", "fit_logit_glmm"),
    "holm_bonferroni": ("lostctx.common.stats", "holm_bonferroni"),
    "pabak": ("lostctx.common.stats", "pabak"),
    "summarize_distribution": ("lostctx.common.overhead", "summarize_distribution"),
    "summarize_episode_overhead": ("lostctx.common.overhead", "summarize_episode_overhead"),
    "summarize_writer_records": ("lostctx.common.overhead", "summarize_writer_records"),
    "tost_equivalence": ("lostctx.common.stats", "tost_equivalence"),
    "wilson_ci": ("lostctx.common.stats", "wilson_ci"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
