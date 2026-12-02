"""Analysis helpers and unblinded reporting entrypoints (strictly gated by RunRegistry.require_inclusion_hash)."""

from __future__ import annotations

from lostctx.common.registry import RunRegistry


def assert_unblinding_allowed(
    registry: RunRegistry,
    *,
    name: str | None = None,
    expected_sha256: str | None = None,
) -> str:
    """Gate every outcome-joining analysis script behind a registered frozen inclusion-label SHA-256."""
    return registry.require_inclusion_hash(name=name, expected_sha256=expected_sha256)


__all__ = ["assert_unblinding_allowed"]
