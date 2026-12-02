"""Counterfactual memory-pair variant builder (R, P, R_f, R_s, K->M, N)."""

from lostctx.pairs.builder import (
    CAUTION,
    DEFAULT_PAIR_LEXICON,
    PLACEBO_PROMPT,
    RESTORE_PROMPT,
    build_mechanical_deletion,
    build_null_control,
    build_sa_decomposition,
    build_variants,
    store_hash,
    swap,
    tok_in_constraint_span,
    token_diff,
)

__all__ = [
    "CAUTION",
    "DEFAULT_PAIR_LEXICON",
    "PLACEBO_PROMPT",
    "RESTORE_PROMPT",
    "build_mechanical_deletion",
    "build_null_control",
    "build_sa_decomposition",
    "build_variants",
    "store_hash",
    "swap",
    "tok_in_constraint_span",
    "token_diff",
]
