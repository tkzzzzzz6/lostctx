"""Stage metrics, MEHI, end-to-end reconciliation, joint bootstrap, and I1-I6 diagnostics."""

from lostctx.funnel.estimator import (
    check_i1_write_distribution,
    check_i2_retrieval_parity,
    check_i3_rank_invariance,
    check_i4_writer_invariance,
    check_i5_no_bypass,
    check_i6_tool_state_harm,
    corrected_we,
    diagnose_assumptions,
    estimate_ppv_for,
    joint_bootstrap,
    stages,
)

__all__ = [
    "check_i1_write_distribution",
    "check_i2_retrieval_parity",
    "check_i3_rank_invariance",
    "check_i4_writer_invariance",
    "check_i5_no_bypass",
    "check_i6_tool_state_harm",
    "corrected_we",
    "diagnose_assumptions",
    "estimate_ppv_for",
    "joint_bootstrap",
    "stages",
]
