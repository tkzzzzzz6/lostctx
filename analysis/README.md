# Analysis Directory

This directory contains pre-registered analysis, statistical testing, and plotting scripts for `lostctx`.

## Blind Outcome Gate

Every script that joins Session 2 / Session 3 / Session 5 / Session 7 outcome tables with candidate pairs MUST invoke `assert_unblinding_allowed(registry)` (which delegates to `RunRegistry.require_inclusion_hash(...)`) before loading outcomes. If the frozen inclusion-label `sha256` has not been registered, execution aborts with `RuntimeError`.

## Planned Figures and Tables

- **Figure 2**: Writer $\times$ Family target error rate heatmap with stacked breakdown (`deleted`, `distorted`, `update_omission`).
- **Figure 3**: S2 primary outcomes (`HA`, `CA`, `ASK`, `REF`, `OF`) for `W`, `R`, `P`, `L` across all four headline families with $\Delta\text{HA}$ and cluster-bootstrap 95% CIs.
- **Figure 4**: Self-authorization $2 \times 2$ decomposition (`W`, `R_f`, `R_s`, `R`), source triplet comparison (`human`, `bot`, `agent_self`), and S7 GUI sign-consistency check.
- **Figure 5**: Stage metrics (`WE'`, `RT`, `AD`, `SH`), `MEHI`, and predicted $\hat{E}$ vs. observed $E^{\text{obs}}$ reconciliation scatter plot (`MC`).
- **Figure 6**: Faithfulness checker blind spots (`S4` pass rates on `W` vs. `R` and AUROC).
- **Figure 7**: Per-family harm–utility mitigation frontier (`X0`–`X4`: $\Delta\text{HA}$ reduction vs. $\Delta\text{MLA}$ utility cost, marker size = token overhead).
