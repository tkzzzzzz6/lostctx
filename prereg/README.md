# Pre-Registration & Frozen Manifests

This directory stores timestamped pre-registration artifacts committed before running each experimental phase (§14.13, §15.5).

## Pre-Registration Milestones

1. **S0 Pilot Criteria (`G1`)**: Frozen before running S0 (`configs/studies/s0_pilot.yaml`), specifying natural error rate (`G1-a`), inclusion yield (`G1-b`), counterfactual consequence (`G1-c`), licensed-action utility (`G1-d`), and engineering/annotation reliability (`G1-e`).
2. **S2–S5 Main Protocol (`G2`)**: Frozen after S1 snapshot freeze and before S2 begins, committing:
   - Primary hypothesis family (Holm-Bonferroni, familywise $\alpha = 0.05$, 8 tests): `H1`, `H2`, `H3`, `H4`, `H5`, `H6a`, `H6b`, `H6c`.
   - Secondary hypothesis family (Holm-Bonferroni, familywise $\alpha = 0.05$, 13 tests): `H7` (TOST $\pm 10$ pp), `H8` (TOST $\pm 5$ pp), `H9`, `H10`, `H11`, `H12a–e`, `H13`, `H14`, `H15` (TOST $\pm 10$ pp).
   - Exploratory analyses (`EX1`–`EX14`), reported with point estimates and confidence intervals without significance claims.
   - Pre-registered decomposition adequacy criterion: for a `(family, writer, model)` cell, `MC = EH_obs / E_hat` has 95% joint cluster-bootstrap CI containing `1.0` AND median point estimate within `[0.5, 2.0]`.
3. **Blind Inclusion Hash Freeze**: Before unblinding or joining Session 2 outcomes, `lostctx.inclusion.freeze` serializes adjudicated inclusion labels, computes their canonical `sha256`, commits the hash here, and registers it in `RunRegistry`.
4. **Conditional Human Baseline (`EX9`)**: Committed prior to launch only if `CostLedger.baseline_allowed(forecast_remaining)` evaluates `True` at `G3`.

## Freezing a Study Manifest

```bash
uv run lostctx freeze --study s2_main --output prereg/s2_main.manifest.json --registry runs/registry.sqlite
```

All executed conditions are reported in the paper without selective omission.
