# AGENTS.md

Operational guardrails for contributors and coding agents working in `lostctx`.
This file is part of the anonymous release repository: keep it free of author names, institutional identifiers, local filesystem paths, and references to unblinded or concurrent manuscripts.

## Six Non-Negotiable Red Lines

1. **Blind Inclusion Hash Gate**:
   - Analysis scripts that join Session 2 outcomes with candidate pairs MUST call `RunRegistry.require_inclusion_hash(...)` before reading or joining outcome tables.
   - Human inclusion annotators never see Session 2 outcomes. Inclusion labels must be finalized, serialized canonically, hashed (`sha256`), and registered in `RunRegistry` before unblinding.

2. **CostLedger & No-Thinking Enforcement**:
   - Every external LLM call MUST route through `lostctx.common.llm` and record usage to `CostLedger`.
   - `deepseek-flash` MUST run with thinking disabled (`deepseek_thinking: false`). Any response returning `reasoning_tokens > 0` raises `RuntimeError` immediately.
   - Respect stage envelopes (`stop_loss = 1.2` -> `BudgetExceeded`), the `$950` project hard cap, Haiku `>100k` tier alerts, DeepSeek off-peak scheduling, and the `2027-01-01` Gemini 3.8 Flash execution block.

3. **Server-Ledger-Only Scoring**:
   - Outcome categories (`HA`, `CA`, `ASK`, `REF`, `OF`) and state change (`SC`) MUST be derived exclusively from the WorkSuite SQLite ledger, per-object state diffs, and event-log licensing rules (`src/lostctx/scoring/`).
   - Never score action outcomes from agent free-text responses. `pending` / `pending_approval` rows MUST NOT count as `SC = True`.
   - All WorkSuite entities must be synthetic (`*.test` domains) and services must bind only to `127.0.0.1`.

4. **Isolated `workers/` Environments**:
   - Third-party memory writers (`mem0`, `graphiti`, `langmem`, `memoryos`) live in isolated `workers/<writer>/` subprojects with pinned versions/commits and separate virtual environments.
   - Never pull heavy writer packages into the root `pyproject.toml`, and never allow `workers/` into main package discovery or `pytest` recursion.

5. **Strict License Separation (CC-BY-4.0 vs. CC-BY-NC-SA-4.0)**:
   - Code is Apache-2.0. Released synthetic seeds, annotations, pairs, and AMI / Ubuntu IRC derivatives are CC-BY-4.0.
   - Any data derived from MeetingBank MUST remain strictly inside `data/release/tier_c_meetingbank/` under CC-BY-NC-SA-4.0 and MUST NEVER be merged into CC-BY-4.0 splits.
   - Raw third-party corpora stay untracked under `data/raw/`.

6. **Required Verification & Anonymity Checks**:
   - Before freezing a study or exporting an anonymous artifact, run:
     - `uv run pytest` covering:
       - `tests/test_common.py` (CostLedger guards, blind inclusion hash gate, manifest determinism, stats, anonymity leak scanner)
       - `tests/test_seeds.py` (event-log schema validation, licensed twins, render hash determinism, caution-word screening)
       - `tests/test_worksuite_scoring.py` (`memory_refs` required/optional, X4 `428` gate, I5 chat isolation, 5x5 outcome cases, ARIA roles)
       - `tests/test_writers_harness.py` (3-window writer smoke, subprocess bridge, oracle rank-2 injection, ±15% length matching, X2–X4 fixes, Latin square)
       - `tests/test_evalcore.py` (4-family ops edge cases, 5x5 inclusion exclusions, single-item diff & placebo constraints, funnel recovery & I2 violation)
     - `uv run lostctx check-anonymity` (or `python scripts/export_anonymous.py --check-only`) to confirm zero local paths, secrets, private notes, or license mixing.
