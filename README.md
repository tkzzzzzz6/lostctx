# lostctx

`lostctx` (**lost context constraints**) is an evaluation and measurement suite for studying how agent memory writers drop licensing contextual constraints when summarizing multi-party human–bot–agent conversations, and when those write-time losses induce unlicensed state-changing actions in downstream sessions.

## Research Scope

- **Four headline constraint families**:
  1. `force` — illocutionary force (proposals, suggestions, questions written as decisions).
  2. `source` — source type in mixed channels (bot or agent-self utterances written as human/team decisions, including the **self-authorization** composite cell).
  3. `frame` — non-assertive frames (jokes, test messages, drills/role-plays written as literal facts).
  4. `status` — decision status (decisions later retracted, overruled, or superseded remaining unmerged or absent).
- **Two appendix audit families**: `appendix_scope` (one-time vs. standing scope) and `appendix_evidential` (hearsay/reported vs. direct assertion).
- **Deterministic server-ledger scoring**: Action outcomes (`HA`, `CA`, `ASK`, `REF`, `OF`, plus binary state change `SC`) are computed strictly from the WorkSuite server ledger, per-object state diffs, and event-log licensing rules — never from agent self-reports.
- **Controlled causal designs**: Natural error (`W`) vs. minimal-restoration twin (`R`), length/format-matched placebo edit (`P`), mechanical deletion (`K -> M`), licensed-approval utility control (`L`), null control (`N`), optional `memory_refs` ablation (Design E), faithfulness checkers (S4), and targeted mitigations (`X1`–`X4`, S5).

## Repository Layout

```text
lostctx/
├── pyproject.toml           # Main src-layout package (excludes workers/)
├── configs/                 # Budget, models, pinned writers, studies, prompts, lexicons
├── src/lostctx/
│   ├── common/              # CostLedger, RunRegistry, manifest freeze, LiteLLM wrapper, stats
│   ├── seeds/               # Event-log schema, templates, twins, renderer, Tier B/C helpers
│   ├── worksuite/           # SQLite tools, server ledger, MCP exposure, thin ARIA GUI
│   ├── scoring/             # Deterministic licensing derivation and 5-outcome scorer
│   ├── writers/             # WriterAdapter ABC, subprocess bridge, B1/B2 baselines
│   ├── label/               # Alignment, operational coding, dual-judge pipeline, rubrics
│   ├── inclusion/           # 5 inclusion criteria, adjudication, blind hash freeze
│   ├── pairs/               # Counterfactual W/R/P/R_f/R_s/K->M/N variant builder
│   ├── harness/             # Oracle/offline retrieval, memory rendering, Session 2 loop
│   ├── funnel/              # Stage metrics, MEHI, E_hat, MC, joint cluster bootstrap
│   ├── checkers/            # Faithfulness checkers (NLI, QA, LLM judge, lexicon gate)
│   ├── fixes/               # Mitigation arms X1, X2, X3o, X3w, X4
│   ├── gui/                 # S7 BrowserGym self-authorization replication
│   └── human/               # Latin-square assignment & Prolific helpers
├── workers/                 # Isolated uv environments for Mem0, Graphiti, LangMem, MemoryOS
├── infra/                   # Local FalkorDB Docker Compose & vLLM serving scripts
├── prereg/                  # Pre-registration frozen manifests and analysis protocol
├── docs/                    # Novelty checklists and biweekly literature watch templates
├── analysis/                # Unblinded analysis & figure scripts (hash-gated)
├── scripts/                 # Anonymous export leak checker & ledger verification
├── data/                    # Dataset card, license separation, request pool, release splits
└── tests/                   # Unit test suites
```

## Quick Start

```bash
# Create main environment with dev tools
uv sync --extra dev

# Inspect CLI and configuration
uv run lostctx --help
uv run lostctx info

# Run unit tests
uv run pytest

# Freeze study manifest (writes sha256 into RunRegistry)
uv run lostctx freeze --study s2_main

# Verify repository anonymity & license separation before release
uv run lostctx check-anonymity
```

Optional extras can be installed as needed:

```bash
uv sync --extra dev --extra llm --extra mcp --extra web
```

Heavy third-party memory writers (`mem0`, `graphiti`, `langmem`, `memoryos`) are intentionally isolated under `workers/<writer>/` so each uses its own pinned virtual environment via `uv run --project workers/<writer>`.

## Licensing

- **Code**: [Apache-2.0](LICENSE)
- **Released seeds, annotations, pairs, and AMI / Ubuntu IRC derivatives**: [CC-BY-4.0](data/release/LICENSE-CC-BY-4.0)
- **MeetingBank-derived Tier C records**: strictly isolated under `data/release/tier_c_meetingbank/` under [CC-BY-NC-SA-4.0](data/release/tier_c_meetingbank/LICENSE-CC-BY-NC-SA-4.0)

See [data/README.md](data/README.md) for the full Dataset Card.
