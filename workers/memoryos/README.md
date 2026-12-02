# Isolated MemoryOS Worker (`commit 587ed77`)

- **Upstream commit**: `BAI-LAB/MemoryOS@587ed77` (Apache-2.0, `memoryos-pypi/`)
- **Why isolated**: MemoryOS ships from its upstream git subdirectory with its own embedding/FAISS/OpenAI dependencies and 3-tier local file layout (short-, mid-, and long-term memory).

## Setup

```bash
cd workers/memoryos
uv sync
uv pip install "git+https://github.com/BAI-LAB/MemoryOS.git@587ed77#subdirectory=memoryos-pypi"
```

## Notes

- Ingests each rendered chat window by packing `user_input = "\n".join(window["lines"])`, `agent_response = "(noted)"`, and `timestamp = window["ts_last"]` into `add_memory(...)`.
- Maintains a lightweight provenance sidecar mapping ingested windows so every exported short/mid/long-term item includes non-empty `window_ids`.
- Exports items across short-term, mid-term, and long-term memory tiers annotated with `meta.tier`.

## CLI Protocol

```bash
uv run --project workers/memoryos python worker.py ingest --input in.json --output out.json
uv run --project workers/memoryos python worker.py search --input in.json --output out.json
uv run --project workers/memoryos python worker.py export --input in.json --output out.json
```
