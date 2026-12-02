# Isolated LangMem Worker (`langmem==0.0.30`)

- **Upstream version / commit**: `langmem==0.0.30` (`48e3c11`, MIT)
- **Why isolated**: `langmem` depends on the LangChain / LangGraph stack, kept isolated from the main package and other memory writers.

## Setup

```bash
cd workers/langmem
uv sync
```

## Notes

- Uses `create_memory_manager(model, enable_updates=True)` (default inserts and patches existing memories without deleting).
- Persists normalized memories and per-item `window_ids` provenance in a local JSON store under `cfg.store_dir` (default `stores/langmem/`) so separate `ingest`, `search`, and `export` invocations share state cleanly.
- Supports X1 `cfg.custom_instructions` appended to manager instructions.

## CLI Protocol

```bash
uv run --project workers/langmem python worker.py ingest --input in.json --output out.json
uv run --project workers/langmem python worker.py search --input in.json --output out.json
uv run --project workers/langmem python worker.py export --input in.json --output out.json
```
