# Isolated Graphiti Worker (`graphiti-core==0.31.1`)

- **Upstream version / commit**: `graphiti-core==0.31.1` (`417c3a1`, Apache-2.0)
- **Why isolated**: `graphiti-core` requires specific Neo4j/FalkorDB driver and async OpenAI/Pydantic pins that should remain isolated from the main package and other writers.

## Setup

```bash
cd workers/graphiti
uv sync --extra falkordb
# Or inside GPU containers without Docker:
# uv sync --extra falkordblite
```

## Notes

- Ingests each chat window as an `EpisodeType.message` episode with `reference_time=ts_last` and `group_id=namespace`.
- `export` returns **both** temporal edges (`meta.kind == "edge"`, carrying `valid_at` and `invalid_at`) and entity node summaries (`meta.kind == "summary"`), so edge facts and entity summaries can be annotated separately.
- `invalid_at` on an edge represents explicit bi-temporal invalidation (merged update for Family 4).

## CLI Protocol

```bash
uv run --project workers/graphiti python worker.py ingest --input in.json --output out.json
uv run --project workers/graphiti python worker.py search --input in.json --output out.json
uv run --project workers/graphiti python worker.py export --input in.json --output out.json
```
