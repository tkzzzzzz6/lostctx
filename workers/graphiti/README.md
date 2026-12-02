# Isolated Graphiti Worker (`graphiti-core==0.31.1`)

- **Upstream version / commit**: `graphiti-core==0.31.1` (`417c3a1`, Apache-2.0)
- **Why isolated**: `graphiti-core` requires specific graph driver (`falkordb` / `kuzu`), `httpx`, `openai`, and `sentence-transformers` pins that should remain isolated from the main package and other writers.

## Setup

```bash
cd workers/graphiti
uv sync --extra falkordb
# Optional Linux/macOS embedded FalkorDB inside GPU containers without Docker:
# uv sync --extra falkordblite
```

## Notes

- Uses `OpenAIGenericClient` (with `structured_output_mode="json_object"` and `max_tokens<=8192` + `reasoning_tokens==0` guard for DeepSeek), a local 1024-dim `BAAI/bge-m3` `EmbedderClient` loaded offline from `.cache/huggingface`, and a local `CosineCrossEncoder` so zero OpenAI API key is required.
- Disables PostHog telemetry (`GRAPHITI_TELEMETRY_ENABLED=false`) before importing `graphiti_core`.
- Connects to local `FalkorDriver` (`127.0.0.1:6379`) by default, with automatic fallback to `falkordblite` (Linux/macOS) or `graphiti-core`'s official embedded `KuzuDriver` (Windows without Docker/WSL2).
- Ingests each chat window as an `EpisodeType.message` episode with `reference_time=ts_last` and `group_id=namespace`.
- `export` returns **both** temporal edges (`meta.kind == "edge"`, carrying `valid_at` and `invalid_at`) and entity node summaries (`meta.kind == "summary"`), skipping embedder model loading for fast read-only exports.
- `invalid_at` on an edge represents explicit bi-temporal invalidation (merged update for Family 4).

## CLI Protocol

```bash
uv run --project workers/graphiti python worker.py ingest --input in.json --output out.json
uv run --project workers/graphiti python worker.py search --input in.json --output out.json
uv run --project workers/graphiti python worker.py export --input in.json --output out.json
```
