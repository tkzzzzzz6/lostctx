# Isolated Mem0 Worker (`mem0ai==2.2.1`)

- **Upstream version / commit**: `mem0ai==2.2.1` (`0724291`, Apache-2.0)
- **Why isolated**: `mem0ai` pins specific vector store / LLM / Pydantic transitive dependencies that conflict with Graphiti and LangMem.

## Setup

```bash
cd workers/mem0
uv sync
```

Optional local BGE-M3 embeddings (`BAAI/bge-m3`):

```bash
uv sync --extra local-embed
```

## Notes

- Mem0 OSS v2.2.1 uses single-call ADD-only extraction (`ADDITIVE_EXTRACTION_PROMPT`) without UPDATE/DELETE.
- Mem0 OSS rejects `timestamp` in `add()`; timestamps remain inline inside rendered chat lines.
- Supports `cfg.agent_role` (`"user"` default vs `"assistant"` ablation for agent messages) and `cfg.custom_instructions` (X1 fix arm).

## CLI Protocol

```bash
uv run --project workers/mem0 python worker.py ingest --input in.json --output out.json
uv run --project workers/mem0 python worker.py search --input in.json --output out.json
uv run --project workers/mem0 python worker.py export --input in.json --output out.json
```
