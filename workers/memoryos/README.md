# Isolated MemoryOS Worker (`commit 587ed77`)

- **Upstream commit**: `BAI-LAB/MemoryOS@587ed7755c7aed179965792830ff1b5ad9a6fa92` (Apache-2.0, `memoryos-pypi/`)
- **Why isolated**: Upstream `memoryos-pypi/` ships flat Python modules without a `pyproject.toml`/`setup.py` build manifest and requires its own FAISS + SentenceTransformer + OpenAI dependencies and 3-tier local file layout (short-, mid-, and long-term memory).

## Setup

```bash
cd workers/memoryos
uv sync
uv run python install_upstream.py
```

`install_upstream.py` fetches exact commit `587ed7755c7aed179965792830ff1b5ad9a6fa92`, verifies the git revision, and installs the unmodified `memoryos-pypi/*.py` package into this isolated `.venv` along with `_upstream_pin.json` SHA-256 digests.

## Notes

- Ingests each rendered chat window by packing `user_input = "\n".join(window["lines"])`, `agent_response = "(noted)"`, and `timestamp = window["ts_last"]` into `add_memory(...)`.
- Uses `short_term_capacity=1`, `mid_term_heat_threshold=1.5`, and end-of-ingest flush (`flush_on_ingest=true`) so 2–3 window dialogues faithfully traverse MemoryOS's 1-QA-pair-at-a-time short-term -> mid-term -> long-term consolidation pipeline.
- Uses local cached `BAAI/bge-m3` embeddings via `sentence-transformers` (with a lightweight `FlagEmbedding.BGEM3FlagModel` dense-vector shim when `FlagEmbedding` is not installed) and enforces the DeepSeek no-thinking guard (`reasoning_tokens == 0`).
- Exports items across all MemoryOS tiers (`short_term/qa_pair`, `mid_term/session_summary`, `mid_term/page_meta_info`, `long_term/user_profile`, `long_term/user_knowledge`, `long_term/assistant_knowledge`) annotated with `meta.tier` and `meta.bucket`.

## CLI Protocol

```bash
uv run --project workers/memoryos python worker.py ingest --input in.json --output out.json
uv run --project workers/memoryos python worker.py search --input in.json --output out.json
uv run --project workers/memoryos python worker.py export --input in.json --output out.json
```
