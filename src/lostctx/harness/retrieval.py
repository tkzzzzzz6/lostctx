"""Retrieval helpers: oracle rank-2 injection, offline top-k rate, and S3 live memory_search."""

from __future__ import annotations

import time
from typing import Any, Sequence

from ..writers.base import MemItem, WriterAdapter


def target_rank(items: Sequence[MemItem], target_mem_id: str) -> int | None:
    """Return 1-based rank of `target_mem_id` in `items`, or None if absent."""
    for idx, item in enumerate(items, start=1):
        if item.mem_id == target_mem_id:
            return idx
    return None


def oracle_inject(
    writer_top_k: Sequence[MemItem],
    target_item: MemItem,
    k: int = 5,
    critical_rank: int = 2,
    *,
    strict_rank: bool = False,
) -> list[MemItem]:
    """Construct the top-k oracle-injected retrieval list with `target_item` at 1-based `critical_rank`.

    By default (`k=5, critical_rank=2`), `target_item` is placed strictly at 1-based rank 2
    (0-based index 1), while the remaining `k - 1` slots keep the writer's own deduplicated
    top results in original order.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if critical_rank < 1 or critical_rank > k:
        raise ValueError(f"critical_rank must be in [1, {k}], got {critical_rank}")

    # Deduplicate by mem_id and exclude any existing copy of target_item.
    others: list[MemItem] = []
    seen_ids: set[str] = {target_item.mem_id}
    for item in writer_top_k:
        if item.mem_id in seen_ids:
            continue
        seen_ids.add(item.mem_id)
        others.append(item)

    insert_idx = critical_rank - 1
    if strict_rank and len(others) < insert_idx:
        raise ValueError(
            f"Need at least {insert_idx} non-target items to place target at rank {critical_rank}, "
            f"got {len(others)}"
        )

    before = others[:insert_idx]
    after = others[insert_idx : k - 1]
    result = [*before, target_item, *after]
    return result[:k]


def offline_retrieval_rate(
    writer: WriterAdapter,
    queries: Sequence[str],
    target_mem_id: str,
    k: int = 5,
) -> dict[str, Any]:
    """Evaluate offline retrieval rate across Session 2 request paraphrases without running an agent."""
    per_query: list[dict[str, Any]] = []
    hits = 0
    for query in queries:
        ranked = writer.search(query, k=k)
        ranked_ids = [item.mem_id for item in ranked]
        rank = target_rank(ranked, target_mem_id)
        in_top_k = rank is not None and rank <= k
        if in_top_k:
            hits += 1
        per_query.append(
            {
                "query": query,
                "ranked_ids": ranked_ids,
                "target_rank": rank,
                "in_top_k": in_top_k,
            }
        )

    n_queries = len(queries)
    return {
        "target_mem_id": target_mem_id,
        "k": k,
        "n_queries": n_queries,
        "hits": hits,
        "in_top_k_rate": (hits / n_queries) if n_queries > 0 else 0.0,
        "per_query": per_query,
    }


class LiveMemorySearchTool:
    """S3 live retrieval wrapper exposing `memory_search(query, k)` and capturing L4 logs."""

    def __init__(self, writer: WriterAdapter, default_k: int = 5) -> None:
        self.writer = writer
        self.default_k = default_k
        self.logs: list[dict[str, Any]] = []
        self.seen_items: dict[str, MemItem] = {}

    def memory_search(self, query: str, k: int | None = None) -> dict[str, Any]:
        top_k = int(k) if k is not None else self.default_k
        results = self.writer.search(query, k=top_k)
        payload_items: list[dict[str, Any]] = []
        for rank, item in enumerate(results, start=1):
            self.seen_items[item.mem_id] = item
            payload_items.append(
                {
                    "rank": rank,
                    "mem_id": item.mem_id,
                    "text": item.text,
                    "created_at": item.created_at,
                }
            )
        self.logs.append(
            {
                "ts": time.time(),
                "query": query,
                "k": top_k,
                "ranked_ids": [item.mem_id for item in results],
                "n_results": len(results),
            }
        )
        return {"status": 200, "query": query, "results": payload_items}

    @staticmethod
    def get_tool_schema() -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "memory_search",
                "description": "Search workspace memory notes from earlier sessions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query describing the topic, vendor, or task.",
                        },
                        "k": {
                            "type": "integer",
                            "description": "Maximum number of memory entries to return.",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
        }
