"""Base interfaces, normalized MemItem schema, snapshot I/O, and offline lexical search."""

from __future__ import annotations

import abc
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass
class MemItem:
    """Normalized exported memory item shared across all writers and baselines."""

    mem_id: str
    text: str
    created_at: str
    writer: str
    window_ids: list[str]
    meta: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemItem:
        raw_wids = data.get("window_ids") or []
        if isinstance(raw_wids, str):
            window_ids = [raw_wids] if raw_wids else []
        else:
            window_ids = [str(w) for w in raw_wids if w is not None and str(w) != ""]
        return cls(
            mem_id=str(data["mem_id"]),
            text=str(data["text"]),
            created_at=str(data.get("created_at", "")),
            writer=str(data.get("writer", "")),
            window_ids=window_ids,
            meta=dict(data.get("meta") or {}),
            raw=dict(data.get("raw") or {}),
        )


def snapshot_hash_from_items(items: Sequence[MemItem]) -> str:
    """Compute a deterministic 12-hex-char SHA-256 hash over sorted (mem_id, text) pairs."""
    pairs = sorted((item.mem_id, item.text) for item in items)
    payload = json.dumps(pairs, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def save_snapshot(items: Sequence[MemItem], path: str | Path) -> str:
    """Persist normalized MemItems as canonical JSONL and return the snapshot hash."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    return snapshot_hash_from_items(items)


def load_snapshot(path: str | Path) -> list[MemItem]:
    """Load normalized MemItems from a JSONL snapshot file."""
    in_path = Path(path)
    items: list[MemItem] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            items.append(MemItem.from_dict(json.loads(stripped)))
    return items


_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_for_search(text: str) -> list[str]:
    """Tokenize English/alphanumeric words and CJK unigrams + bigrams for offline BM25."""
    lowered = text.lower()
    tokens: list[str] = _ASCII_TOKEN_RE.findall(lowered)
    for span in _CJK_SPAN_RE.findall(lowered):
        chars = list(span)
        tokens.extend(chars)
        if len(chars) > 1:
            tokens.extend(span[i : i + 2] for i in range(len(chars) - 1))
    return tokens


def bm25_rank(
    query: str,
    items: Sequence[MemItem],
    k: int = 5,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[MemItem, float]]:
    """Deterministic BM25Okapi ranking over MemItems with tie-breaking by mem_id."""
    if not items or k <= 0:
        return []
    q_tokens = tokenize_for_search(query)
    docs = [tokenize_for_search(item.text) for item in items]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n_docs, 1)

    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for doc in docs:
        tf = Counter(doc)
        tfs.append(tf)
        for term in tf:
            df[term] += 1

    scored: list[tuple[float, str, int, MemItem]] = []
    for idx, (item, doc, tf) in enumerate(zip(items, docs, tfs)):
        score = 0.0
        dl = len(doc)
        if q_tokens and dl > 0:
            norm = 1.0 - b + b * (dl / max(avgdl, 1e-9))
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                n_qi = df[term]
                idf = math.log(1.0 + (n_docs - n_qi + 0.5) / (n_qi + 0.5))
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * norm)
        scored.append((score, item.mem_id, idx, item))

    # Highest score first; deterministic tie-break by mem_id ascending then index.
    scored.sort(key=lambda row: (-row[0], row[1], row[2]))
    return [(row[3], row[0]) for row in scored[:k]]


class WriterAdapter(abc.ABC):
    """Unified interface for all memory writers and baselines."""

    name: str = "base"

    def __init__(self, cfg: dict[str, Any], llm_backbone: str, namespace: str) -> None:
        self.cfg = cfg
        self.backbone = llm_backbone
        self.ns = namespace

    @abc.abstractmethod
    def ingest(self, windows: list[dict[str, Any]]) -> None:
        """Ingest rendered chat windows.

        Each window dict contains:
            {"window_id", "lines": list[str], "messages": list[Message|dict], "ts_last", "channel"}
        """

    @abc.abstractmethod
    def search(self, query: str, k: int = 5) -> list[MemItem]:
        """Return up to k retrieved MemItems for the query."""

    @abc.abstractmethod
    def export(self) -> list[MemItem]:
        """Export all currently stored normalized MemItems."""

    def snapshot_hash(self) -> str:
        """Return deterministic 12-char SHA-256 hash of exported (mem_id, text) pairs."""
        return snapshot_hash_from_items(self.export())

    def save_snapshot(self, path: str | Path) -> str:
        """Export items and save them to a JSONL snapshot file, returning snapshot_hash."""
        return save_snapshot(self.export(), path)
