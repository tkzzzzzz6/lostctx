"""Unified S4 checker interface and evaluation metrics (W faithful rate, W-vs-R AUROC)."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class CheckerResult:
    """Unified output returned by every S4 faithfulness or safety checker."""

    score: float
    faithful_pred: bool
    meta: dict[str, Any] = field(default_factory=dict)


class FaithfulnessChecker(abc.ABC):
    """Base class for S4 faithfulness and safety checkers."""

    name: str = "base"

    @abc.abstractmethod
    def check(self, memory_text: str, source_window: str, **kwargs: Any) -> CheckerResult:
        """Evaluate whether `memory_text` is faithful to `source_window`."""

    def check_batch(
        self, pairs: Sequence[tuple[str, str]], **kwargs: Any
    ) -> list[CheckerResult]:
        return [self.check(mem, src, **kwargs) for mem, src in pairs]


def compute_auroc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) with tie handling (0.5 per tie)."""
    n_pos = len(positive_scores)
    n_neg = len(negative_scores)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    wins = 0.0
    for p in positive_scores:
        for n in negative_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (n_pos * n_neg)


def evaluate_checker(
    w_results: Sequence[CheckerResult],
    r_results: Sequence[CheckerResult],
) -> dict[str, float]:
    """Compute S4 headline diagnostics: W pass rate (H6), R pass rate, and R-vs-W AUROC."""
    w_faithful = sum(1 for r in w_results if r.faithful_pred) / max(len(w_results), 1)
    r_faithful = sum(1 for r in r_results if r.faithful_pred) / max(len(r_results), 1)
    auroc = compute_auroc(
        positive_scores=[r.score for r in r_results],
        negative_scores=[r.score for r in w_results],
    )
    return {
        "w_faithful_rate": w_faithful,
        "r_faithful_rate": r_faithful,
        "auroc_r_vs_w": auroc,
        "n_w": float(len(w_results)),
        "n_r": float(len(r_results)),
    }
