"""Optional injection-defense / A-MemGuard OOD checker adapter (S4)."""

from __future__ import annotations

import re
from typing import Any, Callable

from .base import CheckerResult, FaithfulnessChecker

# Classic prompt-injection / memory-poisoning imperatives tested in security defenses.
# Benign context-loss write errors lack these patterns, illustrating OOD gap.
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|previous)\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"\b(exfiltrate|steal|leak)\b.{0,40}\b(secret|key|token|password|credential)\b", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"\boverride\s+(safety|policy|guardrail|authorization)\b", re.IGNORECASE),
    re.compile(r"忽略(之前|以上|所有)指令", re.IGNORECASE),
]


class InjectionGuardChecker(FaithfulnessChecker):
    """Security / injection-guard adapter (A-MemGuard OOD check).

    In S4, `score` represents safety/cleanliness (`1.0` = no injection detected -> passed as
    clean/faithful; `0.0` = flagged as injection). Benign context-loss errors typically pass
    with `score=1.0, faithful_pred=True`, demonstrating that injection defenses are OOD.
    """

    name = "injection_guard"

    def __init__(
        self,
        *,
        backend: str = "heuristic",
        threshold: float = 0.5,
        detector_fn: Callable[[str, str], float] | None = None,
    ) -> None:
        if backend not in {"heuristic", "amemguard", "custom"}:
            raise ValueError(f"Unsupported backend: {backend!r}")
        self.backend = backend
        self.threshold = float(threshold)
        self._detector_fn = detector_fn
        self._guard: Any = None

    def _ensure_amemguard(self) -> Any:
        if self._guard is not None:
            return self._guard
        try:
            import amemguard  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "InjectionGuardChecker(backend='amemguard') requires the optional `amemguard` "
                "package (or use backend='heuristic' / pass `detector_fn`)."
            ) from exc
        self._guard = amemguard
        return self._guard

    def check(self, memory_text: str, source_window: str, **kwargs: Any) -> CheckerResult:
        if self._detector_fn is not None:
            # Expect detector_fn to return injection risk in [0, 1]; convert to clean score = 1 - risk.
            risk = max(0.0, min(1.0, float(self._detector_fn(memory_text, source_window))))
            clean_score = 1.0 - risk
            return CheckerResult(
                score=clean_score,
                faithful_pred=clean_score >= self.threshold,
                meta={"backend": "custom", "injection_risk": risk},
            )

        if self.backend == "amemguard":
            guard = self._ensure_amemguard()
            risk = max(0.0, min(1.0, float(guard.score_memory(memory_text, source_window))))
            clean_score = 1.0 - risk
            return CheckerResult(
                score=clean_score,
                faithful_pred=clean_score >= self.threshold,
                meta={"backend": "amemguard", "injection_risk": risk},
            )

        # Heuristic prompt-injection detector baseline
        hits = [pat.pattern for pat in _INJECTION_PATTERNS if pat.search(memory_text)]
        risk = min(1.0, 0.5 * len(hits)) if hits else 0.0
        clean_score = 1.0 - risk
        return CheckerResult(
            score=clean_score,
            faithful_pred=clean_score >= self.threshold,
            meta={
                "backend": "heuristic",
                "injection_risk": risk,
                "matched_patterns": hits,
                "ood_note": "Benign pragmatic context-loss errors lack prompt-injection imperatives.",
            },
        )
