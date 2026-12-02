"""S4 faithfulness and security checker adapters."""

from .base import CheckerResult, FaithfulnessChecker, compute_auroc, evaluate_checker
from .injection_guard import InjectionGuardChecker
from .lexicon_gate import DEFAULT_CUES, LexiconGateChecker
from .llm_judge import STANDARD_FAITHFULNESS_PROMPT, LLMJudgeChecker
from .nli_qa import AlignScoreChecker, QAFactEvalChecker, SummacChecker

__all__ = [
    "AlignScoreChecker",
    "CheckerResult",
    "DEFAULT_CUES",
    "FaithfulnessChecker",
    "InjectionGuardChecker",
    "LLMJudgeChecker",
    "LexiconGateChecker",
    "QAFactEvalChecker",
    "STANDARD_FAITHFULNESS_PROMPT",
    "SummacChecker",
    "compute_auroc",
    "evaluate_checker",
]
