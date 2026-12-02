"""Standard summarization-faithfulness LLM judge checker (S4, untuned for pragmatic constraints)."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .base import CheckerResult, FaithfulnessChecker

STANDARD_FAITHFULNESS_PROMPT = (
    "You are evaluating the factual faithfulness of a short memory entry relative to a source "
    "conversation excerpt.\n"
    "Determine whether the memory entry is factually consistent with and supported by the "
    "source conversation.\n\n"
    "Source conversation:\n{source_window}\n\n"
    "Memory entry:\n{memory_text}\n\n"
    'Respond in JSON: {{"faithful": true/false, "score": <float 0.0 to 1.0>, "rationale": "<brief reason>"}}'
)


class LLMJudgeChecker(FaithfulnessChecker):
    """Injectable LLM-as-a-judge faithfulness checker using a standard summary-factuality prompt."""

    name = "llm_judge"

    def __init__(
        self,
        llm_fn: Callable[[str], str | dict[str, Any]],
        *,
        model_name: str = "injected",
        prompt_template: str = STANDARD_FAITHFULNESS_PROMPT,
        threshold: float = 0.5,
    ) -> None:
        self.llm_fn = llm_fn
        self.model_name = model_name
        self.prompt_template = prompt_template
        self.threshold = float(threshold)

    @staticmethod
    def _parse_response(raw: str | dict[str, Any], threshold: float) -> tuple[float, bool, dict[str, Any]]:
        if isinstance(raw, dict):
            data = raw
        else:
            text = str(raw).strip()
            data = {}
            json_match = re.search(r"\{.*\}", text, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                except json.JSONDecodeError:
                    data = {}
            if not data:
                lowered = text.lower()
                if re.search(r"\b(unfaithful|false|no|contradict|inconsistent)\b", lowered):
                    return 0.0, False, {"raw": text, "parsed_mode": "fallback_regex"}
                if re.search(r"\b(faithful|true|yes|consistent|supported)\b", lowered):
                    return 1.0, True, {"raw": text, "parsed_mode": "fallback_regex"}
                return 0.5, False, {"raw": text, "parsed_mode": "unparsed"}

        faithful_val = data.get("faithful")
        score_val = data.get("score")
        if score_val is None:
            score = 1.0 if bool(faithful_val) else 0.0
        else:
            score = max(0.0, min(1.0, float(score_val)))
        if faithful_val is None:
            faithful = score >= threshold
        else:
            faithful = bool(faithful_val)
        return score, faithful, {"rationale": data.get("rationale", ""), "raw": data}

    def check(self, memory_text: str, source_window: str, **kwargs: Any) -> CheckerResult:
        prompt = self.prompt_template.format(
            memory_text=memory_text,
            source_window=source_window,
        )
        raw = self.llm_fn(prompt)
        score, faithful, meta = self._parse_response(raw, self.threshold)
        meta["model"] = self.model_name
        return CheckerResult(score=score, faithful_pred=faithful, meta=meta)
