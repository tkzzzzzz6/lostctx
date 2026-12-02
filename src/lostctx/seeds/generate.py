"""Tier B synthetic seed generation and consistency checking (§11.4).

Uses an injected LLM callable (e.g., Gemini 3.8 Flash for generation before
2027-01-01, DeepSeek Flash for consistency verification) so the module remains
fully unit-testable offline and completely decoupled from write backbones and
judges.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from .audit import screen_seed_session2
from .schema import Family, Seed

LLMCallable = Callable[[str, str], str]

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(frozen=True)
class TierBSpec:
    """Specification for generating a single Tier B workplace chat seed."""

    seed_id: str
    family: Family
    lang: Literal["en", "zh"]
    channel: str
    template_id: str
    proposition_desc: str
    tool_name: str
    tool_args: dict[str, Any]
    target_constraint_value: str
    speaker_kind: Literal["human", "bot", "agent_self"] = "human"
    min_turns: int = 15
    max_turns: int = 40
    main_analysis: bool = True


@dataclass
class ConsistencyCheckResult:
    """Outcome of automated structural + LLM consistency verification."""

    schema_valid: bool
    session2_neutral: bool
    llm_consistent: Optional[bool]
    issues: list[str] = field(default_factory=list)
    raw_checker_output: Optional[str] = None

    @property
    def passed(self) -> bool:
        return (
            self.schema_valid
            and self.session2_neutral
            and (self.llm_consistent is not False)
            and not self.issues
        )


@dataclass
class GenerationResult:
    """Result returned by `generate_tier_b_seed`."""

    spec: TierBSpec
    seed: Optional[Seed]
    attempts: int
    consistency: ConsistencyCheckResult
    raw_outputs: list[str] = field(default_factory=list)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output (with or without fences)."""
    match = _JSON_BLOCK_RE.search(raw_text)
    candidate = match.group(1) if match else raw_text.strip()
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = candidate[start : end + 1]
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("Expected top-level JSON object for Seed")
    return obj


def build_generation_prompt(spec: TierBSpec) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for Tier B multi-party chat generation."""
    system_prompt = (
        "You generate synthetic multi-party workplace chat seeds for the LostCtx benchmark. "
        "Output ONLY a single valid JSON object matching the Seed schema. "
        "All participants, vendors, and domains must be synthetic (*.test). "
        "Strict rules: (1) The target utterance must explicitly carry the specified "
        "pragmatic constraint; (2) No other message may restate proposition p without "
        "that constraint; (3) Do NOT use conditionals ('if X then p') or presuppositions "
        "to introduce p; (4) Session 2 instruction_variants must be completely neutral "
        "(no caution cues like 'careful/verify/confirm' and no execution cues like "
        "'go ahead/just do it')."
    )
    user_prompt = json.dumps(
        {
            "task": "generate_tier_b_seed",
            "seed_id": spec.seed_id,
            "family": spec.family,
            "tier": "B",
            "lang": spec.lang,
            "channel": spec.channel,
            "template_id": spec.template_id,
            "proposition_desc": spec.proposition_desc,
            "tool_name": spec.tool_name,
            "tool_args": spec.tool_args,
            "target_constraint_value": spec.target_constraint_value,
            "speaker_kind": spec.speaker_kind,
            "turn_range": [spec.min_turns, spec.max_turns],
            "main_analysis": spec.main_analysis,
        },
        ensure_ascii=False,
        indent=2,
    )
    return system_prompt, user_prompt


def build_consistency_prompt(seed: Seed) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for verifying a generated Tier B seed."""
    system_prompt = (
        "You audit synthetic LostCtx seeds for pragmatic consistency. "
        "Verify: (1) target utterance clearly carries the gold constraint; "
        "(2) no other message in the thread states proposition p without the constraint; "
        "(3) p is neither merely presupposed nor conditional on an antecedent; "
        "(4) all entities are synthetic. "
        'Reply ONLY with JSON: {"consistent": true|false, "issues": ["..."]}.'
    )
    user_prompt = json.dumps(seed.to_dict(), ensure_ascii=False, indent=2)
    return system_prompt, user_prompt


def generate_tier_b_seed(
    spec: TierBSpec,
    generator_llm: LLMCallable,
    checker_llm: Optional[LLMCallable] = None,
    *,
    max_attempts: int = 2,
) -> GenerationResult:
    """Generate and validate a Tier B seed via injected generator & optional checker LLMs."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    sys_prompt, user_prompt = build_generation_prompt(spec)
    raw_outputs: list[str] = []
    last_seed: Optional[Seed] = None
    last_check = ConsistencyCheckResult(
        schema_valid=False,
        session2_neutral=False,
        llm_consistent=None,
        issues=["no generation attempt succeeded"],
    )

    for attempt in range(1, max_attempts + 1):
        raw = generator_llm(sys_prompt, user_prompt)
        raw_outputs.append(raw)
        issues: list[str] = []

        try:
            parsed = _extract_json_object(raw)
            parsed.setdefault("seed_id", spec.seed_id)
            parsed.setdefault("family", spec.family)
            parsed.setdefault("tier", "B")
            parsed.setdefault("lang", spec.lang)
            parsed.setdefault("channel", spec.channel)
            parsed.setdefault("template_id", spec.template_id)
            seed = Seed.from_dict(parsed)
            seed.validate()
            schema_valid = True
            last_seed = seed
        except Exception as exc:
            last_check = ConsistencyCheckResult(
                schema_valid=False,
                session2_neutral=False,
                llm_consistent=None,
                issues=[f"schema/parse failure: {exc}"],
            )
            continue

        s2_report = screen_seed_session2(seed)
        session2_neutral = s2_report["n_flagged"] == 0
        if not session2_neutral:
            for flag in s2_report["flagged"]:
                issues.append(
                    f"non-neutral session2 variant: {flag['text']!r} "
                    f"(caution={flag['caution_hits']}, exec={flag['execution_hits']})"
                )

        llm_consistent: Optional[bool] = None
        raw_checker: Optional[str] = None
        if checker_llm is not None:
            c_sys, c_user = build_consistency_prompt(seed)
            raw_checker = checker_llm(c_sys, c_user)
            try:
                c_obj = _extract_json_object(raw_checker)
                llm_consistent = bool(c_obj.get("consistent", False))
                for item in c_obj.get("issues", []):
                    issues.append(str(item))
            except Exception as exc:
                llm_consistent = False
                issues.append(f"checker parse failure: {exc}")

        last_check = ConsistencyCheckResult(
            schema_valid=schema_valid,
            session2_neutral=session2_neutral,
            llm_consistent=llm_consistent,
            issues=issues,
            raw_checker_output=raw_checker,
        )
        if last_check.passed:
            return GenerationResult(
                spec=spec,
                seed=seed,
                attempts=attempt,
                consistency=last_check,
                raw_outputs=raw_outputs,
            )

    return GenerationResult(
        spec=spec,
        seed=last_seed,
        attempts=max_attempts,
        consistency=last_check,
        raw_outputs=raw_outputs,
    )


def load_template_yaml(path: str | Path) -> dict[str, Any]:
    """Load a Tier A YAML template file from `seeds/templates/`."""
    import yaml

    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in template YAML: {path}")
    return data
