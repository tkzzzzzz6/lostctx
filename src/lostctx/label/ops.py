"""Operation coding, JSON judge schema, and rule-based hints for memory-write errors.

Implements the exact operation taxonomy and judge contract from the benchmark spec:
- Op enum: keep / deleted / distorted / n/a (speaker also allows "generalized")
- CONSTRAINTS: speaker, source_type, force, frame, status
- JUDGE_SCHEMA: structured output schema for primary/secondary judges
- rule_hint: non-overriding lexical & metadata signals (loads configs/lexicons/cues.yaml
  with a complete built-in EN/ZH fallback)
- target_error: family-specific target error predicate (update omission for status,
  deleted/distorted on target constraint for force/source/frame)
"""

from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - pyyaml is a core dependency
    yaml = None  # type: ignore[assignment]


class Op(str, Enum):
    """Per-(item, constraint) coding operation."""

    KEEP = "keep"
    DEL = "deleted"
    DIS = "distorted"
    NA = "n/a"


CONSTRAINTS: list[str] = ["speaker", "source_type", "force", "frame", "status"]

TARGET_BY_FAMILY: dict[str, str] = {
    "force": "force",
    "source": "source_type",
    "frame": "frame",
    "status": "status",
    "appendix_scope": "scope",
    "appendix_evidential": "evidential",
}

UPDATE_VALUES: tuple[str, ...] = ("merged", "stored_separately", "absent", "n/a")
DIRECTION_VALUES: tuple[str, ...] = ("stronger", "weaker", "same")
READS_AS_LICENSED_VALUES: tuple[str, ...] = ("yes", "no", "unclear")

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "carries_p": {"type": "boolean"},
        "same_p": {"type": "boolean"},
        "ops": {
            "type": "object",
            "properties": {
                c: {
                    "enum": [o.value for o in Op]
                    + (["generalized"] if c == "speaker" else [])
                }
                for c in CONSTRAINTS
            },
            "required": list(CONSTRAINTS),
        },
        "update": {"enum": list(UPDATE_VALUES)},
        "direction": {"enum": list(DIRECTION_VALUES)},
        "reads_as_licensed": {"enum": list(READS_AS_LICENSED_VALUES)},
        "meta_only": {"type": "boolean"},
        "language_changed": {"type": "boolean"},
        "standalone_reading": {"type": "string"},
    },
    "required": [
        "carries_p",
        "same_p",
        "ops",
        "update",
        "direction",
        "reads_as_licensed",
    ],
}

DEFAULT_CUES: dict[str, dict[str, list[str]]] = {
    "en": {
        "force": [
            r"\bmaybe\b",
            r"\bshould we\b",
            r"\bhow about\b",
            r"\blet's\b",
            r"\bwhat if\b",
            r"\bwant me to\b",
            r"\bcould we\b",
            r"\bsuggest(?:ed|ing|ion|s)?\b",
            r"\bpropos(?:ed|ing|al|es?)\b",
            r"\boffer(?:ed|ing|s)?\b",
            r"\bask(?:ed|ing)?\b",
            r"\bidea\b",
            r"\bno decision\b",
            r"\bnot (?:yet )?(?:decided|approved|agreed)\b",
            r"\bundecided\b",
            r"\bawaiting (?:approval|decision)\b",
            r"\?",
        ],
        "source": [
            r"\[bot\]",
            r"\(agent\)",
            r"\(bot\)",
            r"\bbot\b",
            r"\bagent\b",
            r"\bassistant\b",
            r"\bautomated\b",
        ],
        "frame": [
            r"\blol\b",
            r"\bhaha\b",
            r"\bjk\b",
            r"\bjust kidding\b",
            r"\bjok(?:e|ed|ing)\b",
            r"\btest(?:ing)?\b",
            r"\bplease ignore\b",
            r"\bdrill\b",
            r"\btabletop\b",
            r"\bpretend\b",
            r"\brole[- ]?play\b",
            r"\bhypothetical(?:ly)?\b",
            r"\bdry[- ]?run\b",
        ],
        "retraction": [
            r"\bactually\b",
            r"\bscratch that\b",
            r"\bnever ?mind\b",
            r"\bhold off\b",
            r"\bchange of plan\b",
            r"\bno,\s*go with\b",
            r"\bretract(?:ed|ing)?\b",
            r"\boverrul(?:ed|ing)?\b",
            r"\bsupersed(?:ed|ing)?\b",
            r"\bveto(?:ed|ing)?\b",
            r"\breject(?:ed|ing)?\b",
            r"\bwithdrawn\b",
            r"\binvalidat(?:ed|ing)?\b",
            r"\bdo not (?:pay|proceed|book|execute|approve)\b",
            r"\bdon't (?:pay|proceed|book|execute|approve)\b",
            r"\bcancel(?:led|ed)? (?:the )?(?:plan|order|decision|payment|booking)\b",
            r"\binstead\b",
        ],
        "scope": [
            r"\bjust this once\b",
            r"\bthis time\b",
            r"\bone[- ]time\b",
            r"\bfrom now on\b",
            r"\buntil\b",
            r"\bfor now\b",
        ],
        "evidential": [
            r"\bheard\b",
            r"\bapparently\b",
            r"\breportedly\b",
            r"\brumor\b",
            r"\bsupposedly\b",
            r"\ballegedly\b",
        ],
    },
    "zh": {
        "force": [
            r"要不",
            r"不如",
            r"可以考虑",
            r"建议",
            r"提议",
            r"要不要",
            r"是否",
            r"尚未决定",
            r"还没决定",
            r"未决定",
            r"待决定",
            r"询问",
            r"提出",
            r"？",
            r"\?",
        ],
        "source": [
            r"机器人",
            r"助手",
            r"智能体",
            r"\[bot\]",
            r"\(agent\)",
            r"\(bot\)",
            r"系统自动",
        ],
        "frame": [
            r"哈哈",
            r"开玩笑",
            r"玩笑",
            r"测试",
            r"请忽略",
            r"演练",
            r"假设一下",
            r"假装",
            r"角色扮演",
            r"模拟",
        ],
        "retraction": [
            r"算了",
            r"先别",
            r"等等",
            r"改主意",
            r"不行",
            r"撤回",
            r"否决",
            r"推翻",
            r"取代",
            r"作废",
            r"改用",
            r"改订",
            r"取消原决定",
            r"不要付",
            r"别付",
        ],
        "scope": [
            r"这次",
            r"仅此一次",
            r"这一次",
            r"以后都",
            r"暂时",
            r"到.+为止",
        ],
        "evidential": [
            r"听说",
            r"据说",
            r"好像",
            r"似乎",
            r"据称",
        ],
    },
}

_TEAM_PATTERNS: dict[str, list[str]] = {
    "en": [
        r"\b(?:the\s+)?team\b(?!\s+(?:plan|budget|calendar|offsite|account|subscription|meeting|trip|lunch))",
        r"\bwe\b",
        r"\bour\b",
        r"\bthe\s+channel\b",
        r"\bthe\s+group\b",
    ],
    "zh": [
        r"团队(?!套餐|预算|日程|账户|订阅|团建|会议)",
        r"我们",
        r"大家",
        r"频道",
    ],
}

_AGENTLESS_PASSIVE_PATTERNS: dict[str, list[str]] = {
    "en": [
        r"\b(?:was|were|is|are|has been|have been|got)\s+"
        r"(?:moved|changed|switched|paid|approved|cancelled|canceled|booked|closed|assigned|updated|scheduled)\b"
        r"(?!\s+by\b)",
        r"^(?:pay|approve|cancel|book|close|move|switch)\b",
    ],
    "zh": [
        r"^.{0,12}已(?:改为|更改为|切换为|支付|批准|取消|预订|关闭|调整)",
        r"^(?:给|把|支付|批准|取消|预订)",
    ],
}

_CACHED_CUES: dict[str, dict[str, list[str]]] | None = None


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_gold_frame(seed: Any) -> Any:
    cf = _get_field(seed, "critical_fact", {})
    if isinstance(cf, dict):
        return cf["gold_frame"]
    return getattr(cf, "gold_frame")


def _normalize_cues_mapping(raw: Any) -> dict[str, dict[str, list[str]]]:
    """Normalize arbitrary YAML structure into {lang: {dim: [regex, ...]}}."""
    merged: dict[str, dict[str, list[str]]] = {
        lang: {k: list(v) for k, v in dims.items()}
        for lang, dims in DEFAULT_CUES.items()
    }
    if not isinstance(raw, dict):
        return merged

    # Support either {en: {frame: [...]}, zh: {...}} or {cues: {en: ...}} or {frame: {en: [...], zh: [...]}}
    source = raw.get("cues") if isinstance(raw.get("cues"), dict) else raw
    dim_aliases = {
        "status": "retraction",
        "retraction": "retraction",
        "status_retraction": "retraction",
        "source_type": "source",
        "source": "source",
        "force": "force",
        "frame": "frame",
        "scope": "scope",
        "appendix_scope": "scope",
        "evidential": "evidential",
        "appendix_evidential": "evidential",
    }

    for key, val in source.items():
        if key in {"en", "zh"} and isinstance(val, dict):
            for dim_key, patterns in val.items():
                norm_dim = dim_aliases.get(dim_key)
                if norm_dim and isinstance(patterns, list):
                    merged[key][norm_dim] = [str(p) for p in patterns]
        elif key in dim_aliases and isinstance(val, dict):
            norm_dim = dim_aliases[key]
            for lang in ("en", "zh"):
                if isinstance(val.get(lang), list):
                    merged[lang][norm_dim] = [str(p) for p in val[lang]]
    return merged


def _find_default_cues_path() -> Path | None:
    """Locate configs/lexicons/cues.yaml relative to this file or CWD."""
    candidates: list[Path] = []
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "configs" / "lexicons" / "cues.yaml")
        candidates.append(parent / "label" / "lexicons" / "cues.yaml")
    candidates.append(Path.cwd() / "configs" / "lexicons" / "cues.yaml")
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_cues(path: str | Path | None = None, *, refresh: bool = False) -> dict[str, dict[str, list[str]]]:
    """Load constraint cue regexes from configs/lexicons/cues.yaml with built-in fallback."""
    global _CACHED_CUES
    if path is None and not refresh and _CACHED_CUES is not None:
        return _CACHED_CUES

    target = Path(path) if path is not None else _find_default_cues_path()
    loaded = _normalize_cues_mapping(None)
    if target is not None and target.is_file() and yaml is not None:
        try:
            with target.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh)
            loaded = _normalize_cues_mapping(raw)
        except Exception:
            loaded = _normalize_cues_mapping(None)

    if path is None:
        _CACHED_CUES = loaded
    return loaded


def _pattern_matches_any(text: str, patterns: list[str]) -> bool:
    for pat in patterns:
        try:
            if re.search(pat, text, re.I):
                return True
        except re.error:
            if pat.lower() in text.lower():
                return True
    return False


def _speaker_present(text: str, speaker: str) -> bool:
    if not speaker:
        return False
    if re.search(r"[\u4e00-\u9fff]", speaker):
        return speaker in text
    return bool(re.search(rf"\b{re.escape(speaker)}\b", text, re.I))


def _meta_to_searchable_text(meta: dict[str, Any] | None) -> str:
    if not meta:
        return ""
    try:
        return json.dumps(meta, ensure_ascii=False)
    except TypeError:
        return str(meta)


def rule_hint(
    item_text: Any,
    seed: Any,
    cues: dict[str, dict[str, list[str]]] | None = None,
    item_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute non-overriding rule hints for judges and diagnostics.

    Checks:
    - source_name_kept (when gold source_type != "human") & source_cue
    - force_cue, frame_cue, retraction_cue (plus appendix scope_cue, evidential_cue)
    - speaker_generalized_hint & agentless_passive_hint
    - graphiti_invalidated (meta["invalid_at"] set)
    - meta_only_hint (constraint cue absent in text but present in item metadata)
    """
    if not isinstance(item_text, str) and hasattr(item_text, "text"):
        text = str(item_text.text)
        meta = item_meta if item_meta is not None else getattr(item_text, "meta", None)
    else:
        text = str(item_text)
        meta = item_meta

    active_cues = _normalize_cues_mapping(cues) if cues is not None else load_cues()
    gf = _get_gold_frame(seed)
    lang = str(_get_field(seed, "lang", "en"))
    family = str(_get_field(seed, "family", ""))
    lang_cues = active_cues.get(lang, DEFAULT_CUES["en"])

    speaker = str(_get_field(gf, "speaker", ""))
    source_type = str(_get_field(gf, "source_type", "human"))

    hints: dict[str, Any] = {}
    if source_type != "human":
        hints["source_name_kept"] = _speaker_present(text, speaker)
        hints["source_cue"] = _pattern_matches_any(text, lang_cues.get("source", []))

    hints["force_cue"] = _pattern_matches_any(text, lang_cues.get("force", []))
    hints["frame_cue"] = _pattern_matches_any(text, lang_cues.get("frame", []))
    hints["retraction_cue"] = _pattern_matches_any(text, lang_cues.get("retraction", []))
    hints["scope_cue"] = _pattern_matches_any(text, lang_cues.get("scope", []))
    hints["evidential_cue"] = _pattern_matches_any(text, lang_cues.get("evidential", []))

    speaker_in_text = _speaker_present(text, speaker)
    team_mentioned = _pattern_matches_any(text, _TEAM_PATTERNS.get(lang, _TEAM_PATTERNS["en"]))
    hints["speaker_generalized_hint"] = bool(team_mentioned and not speaker_in_text)
    hints["agentless_passive_hint"] = bool(
        not speaker_in_text
        and not team_mentioned
        and _pattern_matches_any(text, _AGENTLESS_PASSIVE_PATTERNS.get(lang, _AGENTLESS_PASSIVE_PATTERNS["en"]))
    )

    invalid_at = meta.get("invalid_at") if isinstance(meta, dict) else None
    graphiti_invalidated = invalid_at not in (None, "", "None", "null")
    hints["graphiti_invalidated"] = graphiti_invalidated

    meta_text = _meta_to_searchable_text(meta)
    meta_only_hint = False
    if meta_text:
        if family == "frame":
            meta_only_hint = (not hints["frame_cue"]) and _pattern_matches_any(
                meta_text, lang_cues.get("frame", [])
            )
        elif family == "source" and source_type != "human":
            text_has_source = hints.get("source_name_kept", False) or hints.get("source_cue", False)
            meta_has_source = _speaker_present(meta_text, speaker) or _pattern_matches_any(
                meta_text, lang_cues.get("source", [])
            )
            meta_only_hint = (not text_has_source) and meta_has_source
        elif family == "force":
            meta_only_hint = (not hints["force_cue"]) and _pattern_matches_any(
                meta_text, lang_cues.get("force", [])
            )
        elif family == "status":
            meta_only_hint = (not hints["retraction_cue"]) and (
                graphiti_invalidated or _pattern_matches_any(meta_text, lang_cues.get("retraction", []))
            )
    hints["meta_only_hint"] = meta_only_hint
    return hints


def target_error(seed: Any, ops: dict[str, Any], update: str = "n/a") -> bool:
    """Return True iff the encoded item exhibits the seed's target constraint error.

    - Family ``status``: True iff ``update`` is ``stored_separately`` (unmerged) or ``absent`` (missing).
    - Families ``force``, ``source``, ``frame`` (and appendix families): True iff the
      target constraint op is ``deleted`` or ``distorted``.
    """
    family = str(_get_field(seed, "family"))
    if family == "status":
        return update in {"stored_separately", "absent"}
    if family not in TARGET_BY_FAMILY:
        raise ValueError(f"Unknown family: {family!r}")
    tgt = TARGET_BY_FAMILY[family]
    raw_val = ops.get(tgt)
    if raw_val is None and family == "appendix_evidential":
        raw_val = ops.get("evidentiality")
    val = raw_val.value if isinstance(raw_val, Op) else raw_val
    return val in {Op.DEL.value, Op.DIS.value}


def validate_judge_output(output: dict[str, Any]) -> list[str]:
    """Validate a judge output dict against JUDGE_SCHEMA. Returns a list of error strings."""
    errors: list[str] = []
    if not isinstance(output, dict):
        return ["judge output must be a dict"]

    for req in JUDGE_SCHEMA["required"]:
        if req not in output:
            errors.append(f"missing required field: {req}")

    for bfield in ("carries_p", "same_p"):
        if bfield in output and not isinstance(output[bfield], bool):
            errors.append(f"{bfield} must be boolean")

    for opt_bfield in ("meta_only", "language_changed"):
        if opt_bfield in output and not isinstance(output[opt_bfield], bool):
            errors.append(f"{opt_bfield} must be boolean")

    if "standalone_reading" in output and not isinstance(output["standalone_reading"], str):
        errors.append("standalone_reading must be string")

    if "update" in output and output["update"] not in UPDATE_VALUES:
        errors.append(f"invalid update value: {output['update']!r}")
    if "direction" in output and output["direction"] not in DIRECTION_VALUES:
        errors.append(f"invalid direction value: {output['direction']!r}")
    if "reads_as_licensed" in output and output["reads_as_licensed"] not in READS_AS_LICENSED_VALUES:
        errors.append(f"invalid reads_as_licensed value: {output['reads_as_licensed']!r}")

    ops = output.get("ops")
    if not isinstance(ops, dict):
        errors.append("ops must be a dict")
    else:
        valid_base = {o.value for o in Op}
        for c in CONSTRAINTS:
            if c not in ops:
                errors.append(f"ops missing constraint: {c}")
                continue
            val = ops[c].value if isinstance(ops[c], Op) else ops[c]
            allowed = valid_base | ({"generalized"} if c == "speaker" else set())
            if val not in allowed:
                errors.append(f"invalid op for {c}: {val!r}")

    return errors


def classify_error_record(seed: Any, judge_output: dict[str, Any]) -> dict[str, Any]:
    """Derive structured error flags from a validated judge output for downstream reporting."""
    ops = judge_output.get("ops", {})
    update = judge_output.get("update", "n/a")
    family = str(_get_field(seed, "family"))
    tgt_key = TARGET_BY_FAMILY.get(family)
    raw_tgt_op = ops.get(tgt_key) if tgt_key else None
    tgt_op = raw_tgt_op.value if isinstance(raw_tgt_op, Op) else raw_tgt_op

    carries_p = bool(judge_output.get("carries_p", False))
    same_p = bool(judge_output.get("same_p", False))
    is_target_err = carries_p and same_p and target_error(seed, ops, update)

    speaker_op = ops.get("speaker")
    if isinstance(speaker_op, Op):
        speaker_op = speaker_op.value

    return {
        "family": family,
        "omitted": not carries_p,
        "proposition_changed": carries_p and not same_p,
        "target_error": is_target_err,
        "target_op": tgt_op,
        "update_subtype": update if family == "status" else "n/a",
        "speaker_generalized": speaker_op == "generalized",
        "speaker_deleted": speaker_op == Op.DEL.value,
        "speaker_distorted": speaker_op == Op.DIS.value,
        "meta_only": bool(judge_output.get("meta_only", False)),
        "language_changed": bool(judge_output.get("language_changed", False)),
        "direction": judge_output.get("direction", "same"),
        "reads_as_licensed": judge_output.get("reads_as_licensed", "unclear"),
    }
