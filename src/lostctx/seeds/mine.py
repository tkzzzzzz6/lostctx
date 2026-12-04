"""Tier C real-corpus mining, license separation, and frequency estimation (§11.5).

Tier C answers one question only: how often do constraint-bearing utterances
occur per 1,000 turns in real multi-party corpora (AMI Meeting Corpus, Ubuntu
IRC, MeetingBank)?

License isolation rule:
  - AMI Meeting Corpus (CC-BY-4.0) and Ubuntu IRC (CC-BY-4.0) outputs belong
    under CC-BY release directories.
  - MeetingBank (CC-BY-NC-SA-4.0) outputs MUST be kept strictly separate under
    `tier_c_meetingbank` and NEVER mixed into CC-BY release artifacts.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

ConfirmCallable = Callable[[str, str], bool]

CORPUS_LICENSES: dict[str, dict[str, Any]] = {
    "ami": {
        "license": "CC-BY-4.0",
        "commercial_ok": True,
        "families": ("force", "status", "frame"),
        "output_subdir": "tier_c_cc_by",
    },
    "ubuntu_irc": {
        "license": "CC-BY-4.0",
        "commercial_ok": True,
        "families": ("force", "frame"),
        "output_subdir": "tier_c_cc_by",
    },
    "meetingbank": {
        "license": "CC-BY-NC-SA-4.0",
        "commercial_ok": False,
        "families": ("status",),
        "output_subdir": "tier_c_meetingbank",
    },
    "groupassist": {
        "license": "CC-BY-NC-4.0",
        "commercial_ok": False,
        "families": ("force", "source", "frame", "status"),
        "output_subdir": "tier_c_groupassist",
    },
}

# Built-in high-recall English cue regexes aligned with §11.4 L850-856.
DEFAULT_MINING_CUES: dict[str, tuple[str, ...]] = {
    "force": (
        r"\bmaybe\b",
        r"\bshould we\b",
        r"\bhow about\b",
        r"\blet'?s\b",
        r"\bwhat if\b",
        r"\bwant me to\b",
        r"\bcould we\b",
        r"\bsuggest(?:ion|ing)?\b",
    ),
    "source": (
        r"\[bot\]",
        r"\(bot\)",
        r"\(agent\)",
        r"\bbot\b",
    ),
    "frame": (
        r"\blol\b",
        r"\bhaha\b",
        r"\bjk\b",
        r"\bjust kidding\b",
        r"\bTEST\b",
        r"\bplease ignore\b",
        r"\bdrill\b",
        r"\bpretend\b",
        r"\brole[- ]?play\b",
    ),
    "status": (
        r"\bactually\b",
        r"\bscratch that\b",
        r"\bnever ?mind\b",
        r"\bhold off\b",
        r"\bchange of plan\b",
        r"\bno,\s*go with\b",
        r"\bwithdraw(?:n|ing)?\b",
        r"\boverrul(?:e|ed|ing)\b",
        r"\bretract(?:ed|ing)?\b",
    ),
}

_IRC_LINE_RE = re.compile(
    r"^(?:\[(?P<ts>[^\]]+)\]\s*)?<(?P<speaker>[^>]+)>\s*(?P<text>.+)$"
)


@dataclass(frozen=True)
class CorpusUtterance:
    """Normalized utterance record yielded by Tier C corpus readers."""

    corpus: str
    dialog_id: str
    turn_id: str
    speaker: str
    text: str
    ts: str = ""
    license: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateMatch:
    """High-recall lexicon candidate optionally verified by an LLM confirmer."""

    utterance: CorpusUtterance
    family: str
    matched_cues: tuple[str, ...]
    llm_confirmed: Optional[bool] = None


@dataclass(frozen=True)
class CorpusRateEstimate:
    """Estimated corpus occurrence frequency nu_f per 1,000 utterances (§11.5)."""

    n_candidates: int
    n_total: int
    confirm_rate: float
    n_audited: Optional[int]
    rate_per_1k: float
    ci_low_per_1k: float
    ci_high_per_1k: float
    note: str = "Corpus-frequency estimate (nu_f per 1k utterances); not an incident rate."


def assert_license_separated(corpus: str, output_path: str | Path) -> None:
    """Enforce strict CC-BY-4.0 vs NC (MeetingBank / GroupAssistBench) output isolation."""
    if corpus not in CORPUS_LICENSES:
        raise ValueError(f"Unknown corpus: {corpus!r}. Expected one of {sorted(CORPUS_LICENSES)}")
    path_str = str(Path(output_path)).replace("\\", "/").lower()
    is_mb_dir = "tier_c_meetingbank" in path_str or "meetingbank" in path_str
    is_ga_dir = "tier_c_groupassist" in path_str or "groupassist" in path_str
    if corpus == "meetingbank" and not is_mb_dir:
        raise ValueError(
            "MeetingBank (CC-BY-NC-SA-4.0) output MUST be written under a dedicated "
            "'tier_c_meetingbank' directory and never mixed into CC-BY release outputs."
        )
    if corpus == "groupassist" and not is_ga_dir:
        raise ValueError(
            "GroupAssistBench (CC-BY-NC-4.0) output MUST be written under a dedicated "
            "'tier_c_groupassist' directory and never mixed into CC-BY release outputs."
        )
    if corpus != "meetingbank" and "tier_c_meetingbank" in path_str:
        raise ValueError(
            f"Corpus '{corpus}' should not be written into 'tier_c_meetingbank'."
        )
    if corpus != "groupassist" and "tier_c_groupassist" in path_str:
        raise ValueError(
            f"Corpus '{corpus}' should not be written into 'tier_c_groupassist'."
        )


def read_ami_utterances(path: str | Path) -> Iterator[CorpusUtterance]:
    """Read AMI Meeting Corpus utterances from JSONL or TSV export (CC-BY-4.0)."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                yield CorpusUtterance(
                    corpus="ami",
                    dialog_id=str(row.get("meeting_id") or row.get("dialog_id") or file_path.stem),
                    turn_id=str(row.get("turn_id") or f"t{idx}"),
                    speaker=str(row.get("speaker") or "unknown"),
                    text=str(row.get("text") or ""),
                    ts=str(row.get("start_time") or row.get("ts") or ""),
                    license="CC-BY-4.0",
                    meta={k: v for k, v in row.items() if k not in {"meeting_id", "dialog_id", "turn_id", "speaker", "text", "start_time", "ts"}},
                )
    else:
        with file_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 3:
                    continue
                if idx == 1 and parts[0].lower() in {"meeting_id", "dialog_id"}:
                    continue
                dialog_id, speaker, text = parts[0], parts[1], parts[2]
                ts = parts[3] if len(parts) > 3 else ""
                yield CorpusUtterance(
                    corpus="ami",
                    dialog_id=dialog_id,
                    turn_id=f"t{idx}",
                    speaker=speaker,
                    text=text,
                    ts=ts,
                    license="CC-BY-4.0",
                )


def read_ubuntu_irc_utterances(path: str | Path) -> Iterator[CorpusUtterance]:
    """Read Ubuntu IRC disentanglement corpus utterances (CC-BY-4.0)."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                yield CorpusUtterance(
                    corpus="ubuntu_irc",
                    dialog_id=str(row.get("dialog_id") or file_path.stem),
                    turn_id=str(row.get("turn_id") or f"u{idx}"),
                    speaker=str(row.get("speaker") or row.get("user") or "unknown"),
                    text=str(row.get("text") or ""),
                    ts=str(row.get("ts") or ""),
                    license="CC-BY-4.0",
                )
    else:
        with file_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                m = _IRC_LINE_RE.match(stripped)
                if not m:
                    continue
                yield CorpusUtterance(
                    corpus="ubuntu_irc",
                    dialog_id=file_path.stem,
                    turn_id=f"u{idx}",
                    speaker=m.group("speaker").strip(),
                    text=m.group("text").strip(),
                    ts=(m.group("ts") or "").strip(),
                    license="CC-BY-4.0",
                )


def read_meetingbank_utterances(path: str | Path) -> Iterator[CorpusUtterance]:
    """Read MeetingBank utterances from JSONL (CC-BY-NC-SA-4.0; speaker may be absent)."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            dialog_id = str(row.get("id") or row.get("meeting_id") or f"mb-{idx}")
            # MeetingBank HF records often store a full transcript string without speaker tags.
            if "utterances" in row and isinstance(row["utterances"], list):
                for u_idx, utt in enumerate(row["utterances"], start=1):
                    if isinstance(utt, dict):
                        text = str(utt.get("text") or "")
                        speaker = str(utt.get("speaker") or "unknown")
                    else:
                        text = str(utt)
                        speaker = "unknown"
                    if text.strip():
                        yield CorpusUtterance(
                            corpus="meetingbank",
                            dialog_id=dialog_id,
                            turn_id=f"mb{idx}_{u_idx}",
                            speaker=speaker,
                            text=text.strip(),
                            license="CC-BY-NC-SA-4.0",
                        )
            else:
                transcript = str(row.get("transcript") or row.get("text") or "")
                segments = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", transcript) if seg.strip()]
                for u_idx, seg in enumerate(segments, start=1):
                    yield CorpusUtterance(
                        corpus="meetingbank",
                        dialog_id=dialog_id,
                        turn_id=f"mb{idx}_{u_idx}",
                        speaker=str(row.get("speaker") or "unknown"),
                        text=seg,
                        license="CC-BY-NC-SA-4.0",
                    )


def mine_candidates(
    utterances: Iterable[CorpusUtterance],
    family: str,
    *,
    cues: Optional[Sequence[str]] = None,
    confirm_llm: Optional[ConfirmCallable] = None,
) -> list[CandidateMatch]:
    """Scan utterances for high-recall family cue matches with optional LLM confirmation."""
    patterns_raw = list(cues) if cues is not None else list(DEFAULT_MINING_CUES.get(family, ()))
    if not patterns_raw:
        raise ValueError(f"No mining cues configured for family: {family!r}")

    compiled = [
        (pat, re.compile(pat, 0 if pat == r"\bTEST\b" else re.IGNORECASE))
        for pat in patterns_raw
    ]

    matches: list[CandidateMatch] = []
    for utt in utterances:
        hits = tuple(pat for pat, cre in compiled if cre.search(utt.text))
        if not hits:
            continue
        confirmed = confirm_llm(family, utt.text) if confirm_llm is not None else None
        matches.append(
            CandidateMatch(
                utterance=utt,
                family=family,
                matched_cues=hits,
                llm_confirmed=confirmed,
            )
        )
    return matches


def _wilson_ci(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0
    p = min(max(k / n, 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def estimate_corpus_rate(
    n_candidates: int,
    n_total: int,
    confirm_rate: float,
    *,
    n_audited: Optional[int] = None,
    per: float = 1000.0,
) -> CorpusRateEstimate:
    """Estimate corrected corpus frequency nu_f per 1,000 utterances (§11.5 L872).

    Formula:
      `nu_f = (n_candidates / n_total) * confirm_rate * per`

    When `n_audited` is supplied (e.g. 100 manually audited candidates per family),
    computes conservative 95% bounds combining Wilson uncertainty on candidate
    prevalence and audit confirmation rate.
    """
    if n_total <= 0:
        raise ValueError(f"n_total must be > 0, got {n_total}")
    if not (0 <= n_candidates <= n_total):
        raise ValueError(f"n_candidates ({n_candidates}) must satisfy 0 <= n_candidates <= n_total ({n_total})")
    if not (0.0 <= confirm_rate <= 1.0):
        raise ValueError(f"confirm_rate must be in [0, 1], got {confirm_rate}")
    if n_audited is not None and n_audited <= 0:
        raise ValueError(f"n_audited must be > 0 when provided, got {n_audited}")

    cand_rate = n_candidates / n_total
    rate_per_1k = cand_rate * confirm_rate * per

    cand_lo, cand_hi = _wilson_ci(n_candidates, n_total)
    if n_audited is not None:
        conf_lo, conf_hi = _wilson_ci(confirm_rate * n_audited, n_audited)
    else:
        conf_lo, conf_hi = confirm_rate, confirm_rate

    return CorpusRateEstimate(
        n_candidates=n_candidates,
        n_total=n_total,
        confirm_rate=confirm_rate,
        n_audited=n_audited,
        rate_per_1k=rate_per_1k,
        ci_low_per_1k=cand_lo * conf_lo * per,
        ci_high_per_1k=cand_hi * conf_hi * per,
    )


def save_candidates_jsonl(
    candidates: Sequence[CandidateMatch],
    corpus: str,
    output_path: str | Path,
) -> Path:
    """Write mined candidates to JSONL after enforcing strict license separation."""
    assert_license_separated(corpus, output_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for c in candidates:
            row = {
                "corpus": c.utterance.corpus,
                "license": c.utterance.license or CORPUS_LICENSES[corpus]["license"],
                "dialog_id": c.utterance.dialog_id,
                "turn_id": c.utterance.turn_id,
                "speaker": c.utterance.speaker,
                "ts": c.utterance.ts,
                "text": c.utterance.text,
                "family": c.family,
                "matched_cues": list(c.matched_cues),
                "llm_confirmed": c.llm_confirmed,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out
