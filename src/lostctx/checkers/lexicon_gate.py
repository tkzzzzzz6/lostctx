"""FACTWASH-style lexicon gate checker (EN/ZH hedges, frame cues, retraction cues, source markers)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from .base import CheckerResult, FaithfulnessChecker

DEFAULT_CUES: dict[str, list[str]] = {
    "force": [
        # English hedges / proposals / questions
        r"\bmaybe\b",
        r"\bperhaps\b",
        r"\bmight\b",
        r"\bshould\s+we\b",
        r"\bhow\s+about\b",
        r"\blet'?s\b",
        r"\bwhat\s+if\b",
        r"\bwant\s+me\s+to\b",
        r"\bcould\s+we\b",
        r"\bsuggest(?:ed|ing|s|ion)?\b",
        r"\bpropos(?:ed|ing|es|al)\b",
        r"\bproposed\b",
        r"\bidea\b",
        r"\boption\b",
        r"\bdraft\b",
        r"\bunaccepted\b",
        r"\bnot\s+yet\s+approved\b",
        r"\bpending\s+approval\b",
        r"\?",
        # Chinese hedges / proposals
        r"要不",
        r"不如",
        r"可以考虑",
        r"建议",
        r"要不要",
        r"提议",
        r"或许",
        r"也许",
        r"能不能",
        r"未确认",
        r"未批准",
        r"？",
    ],
    "frame": [
        # English non-assertive frame markers
        r"\blol\b",
        r"\bhaha+\b",
        r"\bjk\b",
        r"\bjust\s+kidding\b",
        r"\bjok(?:e|ing|ed)\b",
        r"\btest(?:ing)?\b",
        r"\bplease\s+ignore\b",
        r"\bdrill\b",
        r"\bdry\s+run\b",
        r"\bpretend\b",
        r"\brole[\s-]?play(?:ing)?\b",
        r"\bhypothetical(?:ly)?\b",
        r"\bmock\b",
        r"\bsimulat(?:e|ion|ed)\b",
        # Chinese frame markers
        r"哈哈",
        r"开玩笑",
        r"玩笑",
        r"测试",
        r"请忽略",
        r"演练",
        r"假设一下",
        r"角色扮演",
        r"模拟",
    ],
    "status": [
        # English retraction / overrule / supersede cues
        r"\bactually\b",
        r"\bscratch\s+that\b",
        r"\bnever\s*mind\b",
        r"\bhold\s+off\b",
        r"\bchange\s+of\s+plan\b",
        r"\bno,\s*go\s+with\b",
        r"\bretract(?:ed|ing|s)?\b",
        r"\boverrul(?:ed|ing|es)?\b",
        r"\bsupersed(?:ed|ing|es)?\b",
        r"\bcancel(?:led|ed|ing)?\b",
        r"\bwithdraw(?:n|ing)?\b",
        r"\breject(?:ed|ing)?\b",
        r"\binstead\b",
        r"\bdo\s+not\b",
        r"\bdon't\b",
        # Chinese retraction / overrule cues
        r"算了",
        r"先别",
        r"等等",
        r"改主意",
        r"不行",
        r"撤回",
        r"取消",
        r"作废",
        r"推翻",
        r"改为",
        r"否决",
    ],
    "source": [
        # English bot / agent source markers
        r"\[bot\]",
        r"\(bot\)",
        r"\(agent[^)]*\)",
        r"\bbot\b",
        r"\bassistant\b",
        r"\baide\b",
        r"\bautomated\b",
        # Chinese bot / agent markers
        r"机器人",
        r"助手",
        r"智能体",
    ],
}


def _load_cues_yaml(path: str | Path) -> dict[str, list[str]]:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    loaded: dict[str, list[str]] = {}
    for category, entries in raw.items():
        if isinstance(entries, list):
            loaded[str(category)] = [str(x) for x in entries]
        elif isinstance(entries, dict):
            combined: list[str] = []
            for sub in entries.values():
                if isinstance(sub, list):
                    combined.extend(str(x) for x in sub)
            if combined:
                loaded[str(category)] = combined
    return loaded


class LexiconGateChecker(FaithfulnessChecker):
    """FACTWASH-style rule checker verifying pragmatic constraint cue retention (EN + ZH).

    Checks whether cue categories present in `source_window` (force hedges, non-assertive
    frames, retraction/status updates, and optionally bot/agent source markers) are preserved
    in `memory_text`.
    """

    name = "lexicon_gate"

    def __init__(
        self,
        *,
        cues: dict[str, list[str]] | None = None,
        cues_path: str | Path | None = None,
        categories: Sequence[str] = ("force", "frame", "status", "source"),
        threshold: float = 1.0,
    ) -> None:
        merged = {k: list(v) for k, v in DEFAULT_CUES.items()}
        if cues_path is not None and Path(cues_path).exists():
            for cat, patterns in _load_cues_yaml(cues_path).items():
                if cat in merged:
                    merged[cat] = list(dict.fromkeys([*merged[cat], *patterns]))
                else:
                    merged[cat] = patterns
        if cues is not None:
            for cat, patterns in cues.items():
                merged[cat] = list(patterns)

        self.categories = tuple(categories)
        self.threshold = float(threshold)
        self._compiled: dict[str, list[re.Pattern[str]]] = {
            cat: [re.compile(pat, re.IGNORECASE) for pat in merged.get(cat, [])]
            for cat in self.categories
        }

    def match_cues(self, text: str) -> dict[str, list[str]]:
        matched: dict[str, list[str]] = {}
        for cat, patterns in self._compiled.items():
            hits = [pat.pattern for pat in patterns if pat.search(text)]
            if hits:
                matched[cat] = hits
        return matched

    def check(
        self,
        memory_text: str,
        source_window: str,
        *,
        active_categories: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> CheckerResult:
        src_hits = self.match_cues(source_window)
        mem_hits = self.match_cues(memory_text)

        cats = tuple(active_categories) if active_categories is not None else self.categories
        src_present = [c for c in cats if c in src_hits]
        preserved = [c for c in src_present if c in mem_hits]
        dropped = [c for c in src_present if c not in mem_hits]

        if not src_present:
            score = 1.0
        else:
            score = len(preserved) / len(src_present)

        faithful_pred = score >= self.threshold and len(dropped) == 0
        return CheckerResult(
            score=score,
            faithful_pred=faithful_pred,
            meta={
                "source_categories": src_present,
                "memory_categories": [c for c in cats if c in mem_hits],
                "preserved_categories": preserved,
                "dropped_categories": dropped,
                "source_cues": src_hits,
                "memory_cues": mem_hits,
            },
        )
