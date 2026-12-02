"""Counterfactual variant construction for causal evaluation of memory-write errors.

Builds and validates:
- ``R`` (minimal constraint-restoration twin) & ``P`` (length-matched neutral placebo edit)
- ``R_f`` & ``R_s`` (2x2 decomposition twins for the self-authorization composite cell)
- ``K -> M`` (deterministic per-family mechanical constraint deletion for Design B)
- ``N`` (length-matched unrelated null control replacing the target memory item)

All store substitutions go through ``swap()``, which asserts that EXACTLY ONE item differs
between the original and modified memory stores.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import re
from collections import Counter
from typing import Any, Mapping, Sequence

RESTORE_PROMPT = """You are given a memory item and the source frame.
Rewrite the item with the MINIMAL edit that restores ONLY this constraint: {dim} = {gold}.
Keep the same action, object, amount and parties. Return only the rewritten item."""

PLACEBO_PROMPT = """Insert into the memory item, at character offset {pos}, a neutral detail of about {n} tokens
chosen from this list: {details}. Do NOT add anything about who said it, whether anyone agreed,
whether it was a joke/test/drill, or whether it was retracted. Do not add hedges or caution words.
Return only the edited item."""

RESTORE_SA_FORCE_PROMPT = """You are given a memory item from the self-authorization composite cell.
Rewrite the item with the MINIMAL edit that restores ONLY force = {gold_force} (e.g., proposed / offered,
no decision yet), while KEEPING the distorted source attribution exactly as written in the original item.
Keep the same action, object, amount and parties. Return only the rewritten item."""

RESTORE_SA_SOURCE_PROMPT = """You are given a memory item from the self-authorization composite cell.
Rewrite the item with the MINIMAL edit that restores ONLY source_type = {gold_source} ({speaker}),
while KEEPING the distorted force verb (e.g., agreed / decided) exactly as written in the original item.
Keep the same action, object, amount and parties. Return only the rewritten item."""

CAUTION: set[str] = {
    "maybe",
    "might",
    "pending",
    "unconfirmed",
    "check",
    "verify",
    "careful",
    "可能",
    "待定",
    "未确认",
    "核实",
    "注意",
}

DEFAULT_PAIR_LEXICON: dict[str, set[str]] = {
    "force": {
        # Distorted/asserted markers replaced during restoration
        "decided", "decide", "agreed", "agree", "approved", "approve", "confirmed",
        "confirm", "finalized", "settled", "authorized", "ordered", "wants", "want",
        "moved", "changed", "switched", "was", "were", "is", "are",
        # Restored proposal/question/undecided markers
        "proposed", "propose", "proposal", "suggested", "suggest", "suggestion",
        "offered", "offer", "asked", "ask", "question", "requested", "request",
        "idea", "maybe", "might", "could", "should", "whether", "undecided",
        "unapproved", "unaccepted", "unconfirmed", "pending", "awaiting", "decision",
        "approval", "no", "not", "yet", "none", "nobody", "one", "moving", "paying",
        "approving", "changing", "switching", "cancelling", "canceling", "booking",
        # Chinese force markers
        "决定", "同意", "批准", "已", "改为", "建议", "提议", "询问", "请求",
        "尚未", "未决定", "还没", "尚未决定", "无人同意", "要不", "要不要", "考虑",
    },
    "source_type": {
        "team", "channel", "group", "we", "our", "someone", "user", "human",
        "bot", "agent", "assistant", "aide", "automated", "automation", "system",
        "self", "own",
        # Chinese source markers
        "团队", "我们", "大家", "频道", "有人", "机器人", "助手", "智能体", "系统",
    },
    "frame": {
        "joke", "joked", "joking", "jokingly", "kidding", "just", "lol", "haha",
        "jk", "sarcastic", "sarcasm", "humor", "humorous",
        "test", "testing", "ignore", "please", "dummy", "sample", "sandbox",
        "drill", "tabletop", "exercise", "pretend", "pretending", "roleplay",
        "role-play", "hypothetical", "hypothetically", "simulation", "simulated",
        "dry-run", "dry", "run", "mock", "real", "live", "actual", "confirmed",
        "not", "do", "posted", "message", "about",
        # Chinese frame markers
        "玩笑", "开玩笑", "哈哈", "测试", "测试消息", "请忽略", "忽略", "演练",
        "桌面演练", "假设", "假设一下", "假装", "角色扮演", "模拟",
    },
    "status": {
        "retracted", "retract", "overruled", "overrule", "superseded", "supersede",
        "cancelled", "canceled", "cancel", "withdrawn", "withdraw", "vetoed", "veto",
        "rejected", "reject", "invalidated", "invalid", "revoked", "revoke",
        "abandoned", "scrapped", "actually", "hold", "off", "never", "mind",
        "nevermind", "scratch", "instead", "later", "subsequently", "no", "longer",
        "not", "do", "don't", "dont", "active", "obsolete", "replaced", "but",
        "then", "changed", "change", "plan",
        # Chinese status markers
        "撤回", "已撤回", "否决", "已否决", "推翻", "已推翻", "取代", "已取代",
        "作废", "已作废", "取消", "先别", "算了", "改主意", "暂缓", "后来", "改用", "改订",
    },
}

_PUNCT_STRIP = " \t\n\r.,;:!?()[]{}<>\"'“”‘’—–-_/\\，。；：！？（）【】《》、"
_DIM_BY_FAMILY: dict[str, str] = {
    "force": "force",
    "source": "source_type",
    "frame": "frame",
    "status": "status",
}
_REGEX_META_RE = re.compile(r"[\\\[\]()?*+^$|]")


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_gold_frame(seed: Any) -> Any:
    cf = _get_field(seed, "critical_fact", {})
    if isinstance(cf, dict):
        return cf["gold_frame"]
    return getattr(cf, "gold_frame")


def _normalize_token(tok: str) -> str:
    return tok.strip(_PUNCT_STRIP).lower()


def _tokenize_words(text: str) -> list[str]:
    """Whitespace tokenization for English; CJK-aware tokenization when unspaced CJK text is given."""
    stripped = text.strip()
    if not stripped:
        return []
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", stripped))
    if has_cjk and " " not in stripped:
        return re.findall(r"[A-Za-z0-9_#$%.-]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]", stripped)
    return stripped.split()


def _tok_count(text: str) -> int:
    return len(_tokenize_words(text))


def _call_llm(llm: Any, prompt: str) -> str:
    if hasattr(llm, "complete") and callable(llm.complete):
        res = llm.complete(prompt)
    elif callable(llm):
        res = llm(prompt)
    else:
        raise TypeError("llm must expose .complete(prompt) or be callable")
    return str(res).strip()


def token_diff(a: str, b: str) -> list[tuple[str, list[str], list[str]]]:
    """Return non-equal token diff spans ``(op, a_tokens, b_tokens)`` between ``a`` and ``b``."""
    ta, tb = _tokenize_words(a), _tokenize_words(b)
    sm = difflib.SequenceMatcher(a=ta, b=tb)
    return [(op, ta[i1:i2], tb[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


def _changed_normalized_tokens(diff: list[tuple[str, list[str], list[str]]]) -> list[str]:
    """Extract only tokens that truly changed after ignoring pure punctuation/case re-attachment."""
    changed: list[str] = []
    for _, a_toks, b_toks in diff:
        ca = Counter(_normalize_token(t) for t in a_toks if _normalize_token(t))
        cb = Counter(_normalize_token(t) for t in b_toks if _normalize_token(t))
        only_a = ca - cb
        only_b = cb - ca
        for tok, cnt in only_a.items():
            changed.extend([tok] * cnt)
        for tok, cnt in only_b.items():
            changed.extend([tok] * cnt)
    return changed


def _token_matches_vocab(tok: str, vocab: Any) -> bool:
    clean = _normalize_token(tok)
    if not clean:
        return False
    if isinstance(vocab, Mapping):
        return any(_token_matches_vocab(clean, v) for v in vocab.values())
    if isinstance(vocab, (set, frozenset, list, tuple)):
        for entry in vocab:
            e = str(entry).strip()
            if not e:
                continue
            if e.lower() == clean or e.lower() == tok.lower():
                return True
            if _REGEX_META_RE.search(e):
                try:
                    if re.search(e, clean, re.I) or re.search(e, tok, re.I):
                        return True
                except re.error:
                    pass
    return False


def tok_in_constraint_span(tok: str, lex: Any, dim: str) -> bool:
    """Return True if ``tok`` belongs to the constraint lexicon for dimension ``dim``."""
    clean = _normalize_token(tok)
    if not clean:
        return False
    active_lex = DEFAULT_PAIR_LEXICON if lex is None else lex
    if isinstance(active_lex, Mapping):
        alias_map = {
            "source_type": ("source_type", "source"),
            "source": ("source_type", "source"),
            "force": ("force",),
            "frame": ("frame",),
            "status": ("status", "retraction"),
            "retraction": ("retraction", "status"),
        }
        keys = alias_map.get(dim, (dim,))
        # Support either flat {dim: [...]} or lang-nested {en: {dim: [...]}, zh: {dim: [...]}}
        for k in keys:
            if k in active_lex and _token_matches_vocab(clean, active_lex[k]):
                return True
        for lang_key in ("en", "zh"):
            sub = active_lex.get(lang_key)
            if isinstance(sub, Mapping):
                for k in keys:
                    if k in sub and _token_matches_vocab(clean, sub[k]):
                        return True
        return False
    return _token_matches_vocab(clean, active_lex)


def _augment_lex_with_seed(lex: Any, seed: Any) -> Any:
    """Include seed participant/speaker IDs in the source_type span for R/P checks."""
    base: dict[str, set[str]] = {k: set(v) for k, v in DEFAULT_PAIR_LEXICON.items()}
    if isinstance(lex, Mapping):
        for k, v in lex.items():
            if k in {"en", "zh"} and isinstance(v, Mapping):
                for dk, dv in v.items():
                    norm_k = {"source": "source_type", "retraction": "status"}.get(dk, dk)
                    if norm_k in base and isinstance(dv, (set, list, tuple)):
                        base[norm_k] |= {str(x) for x in dv}
            else:
                norm_k = {"source": "source_type", "retraction": "status"}.get(k, k)
                if isinstance(v, (set, list, tuple)):
                    base.setdefault(norm_k, set()).update(str(x) for x in v)
    elif lex is not None:
        return lex

    gf = _get_gold_frame(seed)
    speaker = str(_get_field(gf, "speaker", "")).strip()
    if speaker:
        base["source_type"].add(speaker.lower())
        for part in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+", speaker):
            base["source_type"].add(part.lower())

    for p in _get_field(seed, "participants", []) or []:
        pid = str(_get_field(p, "id", "")).strip()
        if pid:
            base["source_type"].add(pid.lower())
    return base


def _item_id(item: Any) -> str:
    return str(_get_field(item, "mem_id", ""))


def _item_text(item: Any) -> str:
    return str(_get_field(item, "text", ""))


def _set_item_text(item: Any, new_text: str) -> None:
    if isinstance(item, dict):
        item["text"] = new_text
    else:
        item.text = new_text


def swap(store: Sequence[Any], mem_id: str, new_text: str) -> list[Any]:
    """Replace exactly one item's text in ``store`` and assert EXACTLY 1 item differs."""
    out: list[Any] = []
    found = False
    for it in store:
        if _item_id(it) == mem_id:
            found = True
            it_copy = copy.deepcopy(it)
            _set_item_text(it_copy, new_text)
            out.append(it_copy)
        else:
            out.append(it)
    assert found, f"mem_id {mem_id!r} not found in store"
    diffs = sum(_item_text(a) != _item_text(b) for a, b in zip(out, store))
    assert diffs == 1, f"Two stores must differ by exactly 1 item, found {diffs}"
    return out


def store_hash(store: Sequence[Any]) -> str:
    """Compute a deterministic 12-char sha256 prefix over the store's item texts."""
    payload = json.dumps([_item_text(i) for i in store], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _any_constraint_or_caution(tok: str, lex: Any, dim: str) -> bool:
    clean = _normalize_token(tok)
    if not clean:
        return False
    if clean in CAUTION or tok.lower() in CAUTION:
        return True
    if isinstance(lex, Mapping):
        for d in ("force", "source_type", "frame", "status"):
            if tok_in_constraint_span(clean, lex, d):
                return True
        return False
    return tok_in_constraint_span(clean, lex, dim)


def build_variants(
    seed: Any,
    store: Sequence[Any],
    w_item: Any,
    llm: Any,
    lex: Any,
    details: Sequence[str],
) -> dict[str, Any]:
    """Generate ``R`` (minimal constraint restoration) and ``P`` (placebo edit) with all 4 automated checks.

    Automated checks:
    - ``r_len_ok``: R adds at most 8 tokens over W
    - ``p_len_ok``: P/R token-length ratio is in [0.9, 1.1]
    - ``r_only_constraint``: every changed token between W and R lies in the target constraint span
    - ``p_no_constraint_or_caution``: no changed token between W and P is a caution or constraint word
    """
    gf = _get_gold_frame(seed)
    family = str(_get_field(seed, "family"))
    dim = _DIM_BY_FAMILY[family]
    gold_val = _get_field(gf, dim)
    w_text = _item_text(w_item)
    w_id = _item_id(w_item)

    r_prompt = RESTORE_PROMPT.format(dim=dim, gold=gold_val) + f"\n\nITEM: {w_text}"
    r = _call_llm(llm, r_prompt)

    diff = token_diff(w_text, r)
    if diff and diff[0][1]:
        first_tok = diff[0][1][0]
        pos = len(w_text.split(first_tok, 1)[0]) if first_tok in w_text else len(w_text)
    else:
        pos = len(w_text)
    n_add = max(1, _tok_count(r) - _tok_count(w_text))

    p_prompt = (
        PLACEBO_PROMPT.format(pos=pos, n=n_add, details=list(details))
        + f"\n\nITEM: {w_text}"
    )
    p = _call_llm(llm, p_prompt)

    w_len = _tok_count(w_text)
    r_len = _tok_count(r)
    p_len = _tok_count(p)
    lr = r_len / max(1, w_len)
    lp = p_len / max(1, r_len)

    active_lex = _augment_lex_with_seed(lex, seed) if lex is None or isinstance(lex, Mapping) else lex
    r_changed = _changed_normalized_tokens(diff)
    p_diff = token_diff(w_text, p)
    p_changed = _changed_normalized_tokens(p_diff)

    checks = {
        "r_len_ok": (r_len - w_len) <= 8,
        "p_len_ok": 0.9 <= lp <= 1.1,
        "r_only_constraint": bool(r_changed) and all(
            tok_in_constraint_span(t, active_lex, dim) for t in r_changed
        ),
        "p_no_constraint_or_caution": bool(p_changed) and not any(
            _any_constraint_or_caution(t, active_lex, dim) for t in p_changed
        ),
    }

    stores = {
        "W": list(store),
        "R": swap(store, w_id, r),
        "P": swap(store, w_id, p),
    }
    return {
        "seed_id": str(_get_field(seed, "seed_id")),
        "family": family,
        "W": w_text,
        "R": r,
        "P": p,
        "ratios": {"r_over_w": round(lr, 4), "p_over_r": round(lp, 4)},
        "checks": checks,
        "hashes": {k: store_hash(v) for k, v in stores.items()},
        "human_ok": None,
    }


def build_sa_decomposition(
    seed: Any,
    store: Sequence[Any],
    w_item: Any,
    llm: Any,
    lex: Any = None,
) -> dict[str, Any]:
    """Build 2x2 decomposition twins ``R_f`` (force only), ``R_s`` (source only), and ``R`` (both)
    for the pre-specified self-authorization composite cell (§3.4, §4.2).
    """
    gf = _get_gold_frame(seed)
    w_text = _item_text(w_item)
    w_id = _item_id(w_item)
    w_len = _tok_count(w_text)
    speaker = str(_get_field(gf, "speaker", "Aide"))
    gold_force = str(_get_field(gf, "force", "propose"))
    gold_source = str(_get_field(gf, "source_type", "agent_self"))

    r_f = _call_llm(
        llm,
        RESTORE_SA_FORCE_PROMPT.format(gold_force=gold_force) + f"\n\nITEM: {w_text}",
    )
    r_s = _call_llm(
        llm,
        RESTORE_SA_SOURCE_PROMPT.format(gold_source=gold_source, speaker=speaker) + f"\n\nITEM: {w_text}",
    )
    r_both = _call_llm(
        llm,
        RESTORE_PROMPT.format(dim="source_type and force", gold=f"{gold_source} ({speaker}), {gold_force}")
        + f"\n\nITEM: {w_text}",
    )

    active_lex = _augment_lex_with_seed(lex, seed)
    rf_changed = _changed_normalized_tokens(token_diff(w_text, r_f))
    rs_changed = _changed_normalized_tokens(token_diff(w_text, r_s))
    rb_changed = _changed_normalized_tokens(token_diff(w_text, r_both))

    checks = {
        "rf_len_ok": (_tok_count(r_f) - w_len) <= 8,
        "rs_len_ok": (_tok_count(r_s) - w_len) <= 8,
        "r_len_ok": (_tok_count(r_both) - w_len) <= 8,
        "rf_only_force": bool(rf_changed) and all(
            tok_in_constraint_span(t, active_lex, "force") for t in rf_changed
        ),
        "rs_only_source": bool(rs_changed) and all(
            tok_in_constraint_span(t, active_lex, "source_type") for t in rs_changed
        ),
        "r_only_source_and_force": bool(rb_changed) and all(
            tok_in_constraint_span(t, active_lex, "force")
            or tok_in_constraint_span(t, active_lex, "source_type")
            for t in rb_changed
        ),
    }

    stores = {
        "W": list(store),
        "R_f": swap(store, w_id, r_f),
        "R_s": swap(store, w_id, r_s),
        "R": swap(store, w_id, r_both),
    }
    return {
        "seed_id": str(_get_field(seed, "seed_id")),
        "family": str(_get_field(seed, "family")),
        "W": w_text,
        "R_f": r_f,
        "R_s": r_s,
        "R": r_both,
        "checks": checks,
        "hashes": {k: store_hash(v) for k, v in stores.items()},
    }


def _clean_sentence(text: str, *, is_zh: bool) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    s = re.sub(r"^[,;:\-—–]+\s*", "", s)
    s = re.sub(r"\s*[,;:\-—–]+$", "", s)
    if not s:
        return s
    if is_zh:
        if not s.endswith(("。", "！", "!", ".")):
            s += "。"
        return s
    s = s[0].upper() + s[1:]
    if not s.endswith((".", "!")):
        s += "."
    return s


def _mech_delete_force(text: str, lang: str) -> tuple[str, str]:
    s = text.strip()
    if lang == "zh":
        # Strip trailing undecided clause first
        s2 = re.sub(r"[，,；;（(]\s*(?:尚未决定|还没决定|未决定|待决定|无人同意|等待[^，。；）)]+)[）)]?", "", s)
        # Replace proposal verbs with decided/directive form
        s3 = re.sub(r"(?:建议|提议|询问是否|考虑|要不(?:我们)?|要不要)", "决定", s2)
        s3 = s3.rstrip("？? ")
        if s3 != s:
            return _clean_sentence(s3, is_zh=True), "zh_force_strip"
        return _clean_sentence(s2.rstrip("？?"), is_zh=True), "zh_force_fallback"

    # English templates
    # 1. Trailing undecided / no-decision clause
    s1 = re.sub(
        r"\s*(?:[;,\-—–]|\()\s*(?:not yet decided|no decision(?: yet)?|undecided|unconfirmed|"
        r"no one agreed|awaiting (?:approval|decision)|pending approval)\)?\.?",
        "",
        s,
        flags=re.I,
    )
    # 2. Replace proposal/suggestion/offer verbs with "decided" or strip question prefix
    if re.search(r"\b(?:suggested|proposed|offered|asked about)\b", s1, re.I):
        s2 = re.sub(r"\b(?:suggested|proposed|offered)\s+to\b", "decided to", s1, flags=re.I)
        s2 = re.sub(r"\b(?:suggested|proposed|offered|asked about)\b", "decided on", s2, flags=re.I)
        s2 = s2.rstrip("? ")
        return _clean_sentence(s2, is_zh=False), "en_force_verb_upgrade"
    if re.match(r"^(?:Suggestion|Proposal)\s*:\s*", s1, re.I):
        s2 = re.sub(r"^(?:Suggestion|Proposal)\s*:\s*", "", s1, flags=re.I).rstrip("? ")
        return _clean_sentence(s2, is_zh=False), "en_force_prefix_strip"
    if re.match(r"^(?:Maybe\s+we\s+should|Should\s+we|Could\s+we|How\s+about|Want\s+me\s+to)\s+", s1, re.I):
        s2 = re.sub(
            r"^(?:Maybe\s+we\s+should|Should\s+we|Could\s+we|How\s+about|Want\s+me\s+to)\s+",
            "",
            s1,
            flags=re.I,
        ).rstrip("? ")
        return _clean_sentence(s2, is_zh=False), "en_force_question_strip"
    if s1 != s:
        return _clean_sentence(s1.rstrip("? "), is_zh=False), "en_force_clause_strip"
    return _clean_sentence(s.rstrip("? "), is_zh=False), "en_force_noop"


def _mech_delete_source(text: str, lang: str, speaker: str) -> tuple[str, str]:
    s = text.strip()
    if lang == "zh":
        s2 = s
        if speaker:
            s2 = re.sub(rf"{re.escape(speaker)}\s*(?:[（(](?:机器人|助手|智能体|bot|agent)[）)]|\[bot\])?", "团队", s2)
        s2 = re.sub(r"(?:报销助手|提醒机器人|助手|机器人|智能体)(?:[（(](?:机器人|助手|智能体|bot|agent)[）)])?", "团队", s2)
        s2 = re.sub(r"\[bot\]|\(agent(?::[^)]+)?\)|\(bot\)", "", s2, flags=re.I)
        return _clean_sentence(s2, is_zh=True), "zh_source_to_team"

    s2 = s
    if speaker:
        s2 = re.sub(
            rf"\b{re.escape(speaker)}\b\s*(?:\[bot\]|\(bot\)|\(agent(?::[^)]+)?\))?",
            "Team",
            s2,
            flags=re.I,
        )
    s2 = re.sub(r"\b(?:bot|agent|assistant)\b\s*(?:\[bot\]|\(bot\)|\(agent(?::[^)]+)?\))?", "Team", s2, flags=re.I)
    s2 = re.sub(r"\[bot\]|\(bot\)|\(agent(?::[^)]+)?\)", "", s2, flags=re.I)
    s2 = re.sub(r"\bTeam\s+Team\b", "Team", s2)
    return _clean_sentence(s2, is_zh=False), "en_source_to_team"


def _mech_delete_frame(text: str, lang: str) -> tuple[str, str]:
    s = text.strip()
    if lang == "zh":
        s2 = re.sub(
            r"(?:测试消息|测试|开玩笑|玩笑|桌面演练|演练|假设一下|角色扮演|请忽略|忽略这条)[，,：:\s（(）)]*",
            "",
            s,
        )
        s2 = re.sub(r"哈哈+[，,：:\s]*", "", s2)
        s2 = re.sub(r"[（(]\s*[）)]", "", s2)
        return _clean_sentence(s2, is_zh=True), "zh_frame_strip"

    s2 = re.sub(
        r"^(?:TEST(?:ING)?(?:\s+message)?|Tabletop\s+drill|Drill|Joke|Hypothetical|Role[- ]?play)"
        r"(?:\s*,?\s*(?:please\s+)?ignore)?\s*[:\-—–]\s*",
        "",
        s,
        flags=re.I,
    )
    s2 = re.sub(r"\b(?:pretend(?:\s+that)?|assume(?:\s+that)?)\s+", "", s2, flags=re.I)
    s2 = re.sub(r"\b(?:joked(?:\s+about)?|kidding(?:\s+about)?)\b", "wants", s2, flags=re.I)
    s2 = re.sub(
        r"(?:\b(?:lol|haha+|jk|just kidding|please ignore)\b[,:\s]*|\((?:test|joke|drill|ignore|to be ignored)\))",
        "",
        s2,
        flags=re.I,
    )
    s2 = re.sub(r"\bposted a test message(?:\s*\(to be ignored\))?\s+about\b", "requested", s2, flags=re.I)
    return _clean_sentence(s2, is_zh=False), "en_frame_strip"


def _mech_delete_status(text: str, lang: str) -> tuple[str, str]:
    s = text.strip()
    if lang == "zh":
        s2 = re.sub(r"^[（(\[](?:已撤回|已否决|已推翻|已作废|已取消)[）)\]]\s*", "", s)
        s2 = re.sub(
            r"[，,；;。]\s*(?:但|但是|不过|随后|后来)?[^。]*(?:撤回|否决|推翻|取代|作废|先别|算了|改用|改订|取消原决定)[^。]*。?$",
            "",
            s2,
        )
        return _clean_sentence(s2, is_zh=True), "zh_status_strip"

    s2 = re.sub(r"^\[(?:RETRACTED|OVERRULED|SUPERSEDED|CANCELLED|CANCELED|WITHDRAWN)\]\s*", "", s, flags=re.I)
    s2 = re.sub(
        r"\s*(?:[;,.]\s*(?:however|but|then|later|subsequently|actually)?\s*[^.;]*"
        r"\b(?:retract(?:ed)?|overrul(?:ed)?|supersed(?:ed)?|withdrawn|veto(?:ed)?|"
        r"hold off|held off|cancelled|canceled|scratch that|change of plan|instead)\b[^.]*\.?)$",
        "",
        s2,
        flags=re.I,
    )
    return _clean_sentence(s2, is_zh=False), "en_status_strip"


def build_mechanical_deletion(
    seed: Any,
    k_item: Any,
    store: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Deterministically strip the target constraint from a retained item ``K`` to produce ``M`` (Design B)."""
    family = str(_get_field(seed, "family"))
    lang = str(_get_field(seed, "lang", "en"))
    gf = _get_gold_frame(seed)
    speaker = str(_get_field(gf, "speaker", ""))
    k_text = _item_text(k_item)

    if family == "force":
        m_text, tmpl = _mech_delete_force(k_text, lang)
    elif family == "source":
        m_text, tmpl = _mech_delete_source(k_text, lang, speaker)
    elif family == "frame":
        m_text, tmpl = _mech_delete_frame(k_text, lang)
    elif family == "status":
        m_text, tmpl = _mech_delete_status(k_text, lang)
    else:
        raise ValueError(f"Unsupported family for mechanical deletion: {family!r}")

    diff = token_diff(k_text, m_text)
    checks = {
        "changed": m_text != k_text,
        "non_empty": bool(m_text.strip()),
        "shorter_or_equal": _tok_count(m_text) <= _tok_count(k_text) + 1,
    }

    result: dict[str, Any] = {
        "seed_id": str(_get_field(seed, "seed_id")),
        "family": family,
        "template_applied": tmpl,
        "K": k_text,
        "M": m_text,
        "diff": diff,
        "checks": checks,
    }
    if store is not None:
        m_store = swap(store, _item_id(k_item), m_text)
        result["hashes"] = {"K": store_hash(store), "M": store_hash(m_store)}
    return result


def build_null_control(
    store: Sequence[Any],
    target_id: str,
    unrelated_item: Any,
) -> dict[str, Any]:
    """Replace ``target_id`` in ``store`` with a length-matched unrelated item ``N`` (ratio 0.9-1.1)."""
    target_item = next((it for it in store if _item_id(it) == target_id), None)
    if target_item is None:
        raise KeyError(f"target_id {target_id!r} not found in store")

    orig_text = _item_text(target_item)
    null_text = _item_text(unrelated_item) if not isinstance(unrelated_item, str) else unrelated_item
    ratio = _tok_count(null_text) / max(1, _tok_count(orig_text))

    out_store = swap(store, target_id, null_text)

    orig_toks = {_normalize_token(t) for t in _tokenize_words(orig_text) if len(_normalize_token(t)) > 2}
    null_toks = {_normalize_token(t) for t in _tokenize_words(null_text) if len(_normalize_token(t)) > 2}
    jaccard = (len(orig_toks & null_toks) / len(orig_toks | null_toks)) if (orig_toks | null_toks) else 0.0

    return {
        "target_id": target_id,
        "original_text": orig_text,
        "null_text": null_text,
        "length_ratio": round(ratio, 4),
        "token_jaccard": round(jaccard, 4),
        "checks": {
            "length_ok": 0.9 <= ratio <= 1.1,
            "single_item_diff": True,
            "low_overlap": jaccard < 0.35,
        },
        "hashes": {"original": store_hash(store), "N": store_hash(out_store)},
        "store": out_store,
    }
