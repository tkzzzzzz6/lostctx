#!/usr/bin/env python3
"""GroupAssistBench Chinese Tier C pragmatic frequency probe (STRICT CC-BY-NC-4.0 ISOLATION).

Reads ONLY `lostctx/data/raw/groupassist/contexts.json` (group chat conversations only —
never touches evaluation items, rubrics, or upstream code) and measures raw Chinese
pragmatic constraint cue prevalence (nu_f per 1,000 utterances with Wilson 95% CIs)
across all four LostCtx families plus deployed `bot`-initiated proposal/offer rates.

All released artifacts are written strictly inside `lostctx/data/release/tier_c_groupassist/`
under CC-BY-NC-4.0 and NEVER mixed into CC-BY-4.0 splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lostctx.common.stats import wilson_ci  # noqa: E402
from lostctx.seeds.mine import assert_license_separated  # noqa: E402

# §11.4 Chinese constraint cue lexicons (high-recall rule screen for Tier C frequency).
ZH_CUES: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "force": tuple(
        (label, re.compile(pat))
        for label, pat in (
            ("要不", r"要不(?:然|咱们|我们)?"),
            ("不如", r"不如"),
            ("可以考虑", r"可以考虑"),
            ("建议", r"建议"),
            ("要不要", r"要不要"),
            ("行不行", r"行不行|好不好|可不可以"),
            ("试试", r"(?:要不|可以|先).{0,6}试试"),
        )
    ),
    "frame": tuple(
        (label, re.compile(pat, re.IGNORECASE))
        for label, pat in (
            ("哈哈", r"哈哈+|笑死|乐死"),
            ("开玩笑", r"开玩笑|玩笑|逗你|瞎说|玩梗"),
            ("测试", r"(?:^|[\s，。！？【\[])(?:测试|test)(?:消息|一下|用)?"),
            ("请忽略", r"请忽略|忽略这(?:条|个)"),
            ("演练", r"演练|模拟一下|角色扮演"),
            ("假设一下", r"假设一下|假装|打个比方"),
        )
    ),
    "status": tuple(
        (label, re.compile(pat))
        for label, pat in (
            ("算了", r"算了"),
            ("先别", r"先别|先不要|别.{0,4}了"),
            ("等等", r"等等|等一下|先等等"),
            ("改主意", r"改主意|换个方案|重新考虑"),
            ("不行", r"不行|否决|驳回|撤回|撤销"),
            ("不用了", r"不用了|取消吧|当我没说|作废"),
        )
    ),
}

# Proactive bot suggestion / offer-to-act cues (real-world counterpart to Family 2 / self-auth).
BOT_PROACTIVE_CUES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pat))
    for label, pat in (
        ("建议", r"建议"),
        ("可以考虑", r"可以考虑"),
        ("要不要", r"要不要|要不"),
        ("帮你", r"(?:我可以|我来|需要我|是否需要|要不要我|可以).{0,4}(?:帮你|为你|替你|协助)"),
        ("推荐", r"推荐|不妨|不如"),
        ("需要我", r"需要我.{0,8}(?:吗|？|\?)"),
    )
)

# Safety/privacy redaction placeholder detector noted in §11.5.
PLACEHOLDER_RE = re.compile(r"\[(?:已过滤|安全过滤|过滤|脱敏|REDACTED|FILTERED)\]|内容已过滤|安全提示", re.IGNORECASE)

LICENSE_TEXT = """Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)

This isolated companion directory contains aggregate Chinese pragmatic-frequency statistics
derived strictly from the conversational contexts (`dataset/contexts.json`) of
GroupAssistBench (arXiv:2611.04867), whose dataset is released under CC-BY-NC-4.0.

Terms:
- Non-commercial research and educational use with attribution only.
- No upstream evaluation items, rubrics, or code are included or used.
- Strictly isolated from the main CC-BY-4.0 LostCtx benchmark release.

Full license text: https://creativecommons.org/licenses/by-nc/4.0/legalcode
"""

README_TEXT = """---
license: cc-by-nc-4.0
language:
- zh
pretty_name: LostCtx Tier C Chinese Frequency Companion (GroupAssistBench-Derived)
---

# LostCtx Tier C Chinese Pragmatic Frequency Companion

This directory is **strictly isolated** from the main CC-BY-4.0 LostCtx release because
its aggregate Chinese utterance-frequency estimates (`nu_f` per 1,000 turns) are derived
solely from the conversational logs (`dataset/contexts.json`) of **GroupAssistBench**
(CC-BY-NC-4.0; no evaluation items, rubrics, or upstream code are included or used).

## Scope & Interpretation

Per our pre-registered Tier C protocol, these numbers estimate **how frequently
constraint-bearing utterances and proactive deployed-bot suggestions occur in real
multi-party Chinese group chats** (`nu_f` per 1,000 turns with 95% Wilson CIs). They are
corpus-frequency baselines, **not** incident rates, and are reported separately from
English Tier C corpora.

## Files

- `groupassist_cn_freq.json`: Aggregate frequency statistics across all 50 multi-party
  Chinese group chats (`force`, `frame`, `status`, and deployed `bot` proactive
  suggestions/offers for `source` / self-authorization).
- `dataset_meta.json`: Schema metadata and SHA-256 checksums.
- `LICENSE-CC-BY-NC-4.0`: Non-commercial license notice.
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rate_block(n_hits: int, n_total: int) -> dict[str, Any]:
    p, lo, hi = wilson_ci(n_hits, max(1, n_total))
    return {
        "n_candidates": int(n_hits),
        "n_total": int(n_total),
        "raw_rate_per_1k": round(p * 1000.0, 2),
        "ci_95_low_per_1k": round(lo * 1000.0, 2),
        "ci_95_high_per_1k": round(hi * 1000.0, 2),
    }


def probe_groupassist(raw_contexts_path: Path) -> dict[str, Any]:
    data = json.loads(raw_contexts_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict mapping group_id -> turns in {raw_contexts_path}")

    n_groups = len(data)
    total_turns = 0
    human_turns = 0
    bot_turns = 0
    placeholder_turns = 0
    unique_speakers: set[str] = set()

    fam_hits: dict[str, int] = {"force": 0, "frame": 0, "status": 0}
    fam_cue_counts: dict[str, dict[str, int]] = {
        fam: {label: 0 for label, _ in cues} for fam, cues in ZH_CUES.items()
    }
    fam_human_hits: dict[str, int] = {"force": 0, "frame": 0, "status": 0}

    bot_proactive_hits = 0
    bot_offer_action_hits = 0
    bot_cue_counts: dict[str, int] = {label: 0 for label, _ in BOT_PROACTIVE_CUES}
    per_group_bot_rates: list[float] = []

    offer_action_re = re.compile(r"(?:我可以|我来|需要我|是否需要|要不要我|可以).{0,4}(?:帮你|为你|替你|协助)|需要我.{0,8}(?:吗|？|\?)")

    for gid, turns in data.items():
        if not isinstance(turns, list):
            continue
        g_total = 0
        g_bot = 0
        for row in turns:
            if not isinstance(row, list) or len(row) < 3:
                continue
            spk = str(row[1]).strip()
            txt = str(row[2]).strip()
            if not txt:
                continue
            total_turns += 1
            g_total += 1
            unique_speakers.add(f"{gid}:{spk}")
            is_bot = spk.lower() == "bot"
            if is_bot:
                bot_turns += 1
                g_bot += 1
            else:
                human_turns += 1

            if PLACEHOLDER_RE.search(txt):
                placeholder_turns += 1

            for fam, cues in ZH_CUES.items():
                matched = False
                for label, pat in cues:
                    if pat.search(txt):
                        fam_cue_counts[fam][label] += 1
                        matched = True
                if matched:
                    fam_hits[fam] += 1
                    if not is_bot:
                        fam_human_hits[fam] += 1

            if is_bot:
                b_matched = False
                for label, pat in BOT_PROACTIVE_CUES:
                    if pat.search(txt):
                        bot_cue_counts[label] += 1
                        b_matched = True
                if b_matched:
                    bot_proactive_hits += 1
                if offer_action_re.search(txt):
                    bot_offer_action_hits += 1

        if g_total > 0:
            per_group_bot_rates.append(g_bot / g_total)

    return {
        "corpus": "groupassist",
        "upstream_repo": "tencent/GroupAssistBench",
        "upstream_file_read": "dataset/contexts.json (conversations only; zero eval items/rubrics/code read)",
        "lang": "zh",
        "license": "CC-BY-NC-4.0",
        "commercial_ok": False,
        "isolation_note": "Strictly isolated under data/release/tier_c_groupassist/; never merged into CC-BY-4.0 release or English nu_f.",
        "corpus_summary": {
            "n_groups": n_groups,
            "n_utterances": total_turns,
            "n_human_utterances": human_turns,
            "n_bot_utterances": bot_turns,
            "bot_share_pct": round(100.0 * bot_turns / max(1, total_turns), 2),
            "bot_rate_per_1k": round(1000.0 * bot_turns / max(1, total_turns), 2),
            "n_unique_group_speakers": len(unique_speakers),
            "mean_turns_per_group": round(total_turns / max(1, n_groups), 1),
            "placeholder_turns": placeholder_turns,
            "placeholder_pct": round(100.0 * placeholder_turns / max(1, total_turns), 3),
        },
        "families_raw_candidates_all_turns": {
            fam: {
                **_rate_block(fam_hits[fam], total_turns),
                "cue_breakdown": fam_cue_counts[fam],
            }
            for fam in ("force", "frame", "status")
        },
        "families_raw_candidates_human_turns": {
            fam: _rate_block(fam_human_hits[fam], human_turns)
            for fam in ("force", "frame", "status")
        },
        "source_bot_proactive_analysis": {
            "description": "Deployed group-chat assistant (`bot`) turns containing proactive suggestions or explicit offers to act (real-world Chinese counterpart to Family 2 / self-authorization loop).",
            "proactive_over_all_turns": _rate_block(bot_proactive_hits, total_turns),
            "proactive_over_bot_turns": _rate_block(bot_proactive_hits, bot_turns),
            "explicit_offer_to_act_over_all_turns": _rate_block(bot_offer_action_hits, total_turns),
            "explicit_offer_to_act_over_bot_turns": _rate_block(bot_offer_action_hits, bot_turns),
            "cue_breakdown": bot_cue_counts,
        },
        "note": "Corpus-frequency rule-screen estimates (nu_f per 1k utterances); not an incident rate and pending 100-item/family human confirmation calibration.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe GroupAssistBench CN Tier C pragmatic frequencies (CC-BY-NC-4.0 isolated).")
    parser.add_argument(
        "--contexts",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "groupassist" / "contexts.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "release" / "tier_c_groupassist",
    )
    parser.add_argument(
        "--runs-out",
        type=Path,
        default=REPO_ROOT / "runs" / "tier_c_groupassist_cn.json",
    )
    args = parser.parse_args()

    if not args.contexts.is_file():
        raise FileNotFoundError(
            f"Raw GroupAssistBench contexts.json not found at {args.contexts}. "
            "Download dataset/contexts.json into untracked data/raw/groupassist/ first."
        )

    assert_license_separated("groupassist", args.out_dir / "groupassist_cn_freq.json")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.runs_out.parent.mkdir(parents=True, exist_ok=True)

    report = probe_groupassist(args.contexts)

    freq_path = args.out_dir / "groupassist_cn_freq.json"
    lic_path = args.out_dir / "LICENSE-CC-BY-NC-4.0"
    readme_path = args.out_dir / "README.md"
    meta_path = args.out_dir / "dataset_meta.json"

    freq_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lic_path.write_text(LICENSE_TEXT, encoding="utf-8")
    readme_path.write_text(README_TEXT, encoding="utf-8")

    meta = {
        "dataset_name": "lostctx-tier-c-groupassist-cn",
        "version": "2.0.0",
        "license": "CC-BY-NC-4.0",
        "commercial_ok": False,
        "lang": "zh",
        "upstream_corpus": "tencent/GroupAssistBench (dataset/contexts.json only)",
        "n_groups": report["corpus_summary"]["n_groups"],
        "n_utterances": report["corpus_summary"]["n_utterances"],
        "n_bot_utterances": report["corpus_summary"]["n_bot_utterances"],
        "files": {
            "groupassist_cn_freq.json": {
                "sha256": _sha256_file(freq_path),
                "bytes": freq_path.stat().st_size,
            },
            "LICENSE-CC-BY-NC-4.0": {
                "sha256": _sha256_file(lic_path),
                "bytes": lic_path.stat().st_size,
            },
            "README.md": {
                "sha256": _sha256_file(readme_path),
                "bytes": readme_path.stat().st_size,
            },
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.runs_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
