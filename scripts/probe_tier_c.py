#!/usr/bin/env python3
"""Tier C real-corpus probe (AMI, Ubuntu IRC, MeetingBank) with strict license isolation (§11.5).

Downloads compact raw samples into gitignored `data/raw/` (never mixed into CC-BY release),
measures raw pragmatic constraint cue prevalence per 1,000 turns using `lostctx.seeds.mine`,
checks Ubuntu IRC bot (`ubottu`) presence, and writes a JSON summary report under `runs/`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lostctx.seeds.mine import (  # noqa: E402
    CorpusUtterance,
    estimate_corpus_rate,
    mine_candidates,
)

HEADERS = {"User-Agent": "lostctx-tierc-probe/1.0"}


def _fetch_json(url: str, timeout: int = 25) -> Any:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_hf_rows(dataset: str, config: str, split: str, n_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < n_rows:
        batch = min(50, n_rows - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch}"
        )
        data = _fetch_json(url)
        chunk = data.get("rows") or []
        if not chunk:
            break
        rows.extend(item["row"] for item in chunk)
        offset += len(chunk)
    return rows


def probe_ami(raw_dir: Path, n_meetings: int = 30) -> dict[str, Any]:
    """Fetch real speaker-tagged AMI meeting dialogues (CC-BY-4.0) and mine Force/Frame/Status."""
    rows = _fetch_hf_rows("TanveerAman/AMI-Corpus-Text-Summarization", "default", "train", n_meetings)
    out_path = raw_dir / "ami_probe.jsonl"
    utterances: list[CorpusUtterance] = []
    with out_path.open("w", encoding="utf-8") as fh:
        for m_idx, row in enumerate(rows, start=1):
            dlg = str(row.get("Dialogue") or "")
            summ = str(row.get("Summaries") or "")
            meeting_id = f"AMI-{m_idx:03d}"
            fh.write(json.dumps({"meeting_id": meeting_id, "summary": summ, "dialogue": dlg}, ensure_ascii=False) + "\n")
            for t_idx, line in enumerate(dlg.splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                m = re.match(r"^([A-Za-z0-9_]+)\s*:\s*(.+)$", line)
                if m:
                    spk, txt = m.group(1), m.group(2).strip()
                else:
                    spk, txt = "unknown", line
                if len(txt) < 3:
                    continue
                utterances.append(
                    CorpusUtterance(
                        corpus="ami",
                        dialog_id=meeting_id,
                        turn_id=f"{meeting_id}_t{t_idx}",
                        speaker=spk,
                        text=txt,
                        license="CC-BY-4.0",
                    )
                )

    fam_stats: dict[str, Any] = {}
    for fam in ("force", "frame", "status"):
        cands = mine_candidates(utterances, fam)
        est = estimate_corpus_rate(len(cands), len(utterances), confirm_rate=1.0)
        fam_stats[fam] = {
            "n_candidates": len(cands),
            "raw_rate_per_1k": round(est.rate_per_1k, 2),
            "examples": [
                {
                    "dialog_id": c.utterance.dialog_id,
                    "speaker": c.utterance.speaker,
                    "text": c.utterance.text[:180],
                    "cues": list(c.matched_cues),
                }
                for c in cands[:5]
            ],
        }
    return {
        "corpus": "ami",
        "license": "CC-BY-4.0",
        "source": "TanveerAman/AMI-Corpus-Text-Summarization",
        "n_meetings": len(rows),
        "n_utterances": len(utterances),
        "has_speaker_tags": True,
        "has_decision_summaries": all(bool(r.get("Summaries")) for r in rows),
        "families_raw_candidates": fam_stats,
    }


def probe_ubuntu_irc(raw_dir: Path, n_files: int = 10) -> dict[str, Any]:
    """Read real Ubuntu IRC disentanglement dev logs (CC-BY-4.0) and check bot presence + cues."""
    irc_re = re.compile(r"^(?:\[(?P<ts>[^\]]+)\]\s*)?<(?P<speaker>[^>]+)>\s*(?P<text>.+)$")
    dev_dir = raw_dir / "irc-disentanglement" / "data" / "dev"
    local_files = sorted(dev_dir.glob("*.ascii.txt"))[:n_files] if dev_dir.is_dir() else []

    fetched_files: list[str] = []
    utterances: list[CorpusUtterance] = []
    bot_turns: list[dict[str, str]] = []
    for fpath in local_files:
        fetched_files.append(fpath.name)
        for idx, line in enumerate(fpath.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            m = irc_re.match(line.strip())
            if not m:
                continue
            spk = m.group("speaker").strip()
            body = m.group("text").strip()
            ts = (m.group("ts") or "").strip()
            utterances.append(
                CorpusUtterance(
                    corpus="ubuntu_irc",
                    dialog_id=fpath.stem,
                    turn_id=f"{fpath.stem}_{idx}",
                    speaker=spk,
                    text=body,
                    ts=ts,
                    license="CC-BY-4.0",
                )
            )
            if "bot" in spk.lower() or spk.lower() in {"ubottu", "ubotu", "factoidbot"}:
                bot_turns.append({"file": fpath.stem, "speaker": spk, "text": body[:180]})

    if not utterances:
        return {"corpus": "ubuntu_irc", "status": "unavailable", "error": f"No *.ascii.txt in {dev_dir}"}

    fam_stats: dict[str, Any] = {}
    for fam in ("force", "frame", "status", "source"):
        cands = mine_candidates(utterances, fam)
        est = estimate_corpus_rate(len(cands), max(1, len(utterances)), confirm_rate=1.0)
        fam_stats[fam] = {
            "n_candidates": len(cands),
            "raw_rate_per_1k": round(est.rate_per_1k, 2),
            "examples": [
                {
                    "dialog_id": c.utterance.dialog_id,
                    "speaker": c.utterance.speaker,
                    "text": c.utterance.text[:180],
                    "cues": list(c.matched_cues),
                }
                for c in cands[:5]
            ],
        }
    return {
        "corpus": "ubuntu_irc",
        "license": "CC-BY-4.0",
        "files_fetched": fetched_files,
        "n_utterances": len(utterances),
        "n_bot_speaker_turns": len(bot_turns),
        "bot_rate_per_1k": round(1000.0 * len(bot_turns) / max(1, len(utterances)), 2),
        "bot_examples": bot_turns[:5],
        "families_raw_candidates": fam_stats,
    }


def probe_meetingbank(raw_dir: Path, n_segments: int = 50) -> dict[str, Any]:
    """Fetch real MeetingBank council segments (CC-BY-NC-SA-4.0; STRICTLY isolated under raw_dir/tier_c_meetingbank/)."""
    mb_dir = raw_dir / "tier_c_meetingbank"
    mb_dir.mkdir(parents=True, exist_ok=True)
    out_path = mb_dir / "meetingbank_probe.jsonl"
    rows = _fetch_hf_rows("huuuyeah/meetingbank", "default", "validation", n_segments)
    utterances: list[CorpusUtterance] = []
    motion_outcomes = 0
    motion_re = re.compile(
        r"\b(motion\s+(?:carries|passes|passed|failed|withdrawn|amended|tabled)|"
        r"withdraw\s+(?:the|my)\s+motion|amended\s+motion|motion\s+to\s+(?:amend|table|withdraw|reconsider))\b",
        re.IGNORECASE,
    )
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows, start=1):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            did = str(row.get("uid") or row.get("id") or f"mb-{idx}")
            transcript = str(row.get("transcript") or "")
            if motion_re.search(transcript) or motion_re.search(str(row.get("summary") or "")):
                motion_outcomes += 1
            segs = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", transcript) if len(s.strip()) >= 5]
            for s_idx, seg in enumerate(segs, start=1):
                utterances.append(
                    CorpusUtterance(
                        corpus="meetingbank",
                        dialog_id=did,
                        turn_id=f"{did}_s{s_idx}",
                        speaker="unknown",
                        text=seg,
                        license="CC-BY-NC-SA-4.0",
                    )
                )

    cands_status = mine_candidates(utterances, "status")
    est_status = estimate_corpus_rate(len(cands_status), max(1, len(utterances)), confirm_rate=1.0)
    cands_motion = [u for u in utterances if motion_re.search(u.text)]
    return {
        "corpus": "meetingbank",
        "license": "CC-BY-NC-SA-4.0 (ISOLATED)",
        "source": "huuuyeah/meetingbank (validation)",
        "n_segments": len(rows),
        "n_utterances": len(utterances),
        "has_speaker_field": False,
        "segments_with_recoverable_motion_outcome": motion_outcomes,
        "motion_outcome_utterances": len(cands_motion),
        "motion_examples": [{"dialog_id": u.dialog_id, "text": u.text[:180]} for u in cands_motion[:5]],
        "status_raw_candidates": {
            "n_candidates": len(cands_status),
            "raw_rate_per_1k": round(est_status.rate_per_1k, 2),
            "examples": [
                {"dialog_id": c.utterance.dialog_id, "text": c.utterance.text[:180], "cues": list(c.matched_cues)}
                for c in cands_status[:5]
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe Tier C real corpora (AMI, Ubuntu IRC, MeetingBank).")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "runs" / "tier_c_probe.json")
    args = parser.parse_args()

    raw_dir = REPO_ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "ami": probe_ami(raw_dir, n_meetings=30),
        "ubuntu_irc": probe_ubuntu_irc(raw_dir, n_files=5),
        "meetingbank": probe_meetingbank(raw_dir, n_segments=50),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact console summary
    for k, v in report.items():
        print(f"=== {k} ({v.get('license')}) ===")
        print("  n_utterances:", v.get("n_utterances"), "status:", v.get("status", "ok"))
        if "families_raw_candidates" in v:
            for fam, fs in v["families_raw_candidates"].items():
                print(f"  {fam}: {fs['n_candidates']} ({fs['raw_rate_per_1k']}/1k)")
        if "n_bot_speaker_turns" in v:
            print(f"  bot_turns: {v['n_bot_speaker_turns']} ({v['bot_rate_per_1k']}/1k)")
        if "status_raw_candidates" in v:
            sc = v["status_raw_candidates"]
            print(f"  status: {sc['n_candidates']} ({sc['raw_rate_per_1k']}/1k), motion_segments: {v['segments_with_recoverable_motion_outcome']}/{v['n_segments']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
