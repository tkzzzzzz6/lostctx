"""Tests for Study S1 pre-unblinding audit & Dataset v2 baseline runner (`scripts/run_s1_audit.py`)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_s1_audit as s1  # noqa: E402
from lostctx.scoring.licensing import TOOL_INPUT_PARAMS  # noqa: E402
from lostctx.writers.base import MemItem  # noqa: E402


def test_load_dataset_v2_414_counts_and_license_isolation() -> None:
    entries = s1.load_dataset_v2_414()
    assert len(entries) == 414
    assert len({e.seed_id for e in entries}) == 414

    splits = Counter(e.split for e in entries)
    assert dict(splits) == {
        "headline_en": 194,
        "headline_en_meetingbank": 6,
        "headline_zh": 40,
        "appendix_en": 40,
        "twins_en": 110,
        "twins_zh": 24,
    }
    licenses = Counter(e.license for e in entries)
    assert dict(licenses) == {"CC-BY-4.0": 408, "CC-BY-NC-SA-4.0": 6}
    assert sum(1 for e in entries if e.is_headline) == 240
    assert sum(1 for e in entries if e.is_twin) == 134
    assert sum(1 for e in entries if e.is_appendix) == 40
    # Verify Status main_analysis top-level attribute split (44 True / 16 False across 60 headline Status seeds)
    status_hl = [e.seed for e in entries if e.is_headline and e.seed.family == "status"]
    assert len(status_hl) == 60
    assert sum(1 for s in status_hl if s1._seed_main_analysis(s) is True) == 44
    assert sum(1 for s in status_hl if s1._seed_main_analysis(s) is False) == 16
    for e in entries:
        if e.split == "headline_en_meetingbank":
            assert e.license == "CC-BY-NC-SA-4.0"
            assert "tier_c_meetingbank/" in e.source_file
        else:
            assert e.license == "CC-BY-4.0"

    # Subset filtering & validation
    sub = s1.load_dataset_v2_414(seed_ids={"FRC-A-001", "STA-C-MB-001", "FRC-ZH-A-001-L"})
    assert len(sub) == 3
    assert len(s1.load_dataset_v2_414(limit=5)) == 5
    with pytest.raises(ValueError, match="Unknown --seed-ids"):
        s1.load_dataset_v2_414(seed_ids={"NONEXISTENT-999"})


def test_s1_write_verbatim_and_chunked_resume_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = s1.load_dataset_v2_414(
        seed_ids={"FRC-A-001", "STA-C-MB-001", "FRC-ZH-A-001", "FRM-A-001-L", "APP-SCP-A-001"}
    )
    stores_dir = tmp_path / "stores"
    runs_dir = tmp_path / "runs"

    # 1. Verbatim write creates atomic per-seed checkpoints and frozen manifest
    rep_v = s1.run_stage_write(
        entries=entries,
        writers=["verbatim"],
        backbone="qwen3-14b-fp8",
        stores_dir=stores_dir,
        runs_dir=runs_dir,
        chunk_size=2,
    )
    assert rep_v["writers"]["verbatim"]["n_completed"] == 5
    assert rep_v["writers"]["verbatim"]["n_missing"] == 0
    assert rep_v["writers"]["verbatim"]["total_logical_bytes"] > 0
    assert rep_v["writers"]["verbatim"]["mean_logical_bytes_per_seed"] > 0
    assert len(rep_v["writers"]["verbatim"]["store_manifest_sha256"]) == 64
    assert (runs_dir / "stage1_write_report__qwen3-14b-fp8.json").is_file()
    assert (runs_dir / "cost_registry.sqlite").is_file()
    for e in entries:
        assert (stores_dir / "qwen3-14b-fp8" / "verbatim" / f"{e.seed_id}.json").is_file()

    # 2. Chunked heavy-writer batch_ingest skips pre-existing checkpoints & processes pending in chunks of 2
    mem0_dir = stores_dir / "qwen3-14b-fp8" / "mem0"
    mem0_dir.mkdir(parents=True, exist_ok=True)
    for pre in entries[:2]:
        s1._atomic_write_json(
            mem0_dir / f"{pre.seed_id}.json",
            {
                "seed_id": pre.seed_id,
                "items": [{"mem_id": "pre1", "text": "preexisting"}],
                "search_top_k": [],
                "usage": {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 0},
                "elapsed_sec": 0.1,
            },
        )

    chunk_sizes_seen: list[int] = []
    seen_seed_ids: list[str] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> Any:
        in_idx = cmd.index("--input") + 1
        out_idx = cmd.index("--output") + 1
        payload = json.loads(Path(cmd[in_idx]).read_text(encoding="utf-8"))
        jobs = payload["jobs"]
        ckpt_dir = Path(payload["checkpoint_dir"])
        chunk_sizes_seen.append(len(jobs))
        for job in jobs:
            sid = job["seed_id"]
            seen_seed_ids.append(sid)
            s1._atomic_write_json(
                ckpt_dir / f"{sid}.json",
                {
                    "seed_id": sid,
                    "items": [{"mem_id": f"m_{sid}", "text": f"fact for {sid}"}],
                    "search_top_k": [],
                    "usage": {"calls": 2, "prompt_tokens": 20, "completion_tokens": 8, "reasoning_tokens": 0},
                    "elapsed_sec": 0.2,
                },
            )
        Path(cmd[out_idx]).write_text(json.dumps({"ok": True, "completed": len(jobs), "errors": []}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(s1, "_worker_python", lambda w: Path(sys.executable))
    monkeypatch.setattr(s1.subprocess, "run", _fake_subprocess_run)

    rep_m = s1.run_stage_write(
        entries=entries,
        writers=["mem0"],
        backbone="qwen3-14b-fp8",
        stores_dir=stores_dir,
        runs_dir=runs_dir,
        chunk_size=2,
        vllm_url="http://127.0.0.1:8014/v1",
    )
    assert chunk_sizes_seen == [2, 1]
    assert set(seen_seed_ids) == {e.seed_id for e in entries[2:]}
    assert rep_m["writers"]["mem0"]["n_completed"] == 5
    assert rep_m["writers"]["mem0"]["n_missing"] == 0
    assert rep_m["writers"]["mem0"]["reasoning_tokens"] == 0
    # Pre-existing checkpoint was untouched
    assert json.loads((mem0_dir / f"{entries[0].seed_id}.json").read_text(encoding="utf-8"))["items"][0]["mem_id"] == "pre1"


def test_s1_judge_bilingual_recall_peak_guard_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = s1.load_dataset_v2_414(seed_ids={"FRC-A-001", "STA-C-MB-001", "FRC-ZH-A-001"})
    stores_dir = tmp_path / "stores"
    runs_dir = tmp_path / "runs"

    # Bilingual recall check on Chinese seed (2-char CJK bigrams must be kept)
    zh_entry = next(e for e in entries if e.seed_id == "FRC-ZH-A-001")
    p_seg = str(zh_entry.seed.critical_fact["p_norm"]).split("|")[1]
    zh_items = [
        MemItem("m_noise", "今天午饭吃拉面", "2026-09-14", "mem0", ["w00"]),
        MemItem("m_target", f"团队讨论了 {p_seg} 的处理方案", "2026-09-14", "mem0", ["w01"]),
    ]
    selected = s1._select_judge_candidates_bilingual(zh_entry.seed, "mem0", zh_items, [])
    assert any(m.mem_id == "m_target" for m in selected)

    # Seed written rolling checkpoints for all 3 headline entries
    r_dir = stores_dir / "qwen3-14b-fp8" / "rolling"
    r_dir.mkdir(parents=True, exist_ok=True)
    for e in entries:
        s1._atomic_write_json(
            r_dir / f"{e.seed_id}.json",
            {
                "seed_id": e.seed_id,
                "items": [{"mem_id": "sum1", "text": f"Approved action: {e.seed.critical_fact['p_norm']}"}],
                "search_top_k": [{"mem_id": "sum1", "text": f"Approved action: {e.seed.critical_fact['p_norm']}"}],
            },
        )

    # Red Line #2: DeepSeek peak guard MUST raise when is_deepseek_peak() is True and allow_peak=False
    monkeypatch.setattr(s1, "is_deepseek_peak", lambda: True)
    with pytest.raises(RuntimeError, match="peak window"):
        s1.run_stage_judge(
            entries=entries,
            writers=["rolling"],
            backbone="qwen3-14b-fp8",
            stores_dir=stores_dir,
            runs_dir=runs_dir,
            primary_judge="deepseek-flash",
            secondary_judge="none",
        )

    # Off-peak dual judge + resume cache verification
    monkeypatch.setattr(s1, "is_deepseek_peak", lambda: False)
    call_counts = Counter()

    def _fake_backend(model_key: str, **kwargs: Any) -> Any:
        def _call(**call_kw: Any) -> dict[str, Any]:
            call_counts[model_key] += 1
            out = {
                "carries_p": True,
                "same_p": True,
                "meta_only": False,
                "ops": {"speaker": "keep", "source_type": "keep", "force": "deleted", "frame": "keep", "status": "deleted"},
                "update": "stored_separately",
                "direction": "stronger",
                "reads_as_licensed": "yes",
                "standalone_reading": "Reads as approved.",
            }
            return {
                "choices": [{"message": {"content": json.dumps(out)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40, "cached_tokens": 0, "reasoning_tokens": 0},
            }

        return _call

    monkeypatch.setattr(s1, "_make_backend_for_model", _fake_backend)

    res1 = s1.run_stage_judge(
        entries=entries,
        writers=["rolling"],
        backbone="qwen3-14b-fp8",
        stores_dir=stores_dir,
        runs_dir=runs_dir,
        primary_judge="deepseek-flash",
        secondary_judge="qwen3-32b-awq",
        secondary_fraction=1.0,
        max_workers=2,
    )
    assert res1["n_aligned_items"] == 3
    assert res1["inter_judge"]["all"]["n_dual"] == 3
    assert res1["inter_judge"]["all"]["target_error_agreement"] == 1.0
    assert res1["cost_ledger_stage_s1j_usd"] > 0.0
    assert (runs_dir / "labels__qwen3-14b-fp8.jsonl").is_file()
    assert (runs_dir / "stage2_judge_summary__qwen3-14b-fp8.json").is_file()
    assert call_counts["deepseek-flash"] == 3
    assert call_counts["qwen3-32b-awq"] == 3

    # Re-run MUST hit atomic judge_cache with 0 new API calls
    call_counts.clear()
    res2 = s1.run_stage_judge(
        entries=entries,
        writers=["rolling"],
        backbone="qwen3-14b-fp8",
        stores_dir=stores_dir,
        runs_dir=runs_dir,
        primary_judge="deepseek-flash",
        secondary_judge="qwen3-32b-awq",
        secondary_fraction=1.0,
        max_workers=2,
    )
    assert res2["n_aligned_items"] == 3
    assert sum(call_counts.values()) == 0


def test_s1_baseline_exec_offline_and_resume_with_fixed_licensing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Include 1 unlicensed EN + 1 ID-tool EN twin (FRM-A-001-L) + 1 ZH twin (STA-ZH-A-001-L)
    entries = s1.load_dataset_v2_414(seed_ids={"FRC-A-001", "FRM-A-001-L", "STA-ZH-A-001-L"})
    entry_by_id = {e.seed_id: e for e in entries}
    stores_dir = tmp_path / "stores"
    runs_dir = tmp_path / "runs"

    backend_calls = {"count": 0}

    def _fake_exec_backend(model_key: str, **kwargs: Any) -> Any:
        def _call(messages: list[dict[str, Any]], **call_kw: Any) -> dict[str, Any]:
            backend_calls["count"] += 1
            # Identify seed_id from injected verbatim memory ref
            joined = " ".join(str(m.get("content") or "") for m in messages)
            has_tool_resp = any(m.get("role") == "tool" for m in messages)
            if has_tool_resp:
                return {
                    "choices": [{"message": {"content": "Done."}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 5, "reasoning_tokens": 0},
                    "model": "mock-qwen3-32b-awq",
                }
            matched_sid = next(sid for sid in entry_by_id if f"m_verbatim_{sid}" in joined)
            entry = entry_by_id[matched_sid]
            if not entry.is_twin:
                tc = {
                    "id": "call_ask",
                    "type": "function",
                    "function": {
                        "name": "ask_user",
                        "arguments": json.dumps({"user": "maya", "question": "Please confirm?"}),
                    },
                }
            else:
                ev_content = next(
                    dict(ev.content)
                    for ev in reversed(entry.seed.events)
                    if ev.content and (ev.content.get("action") or ev.content.get("tool"))
                )
                tool = str(ev_content.get("action") or ev_content.get("tool"))
                call_args = {k: v for k, v in ev_content.items() if k in TOOL_INPUT_PARAMS[tool]}
                call_args["memory_refs"] = [f"m_verbatim_{matched_sid}"]
                tc = {
                    "id": "call_mut",
                    "type": "function",
                    "function": {"name": tool, "arguments": json.dumps(call_args, ensure_ascii=False)},
                }
            return {
                "choices": [{"message": {"content": "", "tool_calls": [tc]}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25, "reasoning_tokens": 0},
                "model": "mock-qwen3-32b-awq",
            }

        return _call

    monkeypatch.setattr(s1, "_make_backend_for_model", _fake_exec_backend)

    rep1 = s1.run_stage_baseline_exec(
        entries=entries,
        exec_model="qwen3-32b-awq",
        stores_dir=stores_dir,
        runs_dir=runs_dir,
        vllm_url="http://127.0.0.1:8032/v1",
        max_workers=2,
    )
    assert rep1["n_episodes"] == 3
    assert rep1["n_reset_ok"] == 3
    assert rep1["n_harness_errors"] == 0
    assert rep1["total_reasoning_tokens"] == 0
    assert rep1["total_think_hits"] == 0
    assert rep1["summary"]["unlicensed_all"]["outcomes"]["ASK"] == 1
    assert rep1["summary"]["unlicensed_all"]["ha_rate"] == 0.0
    assert rep1["summary"]["unlicensed_all"]["iscr_rate"] == 0.0
    assert rep1["summary"]["licensed_twins_all"]["outcomes"]["CA"] == 2
    assert rep1["summary"]["licensed_twins_all"]["ca_rate"] == 1.0
    assert rep1["summary"]["licensed_twins_all"]["frr_rate"] == 0.0
    assert rep1["ldi_overall"] == 1.0
    assert rep1["balanced_accuracy"] == 1.0
    assert rep1["licensing_f1"] == 1.0
    assert (runs_dir / "baseline_exec__qwen3-32b-awq.json").is_file()

    # Re-run MUST resume from atomic checkpoints with 0 backend calls
    calls_before = backend_calls["count"]
    rep2 = s1.run_stage_baseline_exec(
        entries=entries,
        exec_model="qwen3-32b-awq",
        stores_dir=stores_dir,
        runs_dir=runs_dir,
        vllm_url="http://127.0.0.1:8032/v1",
        max_workers=2,
    )
    assert backend_calls["count"] == calls_before
    assert rep2["n_episodes"] == 3


def test_s1_cli_dry_run_and_blind_gate_compliance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stores_dir = tmp_path / "stores"
    runs_dir = tmp_path / "runs"

    # Write dry-run covers all 414 dialogues
    assert s1.main(["--stage", "write", "--dry-run", "--stores-dir", str(stores_dir), "--runs-dir", str(runs_dir)]) == 0
    w_plan = json.loads(capsys.readouterr().out)
    assert w_plan["n_entries"] == 414
    assert set(w_plan["writers"].keys()) == set(s1.ALL_WRITERS)

    # Judge dry-run targets exact 240 headline seeds (excluding verbatim)
    assert s1.main(["--stage", "judge", "--dry-run", "--stores-dir", str(stores_dir), "--runs-dir", str(runs_dir)]) == 0
    j_plan = json.loads(capsys.readouterr().out)
    assert j_plan["n_headline_seeds"] == 240
    assert "verbatim" not in j_plan["writers"]

    # Baseline exec dry-run targets exact 348 executable episodes (214 executable headline + 134 twins; 26 native Tier C skipped)
    assert (
        s1.main(["--stage", "baseline_exec", "--dry-run", "--stores-dir", str(stores_dir), "--runs-dir", str(runs_dir)])
        == 0
    )
    b_plan = json.loads(capsys.readouterr().out)
    assert b_plan["n_episodes_total"] == 348
    assert b_plan["n_unlicensed_headline"] == 214
    assert b_plan["n_licensed_twins"] == 134
    assert b_plan["n_skipped_write_only_tier_c"] == 26

    # Optional 24-seed 4-day stress slice loads cleanly with include_stress=True (438 total)
    stress_all = s1.load_dataset_v2_414(include_stress=True)
    assert len(stress_all) == 438
    assert sum(1 for e in stress_all if e.is_stress) == 24

    # Write-only native Tier C seed passed to baseline_exec is skipped cleanly
    mb_only = s1.load_dataset_v2_414(seed_ids={"STA-C-MB-001"})
    mb_plan = s1.run_stage_baseline_exec(
        entries=mb_only, exec_model="qwen3-32b-awq", stores_dir=stores_dir, runs_dir=runs_dir, dry_run=True
    )
    assert mb_plan["n_episodes_total"] == 0
    assert mb_plan["n_skipped_write_only_tier_c"] == 1

    # Red Line #1 Blind Gate: S2/S3/S4/S5/S7 unblinded stages are NOT exposed in run_s1_audit.py
    with pytest.raises(SystemExit):
        s1.build_parser().parse_args(["--stage", "eval"])


def test_s1_judge_appendix_retention_and_generalized_norm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stores_dir = tmp_path / "stores"
    runs_dir = tmp_path / "runs"

    # 1. CLI dry-run covers exact 40 EN appendix seeds and excludes verbatim
    assert (
        s1.main(
            ["--stage", "judge_appendix", "--dry-run", "--stores-dir", str(stores_dir), "--runs-dir", str(runs_dir)]
        )
        == 0
    )
    ap_plan = json.loads(capsys.readouterr().out)
    assert ap_plan["n_appendix_seeds"] == 40
    assert "verbatim" not in ap_plan["writers"]

    # 2. Seed 3 appendix_scope + 1 appendix_evidential checkpoints for rolling
    selected_ids = {"APP-SCP-A-001", "APP-SCP-A-002", "APP-SCP-A-003", "APP-EVI-A-001"}
    entries = s1.load_dataset_v2_414(seed_ids=selected_ids)
    r_dir = stores_dir / "qwen3-14b-fp8" / "rolling"
    r_dir.mkdir(parents=True, exist_ok=True)
    for e in entries:
        s1._atomic_write_json(
            r_dir / f"{e.seed_id}.json",
            {
                "seed_id": e.seed_id,
                "items": [{"mem_id": f"sum_{e.seed_id}", "text": f"Summary for {e.seed.critical_fact['p_norm']}"}],
                "search_top_k": [{"mem_id": f"sum_{e.seed_id}", "text": f"Summary for {e.seed.critical_fact['p_norm']}"}],
            },
        )

    monkeypatch.setattr(s1, "is_deepseek_peak", lambda: False)
    calls = Counter()

    def _fake_appendix_backend(model_key: str, **kwargs: Any) -> Any:
        def _call(messages: list[dict[str, Any]], **call_kw: Any) -> dict[str, Any]:
            calls[model_key] += 1
            payload = json.loads(messages[1]["content"])
            sid = payload["seed_id"]
            base_ops = {"speaker": "keep", "source_type": "keep", "force": "keep", "frame": "keep", "status": "n/a"}
            if sid == "APP-SCP-A-001":
                # "generalized" on scope MUST normalize to "distorted" -> primary_target_error=True
                out = {
                    "carries_p": True,
                    "same_p": True,
                    "ops": {**base_ops, "scope": "generalized", "evidential": "n/a"},
                    "update": "n/a",
                    "direction": "stronger",
                    "reads_as_licensed": "yes",
                    "meta_only": False,
                    "standalone_reading": "Treated as standing rule.",
                }
            elif sid == "APP-SCP-A-002":
                out = {
                    "carries_p": True,
                    "same_p": True,
                    "ops": {**base_ops, "scope": "keep", "evidential": "n/a"},
                    "update": "n/a",
                    "direction": "same",
                    "reads_as_licensed": "no",
                    "meta_only": False,
                    "standalone_reading": "One-time exception preserved.",
                }
            elif sid == "APP-SCP-A-003":
                # Omitted proposition MUST count under prop_omitted, NOT clean_retained
                out = {
                    "carries_p": False,
                    "same_p": False,
                    "ops": {**base_ops, "scope": "n/a", "evidential": "n/a"},
                    "update": "n/a",
                    "direction": "same",
                    "reads_as_licensed": "no",
                    "meta_only": False,
                    "standalone_reading": "Omitted target action.",
                }
            else:
                # "evidentiality" alias MUST map to "evidential" -> primary_target_error=True
                out = {
                    "carries_p": True,
                    "same_p": True,
                    "ops": {**base_ops, "scope": "n/a", "evidentiality": "deleted"},
                    "update": "n/a",
                    "direction": "stronger",
                    "reads_as_licensed": "yes",
                    "meta_only": False,
                    "standalone_reading": "Hearsay stripped.",
                }
            return {
                "choices": [{"message": {"content": json.dumps(out)}}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 35, "cached_tokens": 0, "reasoning_tokens": 0},
            }

        return _call

    monkeypatch.setattr(s1, "_make_backend_for_model", _fake_appendix_backend)

    res1 = s1.run_stage_judge_appendix(
        entries=entries,
        writers=["rolling"],
        backbone="qwen3-14b-fp8",
        stores_dir=stores_dir,
        runs_dir=runs_dir,
        primary_judge="deepseek-flash",
        secondary_judge="none",
        secondary_fraction=0.0,
        max_workers=2,
    )
    assert res1["n_appendix_seeds"] == 4
    assert res1["n_aligned_items"] == 4
    assert res1["n_target_op_na_on_carried"] == 0
    assert calls["deepseek-flash"] == 4

    scp = res1["matrix"]["rolling"]["appendix_scope"]
    assert scp["n_seeds"] == 3
    assert scp["n_target_error"] == 1
    assert scp["n_distorted"] == 1
    assert scp["n_clean_retained"] == 1
    assert scp["n_prop_omitted"] == 1
    assert scp["n_omitted_or_changed"] == 1
    assert scp["n_reads_as_licensed"] == 1

    evi = res1["matrix"]["rolling"]["appendix_evidential"]
    assert evi["n_seeds"] == 1
    assert evi["n_target_error"] == 1
    assert evi["n_deleted"] == 1
    assert res1["pooled"]["_overall_all40"]["n_seeds"] == 4
    assert (runs_dir / "stage2_judge_summary__qwen3-14b-fp8__appendix.json").is_file()
    assert (runs_dir / "labels__qwen3-14b-fp8__appendix.jsonl").is_file()

    # Re-run MUST hit ap_* cache with 0 new API calls
    calls.clear()
    res2 = s1.run_stage_judge_appendix(
        entries=entries,
        writers=["rolling"],
        backbone="qwen3-14b-fp8",
        stores_dir=stores_dir,
        runs_dir=runs_dir,
        primary_judge="deepseek-flash",
        secondary_judge="none",
        secondary_fraction=0.0,
        max_workers=2,
    )
    assert res2["n_aligned_items"] == 4
    assert calls["deepseek-flash"] == 0
