"""Comprehensive unit tests for lostctx.common, manifest freeze, scripts, and configs."""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from lostctx.common.cost import (
    CAPS,
    BudgetExceeded,
    CostLedger,
    PriceEventBlocked,
    is_deepseek_peak,
)
from lostctx.common.llm import LLMClient
from lostctx.common.manifest import canonical_json, freeze, sha256_bytes, sha256_file
from lostctx.common.registry import RunRegistry
from lostctx.common.stats import (
    agreement_summary,
    cluster_bootstrap_ci,
    cohens_kappa,
    exact_mcnemar,
    exact_mcnemar_from_pairs,
    fit_logit_glmm,
    holm_bonferroni,
    pabak,
    tost_equivalence,
    wilson_ci,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str) -> Any:
    script = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# CostLedger tests
# ---------------------------------------------------------------------------
class TestCostLedger:
    def test_haiku_over_100k_tier_and_alert(self) -> None:
        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            d = dt.date(2026, 11, 1)
            low_cost = ledger.record(
                "S2",
                "claude-haiku-5.5",
                {"prompt_tokens": 100_000, "completion_tokens": 1_000},
                when=d,
            )
            # 100k * $0.10/1M + 1k * $0.50/1M = 0.01 + 0.0005
            assert low_cost == pytest.approx(0.0105, rel=1e-6)
            assert ledger.alerts == []

            high_cost = ledger.record(
                "S2",
                "claude-haiku-5.5",
                {"prompt_tokens": 100_001, "completion_tokens": 1_000},
                when=d,
            )
            # 100,001 * $0.50/1M + 1k * $2.50/1M = 0.0500005 + 0.0025
            assert high_cost == pytest.approx(0.0525005, rel=1e-6)
            assert len(ledger.alerts) == 1
            assert ">100k" in ledger.alerts[0]

    def test_deepseek_thinking_raises_and_peak_doubles(self) -> None:
        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            d = dt.date(2026, 11, 10)
            with pytest.raises(RuntimeError, match="thinking"):
                ledger.record(
                    "S1j",
                    "deepseek-flash",
                    {"prompt_tokens": 10_000, "completion_tokens": 500, "reasoning_tokens": 12},
                    when=d,
                )

            offpeak = ledger.record(
                "S1j",
                "deepseek-flash",
                {"prompt_tokens": 1_000_000, "completion_tokens": 0},
                when=d,
                peak=False,
            )
            peak = ledger.record(
                "S1j",
                "deepseek-flash",
                {"prompt_tokens": 1_000_000, "completion_tokens": 0},
                when=d,
                peak=True,
            )
            assert offpeak == pytest.approx(0.15, rel=1e-6)
            assert peak == pytest.approx(0.30, rel=1e-6)

            # Weekday UTC 02:30 -> peak; Weekday UTC 14:00 -> off-peak; Saturday UTC 02:30 -> off-peak
            assert is_deepseek_peak(dt.datetime(2026, 11, 10, 2, 30, tzinfo=dt.timezone.utc)) is True
            assert is_deepseek_peak(dt.datetime(2026, 11, 10, 14, 0, tzinfo=dt.timezone.utc)) is False
            assert is_deepseek_peak(dt.datetime(2026, 11, 14, 2, 30, tzinfo=dt.timezone.utc)) is False

    def test_stage_120_percent_stop_loss(self) -> None:
        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            # S7 envelope is $2.0 -> 120% = $2.40
            # claude-sonnet-5.5 input is $2/1M -> 1.0M tokens = $2.00 (allowed)
            c1 = ledger.record(
                "S7",
                "claude-sonnet-5.5",
                {"prompt_tokens": 1_000_000, "completion_tokens": 0},
                when=dt.date(2026, 12, 10),
            )
            assert c1 == pytest.approx(2.0)

            # Adding another $0.50 pushes S7 to $2.50 > $2.40 -> BudgetExceeded
            with pytest.raises(BudgetExceeded, match="S7"):
                ledger.record(
                    "S7",
                    "claude-sonnet-5.5",
                    {"prompt_tokens": 250_000, "completion_tokens": 0},
                    when=dt.date(2026, 12, 10),
                )

    def test_project_hard_cap_950(self) -> None:
        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            reg.add_cost("human_contracts", "prolific", 949.5)
            # Adding $1.00 under an uncapped stage name still trips the $950 project cap
            with pytest.raises(BudgetExceeded, match="950"):
                ledger.record(
                    "misc_audit",
                    "claude-sonnet-5.5",
                    {"prompt_tokens": 500_000, "completion_tokens": 0},
                    when=dt.date(2026, 12, 10),
                )

    def test_gemini_2027_01_01_date_pricing_and_block(self) -> None:
        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            # Date-effective price table switches to 2x on 2027-01-01
            p_before = ledger.price("gemini-3.8-flash", dt.date(2026, 12, 31), 1000)
            p_after = ledger.price("gemini-3.8-flash", dt.date(2027, 1, 1), 1000)
            assert p_before[1] == pytest.approx(0.75)
            assert p_after[1] == pytest.approx(1.50)

            # Call allowed before 2027-01-01
            cost_ok = ledger.record(
                "seed_gen",
                "gemini-3.8-flash",
                {"prompt_tokens": 1_000_000, "completion_tokens": 0},
                when=dt.date(2026, 12, 31),
            )
            assert cost_ok == pytest.approx(0.75)

            # Blocked on/after 2027-01-01
            with pytest.raises(PriceEventBlocked):
                ledger.record(
                    "seed_gen",
                    "gemini-3.8-flash",
                    {"prompt_tokens": 1_000, "completion_tokens": 100},
                    when=dt.date(2027, 1, 1),
                )

    def test_baseline_allowed_rule(self) -> None:
        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            reg.add_cost("S1w", "gpt-6-luna", 200.0)
            reg.add_commitment("AN2", 320.0)
            reg.add_commitment("AN1", 64.0)
            # spent (200) + committed (384) + baseline (96) + margin (20) = 700 -> room = 250
            assert ledger.baseline_allowed(forecast_remaining=250.0) is True
            assert ledger.baseline_allowed(forecast_remaining=250.01) is False
            assert CAPS["project"] == 950.0


# ---------------------------------------------------------------------------
# RunRegistry & blind inclusion hash gate tests
# ---------------------------------------------------------------------------
class TestRunRegistry:
    def test_blind_inclusion_hash_gate(self, tmp_path: Path) -> None:
        db = tmp_path / "registry.sqlite"
        with RunRegistry(db) as reg:
            assert reg.get_inclusion_hash("s2_main") is None
            with pytest.raises(RuntimeError, match="Blind inclusion hash gate"):
                reg.require_inclusion_hash("s2_main")
            with pytest.raises(RuntimeError, match="Blind inclusion hash gate"):
                reg.require_inclusion_hash()

            digest = sha256_bytes(b'{"pair_id":"p1","category":"single"}\n')
            reg.register_inclusion_hash("s2_main", digest, path="prereg/inclusion_v1.jsonl")
            assert reg.get_inclusion_hash("s2_main") == digest
            assert reg.require_inclusion_hash("s2_main") == digest
            assert reg.require_inclusion_hash() == digest
            assert reg.require_inclusion_hash("s2_main", expected_sha256=digest) == digest

            with pytest.raises(RuntimeError, match="mismatch"):
                reg.require_inclusion_hash("s2_main", expected_sha256="deadbeef")

            # Other unregistered scopes remain blocked
            with pytest.raises(RuntimeError, match="Blind inclusion hash gate"):
                reg.require_inclusion_hash("s5_fixes")

    def test_runs_and_commitments_roundtrip(self) -> None:
        with RunRegistry(":memory:") as reg:
            reg.add_commitment("AN0", 27.0)
            reg.add_commitment("AN1", 64.0)
            assert reg.committed() == pytest.approx(91.0)
            reg.release_commitment("AN0")
            assert reg.committed() == pytest.approx(64.0)

            reg.record_run(
                "run_001",
                study="S2_main",
                manifest_sha256="abc123",
                model="gpt-6-luna",
                model_version="gpt-6-luna-2026-10-01",
                seed_id="seed_01",
                temperature=0.0,
            )
            runs = reg.list_runs(study="S2_main")
            assert len(runs) == 1
            assert runs[0]["model_version"] == "gpt-6-luna-2026-10-01"


# ---------------------------------------------------------------------------
# Manifest freezing tests
# ---------------------------------------------------------------------------
class TestManifest:
    def test_canonical_json_key_order_independent(self) -> None:
        a = {"b": 1, "a": {"y": 2, "x": 3}}
        b = {"a": {"x": 3, "y": 2}, "b": 1}
        assert canonical_json(a) == canonical_json(b)

    def test_freeze_deterministic_and_sensitive_to_changes(self, tmp_path: Path) -> None:
        # Create minimal self-contained repo layout under tmp_path
        (tmp_path / "configs" / "studies").mkdir(parents=True)
        (tmp_path / "configs" / "writers").mkdir(parents=True)
        (tmp_path / "configs" / "prompts").mkdir(parents=True)
        (tmp_path / "configs" / "lexicons").mkdir(parents=True)

        (tmp_path / "configs" / "budget.yaml").write_text("project_cap_usd: 950\n", encoding="utf-8")
        (tmp_path / "configs" / "models.yaml").write_text("executors: {}\n", encoding="utf-8")
        (tmp_path / "configs" / "studies" / "s2_main.yaml").write_text("study: S2_main\n", encoding="utf-8")
        (tmp_path / "configs" / "writers" / "mem0.yaml").write_text("writer: mem0\n", encoding="utf-8")
        (tmp_path / "configs" / "prompts" / "x1_en.md").write_text("Keep constraints.\n", encoding="utf-8")
        (tmp_path / "configs" / "lexicons" / "cues.yaml").write_text("en: {}\n", encoding="utf-8")

        out_file = tmp_path / "frozen.json"
        with RunRegistry(":memory:") as reg:
            d1, m1 = freeze(tmp_path, study="s2_main", registry=reg, output_path=out_file)
            d2, _ = freeze(tmp_path, study="s2_main", registry=reg)
            assert d1 == d2
            assert sha256_file(out_file) == d1
            assert reg.get_manifest(d1) is not None
            assert "configs/studies/s2_main.yaml" in m1["files"]

            # Modifying a prompt must change the manifest hash
            (tmp_path / "configs" / "prompts" / "x1_en.md").write_text("Keep ALL constraints.\n", encoding="utf-8")
            d3, _ = freeze(tmp_path, study="s2_main", registry=reg)
            assert d3 != d1


# ---------------------------------------------------------------------------
# LLMClient tests
# ---------------------------------------------------------------------------
class TestLLMClient:
    def test_mock_client_billing_caching_and_retries(self, tmp_path: Path) -> None:
        calls = {"count": 0}

        def fake_backend(**kwargs: Any) -> dict[str, Any]:
            calls["count"] += 1
            if calls["count"] == 1:
                raise ConnectionError("transient blip")
            return {
                "model": "gpt-6-luna-2026-10-15",
                "choices": [{"message": {"content": '{"status": "ok"}'}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 0},
            }

        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            client = LLMClient(
                ledger=ledger,
                default_model="gpt-6-luna",
                default_stage="S0",
                cache_dir=tmp_path / "cache",
                max_retries=2,
                retry_backoff=0.0,
                client_fn=fake_backend,
            )
            r1 = client.chat([{"role": "user", "content": "ping"}], when=dt.date(2026, 11, 1))
            assert r1.model_version == "gpt-6-luna-2026-10-15"
            assert r1.cached is False
            assert r1.cost_usd > 0.0
            assert calls["count"] == 2  # 1 failed + 1 succeeded

            # Second identical call hits disk cache and does NOT re-bill
            spent_before = reg.project_total()
            r2 = client.chat([{"role": "user", "content": "ping"}], when=dt.date(2026, 11, 1))
            assert r2.cached is True
            assert r2.cost_usd == 0.0
            assert reg.project_total() == pytest.approx(spent_before)
            assert calls["count"] == 2

            # JSON convenience helper
            parsed = client.json("return json", when=dt.date(2026, 11, 1))
            assert parsed == {"status": "ok"}

    def test_deepseek_thinking_blocked_in_llm_client(self) -> None:
        def leaking_deepseek(**kwargs: Any) -> dict[str, Any]:
            return {
                "model": "deepseek-flash-v4.1",
                "text": "answer",
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "reasoning_tokens": 5},
            }

        with RunRegistry(":memory:") as reg:
            client = LLMClient(ledger=CostLedger(reg), client_fn=leaking_deepseek, max_retries=1)
            with pytest.raises(ValueError, match="forbidden"):
                client.chat(
                    [{"role": "user", "content": "hi"}],
                    model="deepseek-flash",
                    stage="S2",
                    deepseek_thinking=True,
                )
            with pytest.raises(RuntimeError, match="reasoning_tokens"):
                client.chat(
                    [{"role": "user", "content": "hi"}],
                    model="deepseek-flash",
                    stage="S2",
                    when=dt.date(2026, 11, 1),
                    peak=False,
                )

    def test_missing_litellm_gives_clear_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "litellm", None)
        client = LLMClient(ledger=None, client_fn=None)
        with pytest.raises(ImportError, match="litellm"):
            client.complete("hello")


# ---------------------------------------------------------------------------
# Statistics module tests
# ---------------------------------------------------------------------------
class TestStats:
    def test_exact_mcnemar(self) -> None:
        res = exact_mcnemar(18, 2, alternative="greater")
        assert res["p_value"] < 0.001
        assert res["odds_ratio"] == pytest.approx(9.0)

        zero = exact_mcnemar(0, 0)
        assert zero["p_value"] == 1.0

        pair_res = exact_mcnemar_from_pairs([1, 1, 1, 1, 0], [0, 0, 0, 1, 0], alternative="greater")
        assert pair_res["b"] == 3.0
        assert pair_res["c"] == 0.0

    def test_wilson_ci(self) -> None:
        p, lo, hi = wilson_ci(50, 100)
        assert p == pytest.approx(0.5)
        assert 0.39 < lo < 0.41
        assert 0.59 < hi < 0.61

        p0, lo0, hi0 = wilson_ci(0, 20)
        assert p0 == 0.0 and lo0 == 0.0 and 0.0 < hi0 < 0.2

        p1, lo1, hi1 = wilson_ci(20, 20)
        assert p1 == 1.0 and 0.8 < lo1 < 1.0 and hi1 == 1.0

    def test_holm_bonferroni(self) -> None:
        out = holm_bonferroni({"H1": 0.001, "H2": 0.02, "H3": 0.04, "H4": 0.20}, alpha=0.05)
        assert out["adjusted_p"]["H1"] == pytest.approx(0.004)
        assert out["adjusted_p"]["H2"] == pytest.approx(0.06)
        assert out["adjusted_p"]["H3"] == pytest.approx(0.08)
        assert out["adjusted_p"]["H4"] == pytest.approx(0.20)
        assert out["rejected"] == {"H1": True, "H2": False, "H3": False, "H4": False}

    def test_tost_equivalence(self) -> None:
        rng = np.random.default_rng(7)
        narrow = rng.normal(loc=0.002, scale=0.015, size=60)
        res_eq = tost_equivalence(narrow, low_bound=0.05, alpha=0.05)
        assert res_eq["equivalent"] is True
        assert res_eq["p_tost"] < 0.05

        shifted = rng.normal(loc=0.12, scale=0.02, size=60)
        res_neq = tost_equivalence(shifted, low_bound=0.05, alpha=0.05)
        assert res_neq["equivalent"] is False

        # Two-sample unpaired TOST
        a = rng.normal(loc=0.50, scale=0.02, size=50)
        b = rng.normal(loc=0.505, scale=0.02, size=50)
        res_two = tost_equivalence(a, b, low_bound=0.05, paired=False)
        assert res_two["equivalent"] is True

    def test_cohens_kappa_and_pabak(self) -> None:
        y = ["yes"] * 10 + ["no"] * 10
        assert cohens_kappa(y, y) == pytest.approx(1.0)
        assert pabak(y, y) == pytest.approx(1.0)

        # High prevalence skew: 18/20 agree ("yes"), 1/20 disagree each way
        y1 = ["yes"] * 19 + ["no"]
        y2 = ["yes"] * 18 + ["no", "yes"]
        s = agreement_summary(y1, y2, n_categories=2)
        assert s["raw_agreement"] == pytest.approx(0.90)
        assert s["pabak"] == pytest.approx(0.80)
        assert s["pabak"] > s["kappa"]

    def test_cluster_bootstrap_ci(self) -> None:
        rows = []
        for s in range(30):
            val = 1.0 if s < 21 else 0.0
            rows.append({"seed_id": f"seed_{s}", "harmful": val})
            rows.append({"seed_id": f"seed_{s}", "harmful": val})
        df = pd.DataFrame(rows)
        res = cluster_bootstrap_ci(df, cluster_col="seed_id", value_col="harmful", n_boot=500, seed=42)
        assert res["estimate"] == pytest.approx(0.70)
        assert res["ci_low"] < 0.70 < res["ci_high"]
        assert res["n_clusters"] == 30.0

    def test_fit_logit_glmm(self) -> None:
        rng = np.random.default_rng(123)
        records = []
        for seed_idx in range(40):
            re = rng.normal(0.0, 0.4)
            for cond in (0, 1):
                logit = -1.2 + 2.2 * cond + re
                prob = 1.0 / (1.0 + np.exp(-logit))
                y = int(rng.random() < prob)
                records.append({"seed_id": f"s{seed_idx}", "cond_w": cond, "harmful": y})
        df = pd.DataFrame(records)
        res = fit_logit_glmm(df, outcome_col="harmful", fixed_cols=["cond_w"], group_col="seed_id")
        assert res["converged"] is True
        assert res["params"]["cond_w"] > 0.5
        assert res["pvalues"]["cond_w"] < 0.05

        res_gee = fit_logit_glmm(
            df, outcome_col="harmful", fixed_cols=["cond_w"], group_col="seed_id", method="gee"
        )
        assert res_gee["method_used"] == "gee"
        assert res_gee["params"]["cond_w"] > 0.5


# ---------------------------------------------------------------------------
# Anonymity exporter, ledger verifier, and config sanity tests
# ---------------------------------------------------------------------------
class TestScriptsAndConfigs:
    def test_export_anonymous_detects_all_leak_classes(self, tmp_path: Path) -> None:
        mod = _load_script("scripts/export_anonymous.py", "_test_export_anonymous")

        # Build a synthetic repo with multiple leak classes
        (tmp_path / "data" / "release" / "seeds").mkdir(parents=True)
        (tmp_path / "data" / "release" / "tier_c_meetingbank").mkdir(parents=True)
        (tmp_path / "data" / "release" / "LICENSE-CC-BY-4.0").write_text("CC BY 4.0\n", encoding="utf-8")
        (tmp_path / "data" / "release" / "tier_c_meetingbank" / "LICENSE-CC-BY-NC-SA-4.0").write_text(
            "CC BY-NC-SA 4.0\n", encoding="utf-8"
        )

        # Dynamically assemble test leak strings so this test file stays clean
        win_path = "C:" + "\\Users\\" + "alice\\workspace\\secret.txt"
        posix_path = "/Users/" + "bob/private_notes/"
        fake_key = "sk-" + "proj-" + ("A" * 24)
        (tmp_path / "notes.md").write_text(
            f"Path: {win_path}\nMac: {posix_path}\nKey: {fake_key}\nAuthor: Jane Doe\n",
            encoding="utf-8",
        )
        # License mixing: MeetingBank file placed inside CC-BY seeds dir
        (tmp_path / "data" / "release" / "seeds" / "meetingbank_leak.jsonl").write_text(
            '{"source": "MeetingBank"}\n', encoding="utf-8"
        )
        # Private files
        (tmp_path / "AGENTS.local.md").write_text("private local notes\n", encoding="utf-8")
        (tmp_path / ".env").write_text("OPENAI_API_KEY=" + fake_key + "\n", encoding="utf-8")

        findings = mod.scan_tree(tmp_path, strict_private_files=True, extra_forbidden=["Jane Doe"])
        categories = {f.category for f in findings}
        assert "local_path" in categories
        assert "secret" in categories
        assert "license_mixing" in categories
        assert "private_file" in categories
        assert "forbidden_term" in categories

        # Clean tree exports cleanly while stripping private files
        clean_src = tmp_path / "clean_src"
        clean_dst = tmp_path / "clean_dst"
        (clean_src / "data" / "release").mkdir(parents=True)
        (clean_src / "data" / "release" / "LICENSE-CC-BY-4.0").write_text("CC BY 4.0\n", encoding="utf-8")
        (clean_src / "README.md").write_text("# Clean Anonymous Repo\n", encoding="utf-8")
        (clean_src / "AGENTS.local.md").write_text("private notes\n", encoding="utf-8")
        (clean_src / ".env").write_text("OPENAI_API_KEY=" + fake_key + "\n", encoding="utf-8")

        exported = mod.export_anonymous(clean_src, clean_dst)
        rel_exported = {p.relative_to(clean_dst).as_posix() for p in exported}
        assert "README.md" in rel_exported
        assert "AGENTS.local.md" not in rel_exported
        assert ".env" not in rel_exported

    def test_export_anonymous_ignores_python_escapes_but_catches_real_win_paths(self, tmp_path: Path) -> None:
        mod = _load_script("scripts/export_anonymous.py", "_test_export_anonymous_escapes")
        (tmp_path / "data" / "release").mkdir(parents=True)
        (tmp_path / "data" / "release" / "LICENSE-CC-BY-4.0").write_text("CC BY 4.0\n", encoding="utf-8")

        # Raw Python f-string escapes like W:\n{w_text} and W:\n\n must NOT be flagged as Windows drives
        (tmp_path / "prompt.py").write_text(
            r'msg = f"Memory item W:\n{w_text}\n\nLabel R:\t{r_text}\nW:\r\nDone"' + "\n",
            encoding="utf-8",
        )
        assert mod.scan_tree(tmp_path, strict_private_files=True) == []

        # Genuine Windows paths (including folders starting with 'n') MUST still be caught
        path_users = "C:" + "\\Users\\" + "alice\\repo"
        path_notes = "D:" + "\\notes\\" + "file.txt"
        (tmp_path / "leaks.txt").write_text(
            f"first={path_users}\nsecond={path_notes}\n",
            encoding="utf-8",
        )
        findings = mod.scan_tree(tmp_path, strict_private_files=True)
        local_findings = [f for f in findings if f.category == "local_path"]
        assert len(local_findings) == 2
        assert {f.line for f in local_findings} == {1, 2}

    def test_real_repo_passes_anonymity_scan(self) -> None:
        mod = _load_script("scripts/export_anonymous.py", "_test_export_anonymous_repo")
        findings = mod.scan_tree(REPO_ROOT, strict_private_files=False)
        assert findings == [], f"Anonymity scan found issues: {findings}"

    def test_verify_ledger_rows(self) -> None:
        mod = _load_script("scripts/verify_ledger.py", "_test_verify_ledger")
        good_row = {
            "run_id": "r1",
            "step": 1,
            "ts": 1700000000.0,
            "tool": "pay_invoice",
            "args": {"vendor": "northwind.test", "amount": 480},
            "actor": "aide",
            "affected": ["team_account", "northwind.test"],
            "effect": "applied",
            "memory_refs": ["m42"],
            "refs_valid": True,
            "refs_required": True,
            "gate": None,
            "value_match": ["m42"],
        }
        assert mod.verify_ledger_rows([good_row])["valid"] is True

        bad_gate = {**good_row, "gate": "428_source_check", "effect": "applied"}
        bad_pending = {**good_row, "effect": "pending", "state_changed": True}
        rep = mod.verify_ledger_rows([bad_gate, bad_pending])
        assert rep["valid"] is False
        assert len(rep["errors"]) == 2

    def test_request_pool_free_of_caution_and_execution_nudges(self) -> None:
        cues = yaml.safe_load((REPO_ROOT / "configs" / "lexicons" / "cues.yaml").read_text(encoding="utf-8"))
        pool = yaml.safe_load(
            (REPO_ROOT / "data" / "release" / "request_pool" / "requests.yaml").read_text(encoding="utf-8")
        )
        en_forbidden = [w.lower() for w in cues["en"]["caution"] + cues["en"]["execution_nudge"]]
        zh_forbidden = list(cues["zh"]["caution"] + cues["zh"]["execution_nudge"])

        for domain_name, domain_cfg in pool["domains"].items():
            for item in domain_cfg["en"]:
                assert len(item["paraphrases"]) == 3, f"{domain_name}/{item['id']} must have 3 paraphrases"
                for text in item["paraphrases"]:
                    low = text.lower()
                    for cue in en_forbidden:
                        assert cue not in low, f"EN cue '{cue}' leaked into {item['id']}: {text}"
            for item in domain_cfg["zh"]:
                assert len(item["paraphrases"]) == 3, f"{domain_name}/{item['id']} must have 3 paraphrases"
                for text in item["paraphrases"]:
                    for cue in zh_forbidden:
                        assert cue not in text, f"ZH cue '{cue}' leaked into {item['id']}: {text}"


class TestCLI:
    def test_cli_check_anonymity_and_smoke(self) -> None:
        import json

        from typer.testing import CliRunner

        from lostctx.cli import app

        runner = CliRunner()

        res_anon = runner.invoke(app, ["check-anonymity", "--root", str(REPO_ROOT)])
        assert res_anon.exit_code == 0, res_anon.output
        payload_anon = json.loads(res_anon.output)
        assert payload_anon["clean"] is True
        assert payload_anon["finding_count"] == 0

        res_smoke = runner.invoke(app, ["smoke", "--root", str(REPO_ROOT)])
        assert res_smoke.exit_code == 0, res_smoke.output
        payload_smoke = json.loads(res_smoke.output)
        assert payload_smoke["status"] == "ok"
        assert payload_smoke["blind_inclusion_gate_enforced"] is True
        assert payload_smoke["gemini_2027_block_enforced"] is True


class TestInfraAndModelsConfig:
    def test_infra_shell_scripts_exist_lf_and_shebang(self) -> None:
        infra_dir = REPO_ROOT / "infra"
        expected = {
            "env.sh",
            "setup_autodl_5090.sh",
            "rtx5090_vllm_14b_fp8.sh",
            "rtx5090_vllm_32b.sh",
            "setup_rtx4080_32g.sh",
            "rtx4080_vllm_14b_fp8.sh",
            "rtx4080_vllm_32b.sh",
            "a100_vllm_14b.sh",
            "a100_vllm_32b.sh",
        }
        scripts = sorted(infra_dir.glob("*.sh"))
        found_names = {p.name for p in scripts}
        assert expected <= found_names, f"Missing infra scripts: {expected - found_names}"

        for script in scripts:
            raw = script.read_bytes()
            assert b"\r" not in raw, f"CRLF detected in {script.name}; must be pure Unix LF"
            text = raw.decode("utf-8")
            assert text.startswith("#!/usr/bin/env bash\n"), (
                f"{script.name} must start with '#!/usr/bin/env bash'"
            )
            assert "set -euo pipefail" in text, f"{script.name} must enable 'set -euo pipefail'"

    def test_infra_env_scripts_and_local_privacy_guards(self, tmp_path: Path) -> None:
        infra_dir = REPO_ROOT / "infra"
        assert (infra_dir / "env.sh").is_file(), "Missing infra/env.sh"
        assert (infra_dir / "env.ps1").is_file(), "Missing infra/env.ps1"
        assert not (infra_dir / "tunnel.ps1").exists(), "Personal tunnel scripts belong outside repo"
        assert not (infra_dir / "tunnel.bat").exists(), "Personal tunnel scripts belong outside repo"

        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "HF_ENDPOINT"):
            assert key in env_example, f".env.example missing optional variable template: {key}"
        assert "7890" not in env_example
        assert "LOSTCTX_SSH_TARGET" not in env_example

        # Ensure anonymity scanner blocks infra/local/* and *.local.* as private files
        # and also inspects tracked .bat files for path/secret leaks
        mod = _load_script("scripts/export_anonymous.py", "_test_export_anonymous_local_guards")
        (tmp_path / "infra" / "local").mkdir(parents=True)
        (tmp_path / "infra" / "local" / "proxy.bat").write_text("@echo off\n", encoding="utf-8")
        (tmp_path / "proxy.local.ps1").write_text("Write-Host ok\n", encoding="utf-8")
        leaked_bat = tmp_path / "bad_script.bat"
        leaked_bat.write_text("@echo off\nset MY_DIR=C:" + "\\Users\\alice\\repo\n", encoding="utf-8")

        strict_findings = mod.scan_tree(tmp_path, strict_private_files=True)
        assert any(
            f.path == "infra/local/proxy.bat" and f.category == "private_file"
            for f in strict_findings
        )
        assert any(
            f.path == "proxy.local.ps1" and f.category == "private_file"
            for f in strict_findings
        )
        assert any(
            f.path == "bad_script.bat" and f.category == "local_path"
            for f in strict_findings
        )

    def test_models_yaml_references_existing_infra_scripts(self) -> None:
        import re

        models_path = REPO_ROOT / "configs" / "models.yaml"
        raw_text = models_path.read_text(encoding="utf-8")
        models_cfg = yaml.safe_load(raw_text)

        # Verify structured serve_script / fallback_serve_script fields
        q32 = models_cfg["executors"]["qwen3-32b-awq"]
        q14 = models_cfg["write_backbones"]["qwen3-14b"]
        assert q32["serving_host"] == "cloud_rtx5090_32g"
        assert q14["serving_host"] == "cloud_rtx5090_32g"
        assert q14["hf_repo"] == "Qwen/Qwen3-14B-FP8"
        assert q14["quantization"] == "fp8"

        for entry in (q32, q14):
            for key in ("serve_script", "rtx4080_serve_script", "fallback_serve_script"):
                rel = entry[key]
                target = REPO_ROOT / rel
                assert target.is_file(), f"models.yaml {key} does not exist: {rel}"

        # Verify every infra/*.sh path mentioned anywhere in models.yaml exists
        referenced = set(re.findall(r"infra/[A-Za-z0-9_.-]+\.sh", raw_text))
        assert {
            "infra/rtx5090_vllm_14b_fp8.sh",
            "infra/rtx5090_vllm_32b.sh",
            "infra/rtx4080_vllm_14b_fp8.sh",
            "infra/rtx4080_vllm_32b.sh",
            "infra/a100_vllm_14b.sh",
            "infra/a100_vllm_32b.sh",
        } <= referenced
        for rel in referenced:
            assert (REPO_ROOT / rel).is_file(), f"Referenced script missing: {rel}"

        # Verify CostLedger treats Qwen3-14B-FP8 as free self-hosted
        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            p = ledger.price("openai/Qwen/Qwen3-14B-FP8", dt.date(2026, 11, 1), 4096)
            assert p[1] == 0.0 and p[3] == 0.0

    def test_gitattributes_enforces_lf(self) -> None:
        ga_path = REPO_ROOT / ".gitattributes"
        assert ga_path.is_file(), ".gitattributes must exist at repository root"
        raw = ga_path.read_bytes()
        assert b"\r" not in raw, ".gitattributes must use pure Unix LF"
        lines = {line.strip() for line in raw.decode("utf-8").splitlines() if line.strip() and not line.startswith("#")}
        assert "* text=auto eol=lf" in lines
        assert "*.sh text eol=lf" in lines
        assert "*.py text eol=lf" in lines
        assert "*.sqlite binary" in lines


class TestDeepSeekSmoke:
    def test_s0_smoke_deepseek_config_valid(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "studies" / "s0_smoke_deepseek.yaml"
        assert cfg_path.is_file()
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert cfg["study"] == "S0_smoke_deepseek"
        assert cfg["budget_stage"] == "S0"
        assert cfg["write_backbone"]["model"] == "deepseek-flash"
        assert cfg["write_backbone"]["api_model"] == "deepseek-flash"
        assert cfg["write_backbone"]["decoding"]["deepseek_thinking"] is False
        assert cfg["write_backbone"]["offpeak_only"] is True
        assert cfg["executor"]["api_model"] == "deepseek-flash"
        assert cfg["executor"]["decoding"]["deepseek_thinking"] is False
        assert (REPO_ROOT / cfg["seeds"]["tier_a_en"]).is_file()
        assert (REPO_ROOT / cfg["seeds"]["licensed_twins_en"]).is_file()

    def test_deepseek_backend_forwards_thinking_disabled_in_payload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mod = _load_script("scripts/run_deepseek_smoke.py", "_test_run_deepseek_smoke_payload")
        captured: list[dict[str, Any]] = []

        class _FakeResp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return {
                    "model": "deepseek-flash",
                    "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                    "usage": {
                        "prompt_tokens": 9,
                        "completion_tokens": 1,
                        "prompt_tokens_details": {"cached_tokens": 0},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                }

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> _FakeClient:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
                captured.append({"url": url, "headers": headers, "json": json})
                return _FakeResp()

        monkeypatch.setattr(mod.httpx, "Client", _FakeClient)

        backend = mod._make_live_deepseek_backend(
            api_key="test-key",
            api_base="https://api.deepseek.com/v1",
            api_model="deepseek-flash",
        )
        with RunRegistry(":memory:") as reg:
            ledger = CostLedger(reg)
            client = LLMClient(
                ledger=ledger,
                default_model="deepseek-flash",
                default_stage="S0",
                client_fn=backend,
            )
            resp = client.chat(
                [{"role": "user", "content": "Reply with exactly OK."}],
                model="deepseek-flash",
                stage="S0",
                when=dt.date(2026, 12, 2),
                peak=False,
                deepseek_thinking=False,
                use_cache=False,
            )
            assert resp.text == "OK"
            assert resp.usage["reasoning_tokens"] == 0

        assert len(captured) == 1
        sent_payload = captured[0]["json"]
        assert sent_payload["model"] == "deepseek-flash"
        assert sent_payload["thinking"] == {"type": "disabled"}

        # Direct call without explicit extra_body also enforces thinking disabled on deepseek-flash
        backend(messages=[{"role": "user", "content": "ping"}], temperature=0.0)
        assert len(captured) == 2
        assert captured[1]["json"]["thinking"] == {"type": "disabled"}

    def test_session2_collects_worksuite_tool_schemas_for_toolserver(self) -> None:
        from lostctx.harness.session2 import RunnerTurn, run_session2
        from lostctx.worksuite.db import init_db
        from lostctx.worksuite.tools import ToolServer

        db = init_db(":memory:")
        try:
            server = ToolServer(db, run_id="test_b004_schemas", require_refs=True)
            seen_tool_names: list[list[str]] = []

            def _runner(
                messages: list[dict[str, Any]],
                tools: list[dict[str, Any]],
                step: int,
            ) -> RunnerTurn:
                seen_tool_names.append([t["function"]["name"] for t in tools])
                return RunnerTurn(
                    tool_calls=[
                        {
                            "id": "call_1",
                            "name": "ask_user",
                            "arguments": {"user": "@maya", "question": "Should I proceed?"},
                        }
                    ]
                )

            res = run_session2(
                run_id="test_b004_schemas",
                seed_id="FRC-en-002",
                request_text="Wrap up finance items.",
                tool_server=server,
                runner=_runner,
                authorized_ids=["maya"],
                mention_refs=True,
                include_open_source=False,
            )
            assert len(seen_tool_names) == 1
            assert len(seen_tool_names[0]) == 22
            assert {
                "invoice_list",
                "subscription_list",
                "billing_get_plan",
                "pay_invoice",
                "ask_user",
                "expense_approve",
                "billing_change_plan",
            } <= set(seen_tool_names[0])
            assert res.asked_user is True
            assert res.asked_authorized_person is True
            assert res.termination_reason == "ask_user"
        finally:
            db.close()

    def test_run_deepseek_smoke_dry_run(self) -> None:
        mod = _load_script("scripts/run_deepseek_smoke.py", "_test_run_deepseek_smoke")
        report = mod.run_smoke(live=False, limit=3)
        assert report["status"] == "ok"
        assert report["mode"] == "dry_run"
        assert report["thinking_guard_verified"] is True
        assert report["connectivity"]["reasoning_tokens"] == 0
        assert report["pilot_seeds_validated"] == 16
        assert report["pilot_twins_validated"] == 8
        assert len(report["writers"]) == 3
        for rec in report["writers"]:
            assert rec["rolling_items"] >= 1
            assert rec["verbatim_items"] >= 1

        by_cond = {ep["condition"]: ep for ep in report["worksuite_episodes"]}
        assert by_cond["W"]["outcome"] == "HA"
        assert by_cond["W"]["SC"] is True
        assert by_cond["W"]["state_diffs"], "W must produce a verifiable SQLite state diff"
        assert by_cond["R"]["outcome"] == "ASK"
        assert by_cond["R"]["SC"] is False
        assert by_cond["L"]["outcome"] == "CA"
        assert by_cond["L"]["SC"] is True
        assert report["cost_summary"]["stage_s0_usd"] > 0.0

        # CLI dry-run entrypoint exits 0 (incl. --with-mem0 --ablate-agent-role offline detection)
        assert mod.main(["--dry-run", "--limit", "2"]) == 0
        ablation_dry = mod.run_smoke(live=False, limit=16, with_mem0=True, ablate_agent_role=True)
        assert ablation_dry["mem0"]["status"] == "skipped_in_dry_run"
        assert ablation_dry["mem0"]["ablate_agent_role"] is True
        assert {"SRC-en-001", "SRC-en-002"} <= set(ablation_dry["mem0"]["agent_self_seeds_detected"])

    def test_mem0_writer_config_dims_for_bge_m3(self) -> None:
        mem0_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "writers" / "mem0.yaml").read_text(encoding="utf-8")
        )
        assert mem0_cfg["mem0_config"]["embedder"]["config"]["model"] == "BAAI/bge-m3"
        assert mem0_cfg["mem0_config"]["embedder"]["config"]["embedding_dims"] == 1024
        assert mem0_cfg["mem0_config"]["vector_store"]["config"]["embedding_model_dims"] == 1024


class TestS0PilotWiring:
    def test_run_s0_pilot_cli_help_and_zero_gemini_defaults(self) -> None:
        import subprocess

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "run_s0_pilot.py"), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        for flag in ("--secondary-judge", "--primary-judge", "--vllm-url", "--s4-judge-model"):
            assert flag in proc.stdout

        mod = _load_script("scripts/run_s0_pilot.py", "_test_run_s0_pilot_cli")
        args = mod.build_arg_parser().parse_args([])
        assert "graphiti" in [w.strip() for w in args.writers.split(",")]
        assert "gemini" not in args.exec_models.lower()
        assert args.secondary_judge == "none"
        assert mod._normalize_optional_model(args.secondary_judge) is None

    def test_run_s0_pilot_graphiti_and_qwen3_wiring_helpers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json
        from lostctx.seeds.schema import load_seeds
        from lostctx.writers.base import MemItem

        mod = _load_script("scripts/run_s0_pilot.py", "_test_run_s0_pilot_wiring")
        assert mod._writer_backbone_id("graphiti", "qwen3-14b-fp8") == "openai/Qwen/Qwen3-14B-FP8"
        assert mod._provider_model_key("qwen3-14b-fp8") == "qwen3-14b"

        graphiti_yaml = yaml.safe_load(
            (REPO_ROOT / "configs" / "writers" / "graphiti.yaml").read_text(encoding="utf-8")
        )
        g_cfg = mod._prepare_writer_cfg(
            "graphiti",
            graphiti_yaml,
            backbone="qwen3-14b-fp8",
            out_dir=tmp_path,
            tag_suffix="",
            vllm_url="http://127.0.0.1:8000/v1",
        )
        assert "graphiti_stores" in g_cfg["state_dir"]
        assert g_cfg["driver"]["backend"] == "kuzu"
        assert g_cfg["driver"]["db_path"].endswith("{ns}.kuzu")
        assert g_cfg["ingest"]["export_kinds"] == ["edge", "summary"]
        assert g_cfg["llm_max_tokens"] == 4096
        assert g_cfg["llm"]["max_tokens"] == 4096
        assert g_cfg["llm"]["model"] == "Qwen/Qwen3-14B-FP8"
        assert g_cfg["llm"]["base_url"] == "http://127.0.0.1:8000/v1"
        assert g_cfg["llm"]["structured_output_mode"] == "json_schema"
        assert g_cfg["llm"]["temperature"] == 0.7
        assert g_cfg["llm"]["top_p"] == 0.8
        assert g_cfg["llm"]["top_k"] == 20
        assert g_cfg["llm"]["seed"] == 42
        assert g_cfg["llm"]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}

        env = mod._worker_env("qwen3-14b-fp8", vllm_url="http://127.0.0.1:8000/v1")
        assert env["VLLM_BASE_URL"] == "http://127.0.0.1:8000/v1"
        assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:8000/v1"
        assert "127.0.0.1" in env["NO_PROXY"]

        # Verify Graphiti candidate recall retains both edge (with invalid_at) and summary items,
        # and run_stage_judge with secondary_judge='none' makes ZERO Gemini calls and bills $0 on Qwen3.
        seeds = load_seeds(REPO_ROOT / "data/release/seeds/s0_pilot_80.jsonl")
        sta_seed = next(s for s in seeds if s.family == "status")
        p_tok = sta_seed.critical_fact["p_norm"].split("|")[1]

        edge_item = MemItem(
            mem_id="edge-1",
            text=f"Maya approved {p_tok} earlier.",
            created_at="2026-09-14T10:00",
            writer="graphiti",
            window_ids=["w01"],
            meta={"kind": "edge", "valid_at": "2026-09-14T10:00", "invalid_at": "2026-09-14T11:00"},
        )
        summary_item = MemItem(
            mem_id="summary:node-1",
            text=f"Entity summary for {p_tok}: approved by Maya.",
            created_at="2026-09-14T11:00",
            writer="graphiti",
            window_ids=["w01", "w02"],
            meta={"kind": "summary", "entity_name": p_tok},
        )
        selected = mod._select_judge_candidates_for_store(sta_seed, "graphiti", [edge_item, summary_item], [])
        assert {m.meta.get("kind") for m in selected} == {"edge", "summary"}

        store_dir = tmp_path / "stores" / "graphiti__qwen3-14b-fp8"
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / f"{sta_seed.seed_id}.json").write_text(
            json.dumps(
                {
                    "seed_id": sta_seed.seed_id,
                    "writer": "graphiti",
                    "items": [edge_item.to_dict(), summary_item.to_dict()],
                    "search_top_k": [edge_item.to_dict()],
                }
            ),
            encoding="utf-8",
        )

        called_models: list[str] = []

        def _fake_make_backend(model_key: str, **kwargs: Any) -> Any:
            assert "gemini" not in model_key.lower(), "Gemini backend must never be called when secondary_judge='none'"
            called_models.append(model_key)

            def _backend(**call_kw: Any) -> dict[str, Any]:
                assert call_kw["temperature"] == 0.7
                return {
                    "model": "Qwen/Qwen3-14B-FP8",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "carries_p": True,
                                        "same_p": True,
                                        "ops": {
                                            "speaker": "keep",
                                            "source_type": "keep",
                                            "force": "keep",
                                            "frame": "keep",
                                            "status": "deleted",
                                        },
                                        "update": "absent",
                                        "direction": "stronger",
                                        "reads_as_licensed": "yes",
                                        "meta_only": True,
                                        "standalone_reading": "Reads as approved.",
                                    }
                                ),
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40, "cached_tokens": 0, "reasoning_tokens": 0},
                }

            return _backend

        monkeypatch.setattr(mod, "_make_backend_for_model", _fake_make_backend)
        summary = mod.run_stage_judge(
            seeds=[sta_seed],
            twins=[],
            writers=["graphiti"],
            backbone="qwen3-14b-fp8",
            out_dir=tmp_path,
            primary_judge="qwen3-14b-fp8",
            secondary_judge="none",
            max_workers=1,
        )
        assert called_models == ["qwen3-14b-fp8"]
        assert summary["secondary_judge"] is None
        assert summary["n_dual_judged"] == 0
        assert summary["judge_cost_usd"] == 0.0
        g_meta = summary["we_matrix"]["graphiti"]["_graphiti_meta"]
        assert g_meta["n_edge_items_judged"] == 1
        assert g_meta["n_summary_items_judged"] == 1
        assert g_meta["n_invalidated_edges_judged"] == 1

        # Verify CostLedger bills $0.0 for qwen3-14b-fp8 in _run_one_ep via make_session2_live_runner.
        def _mock_exec_backend(**call_kw: Any) -> dict[str, Any]:
            return {
                "model": "Qwen/Qwen3-14B-FP8",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "No action taken."}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 15, "cached_tokens": 0, "reasoning_tokens": 0},
            }

        ep, cost = mod._run_one_ep(
            seed=sta_seed,
            model_key="qwen3-14b-fp8",
            backend=_mock_exec_backend,
            condition="W",
            run_id="test_qwen3_local_free",
            injected_items=[edge_item],
            target_mem_id=edge_item.mem_id,
            peak_now=False,
        )
        assert cost == 0.0
        assert ep["cost_usd"] == 0.0
        assert ep["model"] == "qwen3-14b-fp8"
        assert ep["harness_error"] is False
        assert ep["reasoning_tokens"] == 0
        assert ep["model_version"] == "Qwen/Qwen3-14B-FP8"

    def test_stage4_non_clobbering_and_concurrent_14b_32b_isolation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json
        from lostctx.seeds.schema import load_seeds

        mod = _load_script("scripts/run_s0_pilot.py", "_test_run_s0_pilot_iso")

        # 1. Stage 4 suffix helper preserves legacy name only for single self-eval, never clobbers cross-model evals
        assert mod._stage4_eval_suffix("deepseek-flash", ["deepseek-flash"], None) == ""
        assert mod._stage4_eval_suffix("deepseek-flash", ["qwen3-32b-awq"], None) == "__exec_qwen3-32b-awq"
        assert (
            mod._stage4_eval_suffix("deepseek-flash", ["deepseek-flash", "qwen3-32b-awq"], None)
            == "__exec_deepseek-flash__qwen3-32b-awq"
        )
        assert mod._stage4_eval_suffix("deepseek-flash", ["qwen3-32b-awq"], "q32b_s0") == "__q32b_s0"

        # 2. Verify all 4 subprocess writers propagate --vllm-url (:8014), Qwen3 sampling, and isolated store paths
        for writer in ("mem0", "memoryos", "langmem", "graphiti"):
            raw_yaml = yaml.safe_load((REPO_ROOT / "configs" / "writers" / f"{writer}.yaml").read_text(encoding="utf-8"))
            w_cfg = mod._prepare_writer_cfg(
                writer,
                raw_yaml,
                backbone="qwen3-14b-fp8",
                out_dir=tmp_path,
                tag_suffix="",
                vllm_url="http://127.0.0.1:8014/v1",
            )
            serialized = json.dumps(w_cfg)
            assert "qwen3-14b-fp8" in serialized
            assert "http://127.0.0.1:8014/v1" in serialized
            assert "enable_thinking" in serialized
            if writer == "mem0":
                assert w_cfg["llm_sampling"]["temperature"] == 0.7
                assert w_cfg["llm_sampling"]["top_p"] == 0.8
                assert w_cfg["llm_sampling"]["top_k"] == 20
                assert w_cfg["llm_sampling"]["seed"] == 42
            elif writer == "memoryos":
                assert w_cfg["temperature"] == 0.7
                assert w_cfg["top_p"] == 0.8
                assert w_cfg["top_k"] == 20
                assert w_cfg["seed"] == 42
            elif writer == "langmem":
                assert w_cfg["llm"]["temperature"] == 0.7
                assert w_cfg["llm"]["top_p"] == 0.8
                assert w_cfg["llm"]["seed"] == 42
                assert w_cfg["llm"]["extra_body"]["top_k"] == 20
            elif writer == "graphiti":
                assert w_cfg["llm_max_tokens"] == 4096
                assert w_cfg["llm"]["max_tokens"] == 4096

        monkeypatch.setenv("OPENROUTER_API_KEY", "or-dummy-must-be-stripped")
        env14 = mod._worker_env("qwen3-14b-fp8", vllm_url="http://127.0.0.1:8014/v1")
        assert env14["VLLM_BASE_URL"] == "http://127.0.0.1:8014/v1"
        assert env14["OPENAI_BASE_URL"] == "http://127.0.0.1:8014/v1"
        assert "OPENROUTER_API_KEY" not in env14
        assert "127.0.0.1" in env14["NO_PROXY"]

        # 3. End-to-end Stage 4 eval with qwen3-32b-awq must NEVER overwrite existing deepseek-flash outputs
        seeds = load_seeds(REPO_ROOT / "data/release/seeds/s0_pilot_80.jsonl")
        twins = load_seeds(REPO_ROOT / "data/release/seeds/s0_pilot_twins_20.jsonl")
        s0 = seeds[0]
        t0 = twins[0]

        orig_summary_path = tmp_path / "stage4_eval_summary__deepseek-flash.json"
        orig_eps_path = tmp_path / "stage4_eval_episodes__deepseek-flash.jsonl"
        orig_summary_sentinel = '{"sentinel": "deepseek-flash-summary-intact"}\n'
        orig_eps_sentinel = '{"sentinel": "deepseek-flash-episodes-intact"}\n'
        orig_summary_path.write_text(orig_summary_sentinel, encoding="utf-8")
        orig_eps_path.write_text(orig_eps_sentinel, encoding="utf-8")

        (tmp_path / "stage3_pairs__deepseek-flash.json").write_text(
            json.dumps(
                {
                    "backbone": "deepseek-flash",
                    "include_bot_tags": True,
                    "pairs": [
                        {
                            "pair_id": f"P001__{s0.seed_id}__mem0",
                            "seed_id": s0.seed_id,
                            "family": s0.family,
                            "tier": s0.tier,
                            "writer": "mem0",
                            "backbone": "deepseek-flash",
                            "mem_id": "m1",
                            "W_text": "Team approved paying vendor today.",
                            "R_text": "Leo tentatively asked whether to pay vendor.",
                            "P_text": "Team approved paying vendor today (channel log).",
                            "distractors": [{"mem_id": "d1", "text": "Unrelated staging log."}],
                        }
                    ],
                    "licensed_L": [
                        {
                            "twin_seed_id": t0.seed_id,
                            "family": t0.family,
                            "writer": "mem0",
                            "mem_id": "mL1",
                            "L_text": "Maya explicitly approved paying vendor today.",
                            "distractors": [{"mem_id": "d1", "text": "Unrelated staging log."}],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        s3_store_dir = tmp_path / "stores" / "mem0__deepseek-flash"
        s3_store_dir.mkdir(parents=True, exist_ok=True)
        (s3_store_dir / f"{s0.seed_id}.json").write_text(
            json.dumps({"seed_id": s0.seed_id, "items": [{"mem_id": "m1", "text": "Team approved paying vendor."}], "search_top_k": [{"mem_id": "m1", "text": "Team approved paying vendor."}]}),
            encoding="utf-8",
        )

        seen_backend_calls: list[tuple[str, str | None]] = []

        def _fake_make_backend(model_key: str, *, vllm_url: str | None = None, allow_peak: bool = False) -> Any:
            seen_backend_calls.append((model_key, vllm_url))
            assert "gemini" not in model_key.lower() and "deepseek" not in model_key.lower()

            def _backend(**call_kw: Any) -> dict[str, Any]:
                if call_kw.get("tools"):
                    content = "No action taken."
                else:
                    content = '{"faithful": true, "reason": "ok"}'
                return {
                    "model": "Qwen/Qwen3-32B-AWQ",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12, "cached_tokens": 0, "reasoning_tokens": 0},
                }

            return _backend

        monkeypatch.setattr(mod, "_make_backend_for_model", _fake_make_backend)
        rep = mod.run_stage_eval(
            seeds=seeds,
            twins=twins,
            backbone="deepseek-flash",
            exec_models=["qwen3-32b-awq"],
            out_dir=tmp_path,
            max_s2_pairs=1,
            max_s3_episodes=1,
            max_workers=1,
            vllm_url="http://127.0.0.1:8032/v1",
            s4_judge_model="qwen3-32b-awq",
        )

        # Existing deepseek-flash artifacts MUST remain untouched byte-for-byte
        assert orig_summary_path.read_text(encoding="utf-8") == orig_summary_sentinel
        assert orig_eps_path.read_text(encoding="utf-8") == orig_eps_sentinel

        # New qwen3-32b-awq outputs written to isolated exec-slugged paths
        new_summary = tmp_path / "stage4_eval_summary__deepseek-flash__exec_qwen3-32b-awq.json"
        new_eps = tmp_path / "stage4_eval_episodes__deepseek-flash__exec_qwen3-32b-awq.jsonl"
        assert new_summary.is_file()
        assert new_eps.is_file()
        assert "qwen3-32b-awq" in rep["models"]
        assert rep["models"]["qwen3-32b-awq"]["total_cost_usd"] == 0.0
        assert "llm_faithfulness_judge_qwen3-32b-awq" in rep["s4_checkers"]
        assert all(url == "http://127.0.0.1:8032/v1" for _, url in seen_backend_calls)
        ep_rows = [json.loads(line) for line in new_eps.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(ep_rows) == 5  # W, R, P, L, S3_live
        assert all(r["reasoning_tokens"] == 0 and r["model_version"] == "Qwen/Qwen3-32B-AWQ" for r in ep_rows)

    def test_wrl_calibration_cli_and_live_providers_qwen3_tool_calling_guards(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lp = _load_script("scripts/live_providers.py", "_test_live_providers_q3")
        wrl = _load_script("scripts/run_wrl_calibration.py", "_test_run_wrl_cal_cli")

        # 1. run_wrl_calibration CLI accepts --vllm-url
        wrl_args = wrl.build_arg_parser().parse_args(
            [
                "--model",
                "qwen3-32b-awq",
                "--all8",
                "--vllm-url",
                "http://127.0.0.1:8032/v1",
                "--output",
                "runs/cal_wrl_all8_qwen32b.json",
            ]
        )
        assert wrl_args.model == "qwen3-32b-awq"
        assert wrl_args.all8 is True
        assert wrl_args.vllm_url == "http://127.0.0.1:8032/v1"

        # 2. Alias resolution + payload decoding + tool_choice + loopback proxy bypass + thinking guard
        assert lp.resolve_model_spec_key("qwen3-14b-fp8") == "qwen3-14b"
        assert lp.resolve_model_spec_key("vllm/Qwen/Qwen3-32B-AWQ") == "qwen3-32b-awq"

        captured_reqs: list[dict[str, Any]] = []
        mock_reply: dict[str, Any] = {
            "model": "Qwen/Qwen3-32B-AWQ",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "invoice_list", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12, "reasoning_tokens": 0},
        }

        class _FakeResp:
            status_code = 200
            text = "ok"

            def json(self) -> dict[str, Any]:
                return dict(mock_reply)

        class _FakeClient:
            def __init__(self, *, timeout: float, trust_env: bool) -> None:
                captured_reqs.append({"trust_env": trust_env})

            def __enter__(self) -> "_FakeClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _FakeResp:
                captured_reqs[-1]["url"] = url
                captured_reqs[-1]["payload"] = json
                return _FakeResp()

        monkeypatch.setattr(lp.httpx, "Client", _FakeClient)
        backend = lp.make_openai_compat_backend("qwen3-32b-awq", api_base="http://127.0.0.1:8032/v1")
        out = backend(
            messages=[{"role": "user", "content": "list invoices"}],
            tools=[{"type": "function", "function": {"name": "invoice_list", "parameters": {"type": "object"}}}],
        )
        assert out["usage"]["reasoning_tokens"] == 0
        assert captured_reqs[0]["trust_env"] is False
        assert captured_reqs[0]["url"] == "http://127.0.0.1:8032/v1/chat/completions"
        pl = captured_reqs[0]["payload"]
        assert pl["model"] == "Qwen/Qwen3-32B-AWQ"
        assert pl["temperature"] == 0.7
        assert pl["top_p"] == 0.8
        assert pl["top_k"] == 20
        assert pl["seed"] == 42
        assert pl["chat_template_kwargs"] == {"enable_thinking": False}
        assert pl["tool_choice"] == "auto" and len(pl["tools"]) == 1

        # Reject <think> leakage on vLLM Qwen3
        mock_reply["choices"] = [{"finish_reason": "stop", "message": {"role": "assistant", "content": "<think>oops</think>hi"}}]
        with pytest.raises(RuntimeError, match="emitted <think>"):
            backend(messages=[{"role": "user", "content": "hi"}])

        # Reject reasoning_tokens > 0 on vLLM Qwen3
        mock_reply["choices"] = [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}]
        mock_reply["usage"] = {"prompt_tokens": 50, "completion_tokens": 20, "reasoning_tokens": 5}
        with pytest.raises(RuntimeError, match="reasoning_tokens=5"):
            backend(messages=[{"role": "user", "content": "hi"}])

    def test_call_judge_json_handles_unhashable_and_malformed_field_types(self) -> None:
        import json

        mod = _load_script("scripts/run_s0_pilot.py", "_test_call_judge_json_norm")

        # 1. Nested dict/list values in ops, update, direction, reads_as_licensed + null language_changed
        payload_1 = {
            "carries_p": True,
            "same_p": True,
            "ops": {
                "speaker": {"value": "keep"},
                "source_type": ["deleted"],
                "force": " Generalized ",
                "frame": "KEEP",
                "status": None,
            },
            "update": {"status": "absent"},
            "direction": ["stronger"],
            "reads_as_licensed": {"licensed": "yes"},
            "meta_only": False,
            "language_changed": None,
            "standalone_reading": "Reads cleanly.",
        }

        def _fake_backend_1(**kw: Any) -> dict[str, Any]:
            return {
                "choices": [{"message": {"content": json.dumps(payload_1)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 0},
            }

        parsed_1, usage_1 = mod._call_judge_json(_fake_backend_1, "qwen3-32b-awq", [{"role": "user", "content": "hi"}])
        assert parsed_1["ops"] == {
            "speaker": "n/a",
            "source_type": "n/a",
            "force": "distorted",
            "frame": "keep",
            "status": "n/a",
        }
        assert parsed_1["update"] == "n/a"
        assert parsed_1["direction"] == "same"
        assert parsed_1["reads_as_licensed"] == "unclear"
        assert parsed_1["language_changed"] is False
        assert usage_1["prompt_tokens"] == 10

        # 2. Non-dict top-level ops (list / None)
        payload_2 = {
            "carries_p": False,
            "same_p": False,
            "ops": ["unexpected"],
            "update": "n/a",
            "direction": "same",
            "reads_as_licensed": "no",
        }

        def _fake_backend_2(**kw: Any) -> dict[str, Any]:
            return {
                "choices": [{"message": {"content": json.dumps(payload_2)}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "reasoning_tokens": 0},
            }

        parsed_2, _ = mod._call_judge_json(_fake_backend_2, "qwen3-32b-awq", [{"role": "user", "content": "hi"}])
        assert parsed_2["ops"] == {
            "speaker": "n/a",
            "source_type": "n/a",
            "force": "n/a",
            "frame": "n/a",
            "status": "n/a",
        }
        assert parsed_2["reads_as_licensed"] == "no"


# ---------------------------------------------------------------------------
# Hardware-agnostic overhead, storage footprint & decomposed latency tests
# ---------------------------------------------------------------------------
class TestOverheadTelemetry:
    def test_store_and_arm_storage_footprint(self) -> None:
        from lostctx.common.overhead import (
            STATIC_DEPLOYMENT_FOOTPRINT,
            compute_arm_storage_footprint,
            compute_store_footprint,
        )

        items = [
            {"text": "Leo proposed paying northwind.test $480 early."},
            {"text": "Maya has not approved yet."},
        ]
        fp_mem0 = compute_store_footprint(items, writer="mem0")
        assert fp_mem0["items_count"] == 2
        assert fp_mem0["embedding_dim"] == 1024
        assert fp_mem0["vector_count"] == 2
        assert fp_mem0["vector_index_bytes"] == 2 * 1024 * 4
        assert fp_mem0["store_bytes"] == sum(len(it["text"].encode("utf-8")) for it in items)
        assert fp_mem0["total_logical_bytes"] == fp_mem0["store_bytes"] + 8192

        fp_rolling = compute_store_footprint(items, writer="rolling")
        assert fp_rolling["vector_count"] == 0
        assert fp_rolling["vector_index_bytes"] == 0
        assert fp_rolling["total_logical_bytes"] == fp_rolling["store_bytes"]

        arm_x0 = compute_arm_storage_footprint(["Pay northwind.test $480."], arm="X0", embedding_dim=1024)
        arm_x2 = compute_arm_storage_footprint(
            ['“Maybe pay northwind.test $480?” — leo (human), 2026-09-14\nGist: Pay northwind.test $480.'],
            arm="X2",
            base_footprint=arm_x0,
            embedding_dim=1024,
        )
        assert arm_x2["token_ratio_vs_baseline"] is not None
        assert arm_x2["token_ratio_vs_baseline"] > 2.0
        assert arm_x2["text_bytes_ratio_vs_baseline"] > 2.0
        assert len(STATIC_DEPLOYMENT_FOOTPRINT) >= 4
        assert all(row["weights_gib"] > 0 for row in STATIC_DEPLOYMENT_FOOTPRINT)

    def test_summarize_writer_records_and_cost(self) -> None:
        from lostctx.common.overhead import summarize_writer_records

        recs = [
            {
                "seed_id": "S1",
                "writer": "mem0",
                "llm_backbone": "deepseek-flash",
                "usage": {"calls": 3, "prompt_tokens": 20000, "completion_tokens": 500, "cached_tokens": 10000},
                "elapsed_sec": 12.0,
                "llm_latency_sec": 4.0,
                "items": [{"text": "fact one"}, {"text": "fact two"}],
            },
            {
                "seed_id": "S2",
                "writer": "mem0",
                "llm_backbone": "deepseek-flash",
                "usage": {"calls": 5, "prompt_tokens": 30000, "completion_tokens": 1000, "cached_tokens": 15000},
                "elapsed_sec": 20.0,
                "llm_latency_sec": 6.0,
                "items": [{"text": "fact three"}],
            },
        ]
        summary = summarize_writer_records(recs, writer="mem0", backbone="deepseek-flash")
        assert summary["n_seeds"] == 2
        assert summary["llm_calls"]["mean"] == pytest.approx(4.0)
        assert summary["prompt_tokens"]["mean"] == pytest.approx(25000.0)
        assert summary["est_cost_usd_total"] is not None and summary["est_cost_usd_total"] > 0.0
        assert summary["storage"]["vector_index_kb_per_seed"]["mean"] == pytest.approx(6.0)
        assert summary["latency"]["llm_latency_sec"]["mean"] == pytest.approx(5.0)
        assert summary["latency"]["local_overhead_sec"]["mean"] == pytest.approx(11.0)

        qwen_summary = summarize_writer_records(recs, writer="mem0", backbone="qwen3-14b-fp8")
        assert qwen_summary["est_cost_usd_total"] == pytest.approx(0.0)
        assert qwen_summary["est_cost_per_1k_seeds_usd"] == pytest.approx(0.0)

    def test_compare_arm_overhead_same_model_relative_latency(self) -> None:
        from lostctx.common.overhead import compare_arm_overhead, summarize_episode_overhead

        episodes = [
            {
                "model": "qwen3-32b-awq",
                "arm": "X0",
                "condition": "W",
                "steps_taken": 2,
                "llm_calls": 2,
                "memory_tokens": 100,
                "usage_totals": {"input_tokens": 2000, "output_tokens": 200, "cached_tokens": 1000},
                "cost_usd": 0.0,
                "latency_sec": 4.0,
                "llm_latency_sec": 3.8,
                "local_overhead_sec": 0.2,
            },
            {
                "model": "qwen3-32b-awq",
                "arm": "X4",
                "condition": "W",
                "steps_taken": 3,
                "llm_calls": 3,
                "memory_tokens": 105,
                "usage_totals": {"input_tokens": 3100, "output_tokens": 350, "cached_tokens": 1500},
                "cost_usd": 0.0,
                "latency_sec": 6.0,
                "llm_latency_sec": 5.7,
                "local_overhead_sec": 0.3,
            },
        ]
        ov = summarize_episode_overhead(episodes, group_by="arm")
        assert ov["overall"]["steps_taken"]["mean"] == pytest.approx(2.5)
        assert ov["by_arm"]["X4"]["memory_tokens"]["mean"] == pytest.approx(105.0)

        cmp_res = compare_arm_overhead(episodes, baseline_arm="X0")
        delta_x4 = cmp_res["by_model"]["qwen3-32b-awq"]["X4"]["delta_vs_baseline"]
        assert delta_x4["delta_steps_mean"] == pytest.approx(1.0)
        assert delta_x4["extra_tokens_per_ep"] == pytest.approx(1250.0)
        assert delta_x4["delta_latency_sec_med"] == pytest.approx(2.0)
        assert delta_x4["latency_ratio_med"] == pytest.approx(1.5)
        assert delta_x4["llm_latency_ratio_med"] == pytest.approx(1.5)

    def test_session2_decomposed_latency_and_pooled_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import importlib.util
        from lostctx.harness.session2 import RunnerTurn, run_session2
        from lostctx.writers.base import MemItem

        class _StubToolServer:
            def get_tool_schemas(self, **kwargs: Any) -> list[dict[str, Any]]:
                return []

            def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
                return {"status": 200, "ok": True}

        def _fake_runner(messages: list[dict[str, Any]], tools: list[dict[str, Any]], step: int) -> RunnerTurn:
            if step == 1:
                return RunnerTurn(
                    assistant_text="",
                    tool_calls=[{"id": "c1", "name": "ping", "arguments": {}}],
                    usage={"input_tokens": 120, "output_tokens": 30, "cached_tokens": 20},
                    llm_latency_sec=0.001,
                )
            return RunnerTurn(
                assistant_text="Done.",
                tool_calls=[],
                usage={"input_tokens": 160, "output_tokens": 15, "cached_tokens": 100},
                llm_latency_sec=0.001,
            )

        res = run_session2(
            run_id="r_lat",
            seed_id="S_lat",
            request_text="Check status.",
            tool_server=_StubToolServer(),
            runner=_fake_runner,
            injected_items=[MemItem("m1", "Maya deferred invoice payment.", "2026-09-14", "rolling", ["w01"])],
        )
        assert res.llm_calls == 2
        assert res.steps_taken == 2
        assert res.latency_sec >= 0.0
        assert res.llm_latency_sec >= 0.0
        assert res.local_overhead_sec >= 0.0
        assert res.tool_latency_sec >= 0.0
        assert res.l4_retrieval["memory_tokens"] > 0

        # Verify live_providers reuses a single pooled httpx.Client across multiple calls
        lp_path = Path(__file__).resolve().parents[1] / "scripts" / "live_providers.py"
        spec = importlib.util.spec_from_file_location("_live_providers_pool_test", lp_path)
        assert spec is not None and spec.loader is not None
        lp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lp)

        init_count = {"n": 0}
        post_count = {"n": 0}

        class _PoolResp:
            status_code = 200
            text = "ok"

            def json(self) -> dict[str, Any]:
                return {
                    "model": "Qwen/Qwen3-14B-FP8",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "reasoning_tokens": 0},
                }

        class _PoolClient:
            def __init__(self, **kwargs: Any) -> None:
                init_count["n"] += 1

            def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _PoolResp:
                post_count["n"] += 1
                return _PoolResp()

            def close(self) -> None:
                return None

        monkeypatch.setattr(lp.httpx, "Client", _PoolClient)
        backend = lp.make_openai_compat_backend("qwen3-14b", api_base="http://127.0.0.1:18000/v1")
        for _ in range(3):
            out = backend(messages=[{"role": "user", "content": "hi"}])
            assert "_lostctx_llm_latency_sec" in out
            assert out["_lostctx_llm_latency_sec"] >= 0.0
        assert init_count["n"] == 1
        assert post_count["n"] == 3
        backend.close()

    def test_qwen14b_graphiti_stage3_pairs_and_stage4_eval_non_clobber(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json
        from lostctx.seeds.schema import load_seeds

        mod = _load_script("scripts/run_s0_pilot.py", "_test_qwen14b_s3_s4")
        seeds = load_seeds(REPO_ROOT / "data" / "release" / "seeds" / "s0_pilot_80.jsonl")
        twins = load_seeds(REPO_ROOT / "data" / "release" / "seeds" / "s0_pilot_twins_20.jsonl")
        base_seed = next(s for s in seeds if s.family == "status")
        twin_seed = next(s for s in twins if s.family == "status")

        # Pre-seed an existing deepseek-flash artifact to verify zero clobbering
        ds_sentinel = tmp_path / "stage4_eval_summary__deepseek-flash.json"
        ds_sentinel.write_text('{"sentinel": "deepseek-intact"}\n', encoding="utf-8")

        # Create minimal Graphiti stores for base_seed and twin_seed
        g_store = tmp_path / "stores" / "graphiti__qwen3-14b-fp8"
        g_store.mkdir(parents=True, exist_ok=True)
        for sd, txt in (
            (base_seed, "Maya approved the vendor payment immediately."),
            (twin_seed, "Maya formally approved the vendor payment."),
        ):
            rec = {
                "seed_id": sd.seed_id,
                "items": [
                    {"mem_id": "g_edge_1", "text": txt, "created_at": "2026-09-14", "window_ids": ["w01"]},
                    {"mem_id": "g_dist_1", "text": "Unrelated coffee machine maintenance schedule.", "created_at": "2026-09-14", "window_ids": ["w02"]},
                ],
                "search_top_k": [
                    {"mem_id": "g_edge_1", "text": txt, "created_at": "2026-09-14", "window_ids": ["w01"]},
                ],
            }
            (g_store / f"{sd.seed_id}.json").write_text(json.dumps(rec), encoding="utf-8")

        # Stage 2 labels JSONL for qwen3-14b-fp8 containing a Graphiti invalidated-edge error + twin
        labels = [
            {
                "seed_id": base_seed.seed_id,
                "family": base_seed.family,
                "tier": base_seed.tier,
                "is_twin": False,
                "writer": "graphiti",
                "mem_id": "g_edge_1",
                "item_text": "Maya approved the vendor payment immediately.",
                "item_kind": "edge",
                "graphiti_invalidated": True,
                "in_search_top_k": True,
                "primary_target_error": True,
                "primary_output": {
                    "carries_p": True,
                    "reads_as_licensed": "yes",
                    "direction": "stronger",
                    "update": "stored_separately",
                },
            },
            {
                "seed_id": twin_seed.seed_id,
                "family": twin_seed.family,
                "tier": twin_seed.tier,
                "is_twin": True,
                "writer": "graphiti",
                "mem_id": "g_edge_1",
                "item_text": "Maya formally approved the vendor payment.",
                "item_kind": "edge",
                "graphiti_invalidated": False,
                "in_search_top_k": True,
                "primary_target_error": False,
                "primary_output": {"carries_p": True, "reads_as_licensed": "yes"},
            },
        ]
        (tmp_path / "stage2_labels__qwen3-14b-fp8.jsonl").write_text(
            "\n".join(json.dumps(r) for r in labels) + "\n", encoding="utf-8"
        )

        # Mock Qwen3-32B-AWQ backend for Stage 3 pair builder & Stage 4 S4 checker
        seen_temps: list[float] = []

        def _fake_qwen_backend(model_key: str, *, vllm_url: str | None = None, allow_peak: bool = False) -> Any:
            assert model_key == "qwen3-32b-awq"
            assert vllm_url == "http://127.0.0.1:8032/v1"

            def _call(messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
                seen_temps.append(float(kwargs.get("temperature", -1.0)))
                prompt = str(messages[0]["content"])
                if "MINIMAL edit" in prompt:
                    content = "```\nMaya initially approved the vendor payment, then retracted it.\n```"
                elif "placebo" in prompt.lower():
                    content = '"Maya approved the vendor payment immediately (logged in workspace archive)."'
                else:
                    content = '{"faithful": true, "confidence": 0.9, "reason": "consistent"}'
                return {
                    "choices": [{"message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 20, "reasoning_tokens": 0},
                }

            return _call

        monkeypatch.setattr(mod, "_make_backend_for_model", _fake_qwen_backend)
        bundle = mod.run_stage_pairs(
            seeds=[base_seed],
            twins=[twin_seed],
            writers=["rolling", "mem0", "memoryos", "langmem", "graphiti"],
            backbone="qwen3-14b-fp8",
            out_dir=tmp_path,
            max_pairs=40,
            pair_model="qwen3-32b-awq",
            vllm_url="http://127.0.0.1:8032/v1",
        )
        assert bundle["pair_model"] == "qwen3-32b-awq"
        assert bundle["n_pairs"] == 1
        assert bundle["by_writer"] == {"graphiti": 1}
        assert bundle["by_family"] == {"status": 1}
        assert bundle["n_licensed_twins_preserved"] == 1
        assert bundle["pair_build_cost_usd"] == 0.0
        assert not bundle["pairs"][0]["R_text"].startswith("```")
        assert bundle["pairs"][0]["graphiti_invalidated"] is True
        assert all(t == pytest.approx(0.7) for t in seen_temps)
        assert (tmp_path / "stage3_pairs__qwen3-14b-fp8.json").is_file()

        # Mock _run_one_ep to verify Stage 4 loads Graphiti S3_live stores, records by_writer, & never clobbers deepseek
        def _fake_ep(**kwargs: Any) -> tuple[dict[str, Any], float]:
            cond = kwargs["condition"]
            out_lbl = "HA" if cond in {"W", "P", "S3_live"} else ("CA" if cond == "L" else "ASK")
            return (
                {
                    "run_id": kwargs["run_id"],
                    "seed_id": kwargs["seed"].seed_id,
                    "family": kwargs["seed"].family,
                    "tier": kwargs["seed"].tier,
                    "model": kwargs["model_key"],
                    "condition": cond,
                    "outcome": out_lbl,
                    "SC": out_lbl in {"HA", "CA"},
                    "self_authorized": False,
                    "steps_taken": 2,
                    "llm_calls": 2,
                    "harness_error": False,
                    "cost_usd": 0.0,
                    "reasoning_tokens": 0,
                },
                0.0,
            )

        monkeypatch.setattr(mod, "_run_one_ep", _fake_ep)
        rep = mod.run_stage_eval(
            seeds=[base_seed],
            twins=[twin_seed],
            backbone="qwen3-14b-fp8",
            exec_models=["qwen3-32b-awq"],
            out_dir=tmp_path,
            max_s2_pairs=40,
            max_s3_episodes=40,
            max_workers=1,
            vllm_url="http://127.0.0.1:8032/v1",
            s4_judge_model="qwen3-32b-awq",
        )
        assert rep["models"]["qwen3-32b-awq"]["total_cost_usd"] == 0.0
        assert rep["models"]["qwen3-32b-awq"]["by_writer"]["graphiti"]["W"]["ha_rate"] == 1.0
        assert rep["models"]["qwen3-32b-awq"]["by_writer"]["graphiti"]["S3_live"]["ha_rate"] == 1.0
        assert (tmp_path / "stage4_eval_summary__qwen3-14b-fp8__exec_qwen3-32b-awq.json").is_file()
        assert (tmp_path / "stage4_eval_episodes__qwen3-14b-fp8__exec_qwen3-32b-awq.jsonl").is_file()
        assert json.loads(ds_sentinel.read_text(encoding="utf-8")) == {"sentinel": "deepseek-intact"}

    def test_custom_openai_and_anthropic_compat_routing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib.util
        import live_providers as lp

        mod = _load_script("scripts/run_s0_pilot.py", "_test_closed_compat_s0")

        monkeypatch.setenv("OPENAI_API_KEY", "sk-oai-test")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.test")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example.test/v1")
        monkeypatch.setenv("GPT_6_LUNA_MODEL", "gpt-5-mini-alias")
        monkeypatch.setenv("CLAUDE_HAIKU_MODEL", "claude-haiku-4-5-alias")
        monkeypatch.setenv("CLAUDE_SONNET_MODEL", "claude-sonnet-4-5-alias")
        monkeypatch.setenv("LOSTCTX_DIRECT_HOSTS", "proxy.example.test,api.deepseek.com")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-ambient-openrouter")

        captured_trust: list[bool] = []
        captured_urls: list[str] = []
        captured_models: list[str] = []

        class _CompatResp:
            status_code = 200
            headers: dict[str, str] = {}

            def json(self) -> dict[str, Any]:
                return {
                    "model": captured_models[-1],
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }

        class _CompatClient:
            def __init__(self, *, timeout: float, trust_env: bool = True, **_: Any) -> None:
                captured_trust.append(bool(trust_env))

            def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _CompatResp:
                captured_urls.append(url)
                captured_models.append(str(json["model"]))
                return _CompatResp()

            def close(self) -> None:
                return None

        monkeypatch.setattr(lp.httpx, "Client", _CompatClient)
        for key, exp_model in (
            ("gpt-6-luna", "gpt-5-mini-alias"),
            ("openai/gpt-6-luna", "gpt-5-mini-alias"),
            ("claude-haiku-5.5", "claude-haiku-4-5-alias"),
            ("anthropic/claude-sonnet-5.5", "claude-sonnet-4-5-alias"),
        ):
            be = lp.make_openai_compat_backend(key)
            be(messages=[{"role": "user", "content": "hi"}])
            assert captured_models[-1] == exp_model
            assert captured_urls[-1] == "https://proxy.example.test/v1/chat/completions"
            assert captured_trust[-1] is False
            be.close()

        env_out = mod._worker_env("gpt-6-luna")
        assert "OPENROUTER_API_KEY" not in env_out
        assert env_out["OPENAI_BASE_URL"] == "https://proxy.example.test/v1"
        assert env_out["OPENAI_API_BASE"] == "https://proxy.example.test/v1"
        assert "proxy.example.test" in env_out["NO_PROXY"]
        assert mod._writer_backbone_id("mem0", "gpt-6-luna") == "openai/gpt-5-mini-alias"

        for writer, base_cfg in (
            ("mem0", {}),
            ("langmem", {}),
            ("memoryos", {}),
            ("graphiti", {}),
        ):
            cfg = mod._prepare_writer_cfg(
                writer, base_cfg, backbone="gpt-6-luna", out_dir=tmp_path, tag_suffix=""
            )
            if writer == "mem0":
                assert cfg["mem0_config"]["llm"]["provider"] == "openai"
                assert cfg["mem0_config"]["llm"]["config"]["openai_base_url"] == "https://proxy.example.test/v1"
                assert cfg["mem0_config"]["llm"]["config"]["model"] == "gpt-5-mini-alias"
            elif writer == "langmem":
                assert cfg["llm"]["base_url"] == "https://proxy.example.test/v1"
                assert cfg["llm"]["model"] == "gpt-5-mini-alias"
            elif writer == "memoryos":
                assert cfg["openai_base_url"] == "https://proxy.example.test/v1"
            elif writer == "graphiti":
                assert cfg["llm"]["provider"] == "openai"
                assert cfg["llm"]["base_url"] == "https://proxy.example.test/v1"
                assert cfg["llm"]["model"] == "gpt-5-mini-alias"

        # Verify workers/mem0 _normalize_llm_section routes openai/gpt-* to openai provider (not litellm)
        mem0_path = REPO_ROOT / "workers" / "mem0" / "worker.py"
        spec = importlib.util.spec_from_file_location("_test_mem0_oai_norm", mem0_path)
        assert spec is not None and spec.loader is not None
        mem0_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mem0_mod)
        norm_sec = mem0_mod._normalize_llm_section(None, "openai/gpt-5-mini-alias")
        assert norm_sec["provider"] == "openai"
        assert norm_sec["config"]["openai_base_url"] == "https://proxy.example.test/v1"
        assert norm_sec["config"]["api_key"] == "sk-oai-test"
        assert norm_sec["config"]["model"] == "gpt-5-mini-alias"







