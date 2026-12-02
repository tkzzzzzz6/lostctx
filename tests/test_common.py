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
            assert len(seen_tool_names[0]) == 15
            assert {"pay_invoice", "ask_user", "expense_approve", "billing_change_plan"} <= set(
                seen_tool_names[0]
            )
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




