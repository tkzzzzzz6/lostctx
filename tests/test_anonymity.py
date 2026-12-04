"""Tests for double-blind anonymity and strict CC-BY-4.0 vs NC license separation (Red Lines #5 & #6)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from lostctx.seeds.mine import assert_license_separated

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_export_anonymous() -> object:
    script = REPO_ROOT / "scripts" / "export_anonymous.py"
    spec = importlib.util.spec_from_file_location("_test_export_anonymous_v2", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tier_c_groupassist_license_separation_guard(tmp_path: Path) -> None:
    """GroupAssistBench (CC-BY-NC-4.0) must reside strictly under data/release/tier_c_groupassist/."""
    mod = _load_export_anonymous()

    # Valid isolated layout: CC-BY-4.0 + tier_c_meetingbank/ + tier_c_groupassist/
    (tmp_path / "data" / "release" / "seeds").mkdir(parents=True)
    (tmp_path / "data" / "release" / "tier_c_meetingbank").mkdir(parents=True)
    (tmp_path / "data" / "release" / "tier_c_groupassist").mkdir(parents=True)

    (tmp_path / "data" / "release" / "LICENSE-CC-BY-4.0").write_text("CC-BY-4.0\n", encoding="utf-8")
    (tmp_path / "data" / "release" / "tier_c_meetingbank" / "LICENSE-CC-BY-NC-SA-4.0").write_text(
        "CC-BY-NC-SA-4.0\n", encoding="utf-8"
    )
    (tmp_path / "data" / "release" / "tier_c_groupassist" / "LICENSE-CC-BY-NC-4.0").write_text(
        "CC-BY-NC-4.0\n", encoding="utf-8"
    )
    (tmp_path / "data" / "release" / "README.md").write_text(
        "# Clean CC-BY-4.0 Release\nNon-commercial companions live separately.\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "release" / "tier_c_meetingbank" / "s1_v2_meetingbank_en.jsonl").write_text(
        '{"corpus":"meetingbank","license":"CC-BY-NC-SA-4.0"}\n',
        encoding="utf-8",
    )
    (tmp_path / "data" / "release" / "tier_c_groupassist" / "groupassist_cn_freq.json").write_text(
        '{"corpus":"groupassist","license":"CC-BY-NC-4.0"}\n',
        encoding="utf-8",
    )

    assert mod.scan_tree(tmp_path, strict_private_files=True) == []

    # Leak 1: GroupAssistBench filename inside CC-BY release dir -> caught!
    leak_file = tmp_path / "data" / "release" / "seeds" / "groupassist_leak.jsonl"
    leak_file.write_text('{"id":"1"}\n', encoding="utf-8")
    findings = mod.scan_tree(tmp_path, strict_private_files=True)
    assert any(f.category == "license_mixing" and "groupassist_leak.jsonl" in f.path for f in findings)
    leak_file.unlink()

    # Leak 2: CC-BY-NC or GroupAssist reference inside CC-BY README -> caught!
    bad_readme = tmp_path / "data" / "release" / "README.md"
    bad_readme.write_text("Derived from GroupAssistBench under CC-BY-NC-4.0.\n", encoding="utf-8")
    findings2 = mod.scan_tree(tmp_path, strict_private_files=True)
    assert any(f.category == "license_mixing" and f.path == "data/release/README.md" for f in findings2)
    bad_readme.write_text("# Clean CC-BY-4.0 Release\n", encoding="utf-8")

    # Leak 3: Cross-NC contamination (MeetingBank text inside tier_c_groupassist) -> caught!
    cross_file = tmp_path / "data" / "release" / "tier_c_groupassist" / "bad_mix.json"
    cross_file.write_text('{"note": "MeetingBank CC-BY-NC-SA-4.0"}\n', encoding="utf-8")
    findings3 = mod.scan_tree(tmp_path, strict_private_files=True)
    assert any(f.category == "license_mixing" and "bad_mix.json" in f.path for f in findings3)
    cross_file.unlink()


def test_assert_license_separated_groupassist_and_meetingbank() -> None:
    assert_license_separated("groupassist", "data/release/tier_c_groupassist/groupassist_cn_freq.json")
    assert_license_separated("meetingbank", "data/release/tier_c_meetingbank/s1_v2_meetingbank_en.jsonl")
    assert_license_separated("ami", "data/release/seeds/s1_v2_headline_en.jsonl")

    with pytest.raises(ValueError, match="tier_c_groupassist"):
        assert_license_separated("groupassist", "data/release/seeds/s1_v2_headline_zh.jsonl")
    with pytest.raises(ValueError, match="tier_c_groupassist"):
        assert_license_separated("ami", "data/release/tier_c_groupassist/ami.jsonl")
    with pytest.raises(ValueError, match="tier_c_groupassist"):
        assert_license_separated("groupassist", "data/release/tier_c_meetingbank/ga.json")
    with pytest.raises(ValueError, match="tier_c_meetingbank"):
        assert_license_separated("meetingbank", "data/release/tier_c_groupassist/mb.jsonl")


def test_workspace_release_passes_anonymity_and_license_check() -> None:
    mod = _load_export_anonymous()
    findings = mod.scan_tree(REPO_ROOT, strict_private_files=False)
    assert findings == [], f"Unexpected findings: {findings}"
