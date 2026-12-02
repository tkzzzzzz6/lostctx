"""Command-line interface for lostctx (lazy-loading heavy submodules)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import typer

from lostctx import __version__

app = typer.Typer(
    name="lostctx",
    help="CLI for the lostctx contextual-constraint memory evaluation suite.",
    no_args_is_help=True,
    add_completion=False,
)


def _find_repo_root(start: Path | None = None) -> Path:
    """Locate the lostctx repository root by searching upward for pyproject.toml + configs/."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(start.resolve())
    candidates.append(Path.cwd().resolve())
    candidates.append(Path(__file__).resolve().parents[2])

    for base in candidates:
        for parent in [base, *base.parents]:
            if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
                return parent
    return Path.cwd().resolve()


@app.command()
def info(
    root: Path | None = typer.Option(
        None, "--root", help="Repository root directory (auto-detected if omitted)."
    ),
) -> None:
    """Show package version, discovered configs, studies, and writer definitions."""
    import yaml

    repo_root = _find_repo_root(root)
    budget_path = repo_root / "configs" / "budget.yaml"
    studies = sorted(p.stem for p in (repo_root / "configs" / "studies").glob("*.yaml")) if (repo_root / "configs" / "studies").is_dir() else []
    writers = sorted(p.stem for p in (repo_root / "configs" / "writers").glob("*.yaml")) if (repo_root / "configs" / "writers").is_dir() else []

    project_cap = None
    if budget_path.is_file():
        budget_cfg = yaml.safe_load(budget_path.read_text(encoding="utf-8")) or {}
        project_cap = budget_cfg.get("project_cap_usd")

    payload = {
        "package": "lostctx",
        "version": __version__,
        "repo_root": repo_root.name,
        "project_cap_usd": project_cap,
        "studies": studies,
        "writers": writers,
    }
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


@app.command()
def smoke(
    root: Path | None = typer.Option(
        None, "--root", help="Repository root directory (auto-detected if omitted)."
    ),
) -> None:
    """Run an offline smoke check covering CostLedger, RunRegistry blind gate, manifest freeze, and config loading."""
    import datetime as dt

    import yaml

    from lostctx.common.cost import BudgetExceeded, CostLedger
    from lostctx.common.manifest import freeze as freeze_manifest
    from lostctx.common.registry import RunRegistry

    repo_root = _find_repo_root(root)
    budget_cfg = yaml.safe_load((repo_root / "configs" / "budget.yaml").read_text(encoding="utf-8"))
    models_cfg = yaml.safe_load((repo_root / "configs" / "models.yaml").read_text(encoding="utf-8"))

    with RunRegistry(":memory:") as reg:
        ledger = CostLedger(reg)
        cost = ledger.record(
            "S0",
            "gpt-6-luna",
            {"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 500},
            when=dt.date(2026, 10, 20),
        )
        gate_blocked = False
        try:
            reg.require_inclusion_hash("s2_main")
        except RuntimeError:
            gate_blocked = True

        gemini_blocked = False
        try:
            ledger.record(
                "seed_gen",
                "gemini-3.8-flash",
                {"prompt_tokens": 100, "completion_tokens": 10},
                when=dt.date(2027, 1, 1),
            )
        except BudgetExceeded:
            gemini_blocked = True

        digest, manifest = freeze_manifest(repo_root, study="s2_main", registry=reg)

    result = {
        "status": "ok" if (gate_blocked and gemini_blocked and cost > 0) else "failed",
        "budget_cap_usd": budget_cfg["project_cap_usd"],
        "executors_configured": len(models_cfg.get("executors", {})),
        "sample_call_cost_usd": round(cost, 8),
        "blind_inclusion_gate_enforced": gate_blocked,
        "gemini_2027_block_enforced": gemini_blocked,
        "s2_main_manifest_sha256": digest,
        "manifest_file_count": len(manifest["files"]),
    }
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    if result["status"] != "ok":
        raise typer.Exit(code=1)


@app.command()
def freeze(
    study: str = typer.Option("s2_main", "--study", help="Study config stem under configs/studies/ or 'all'."),
    root: Path | None = typer.Option(None, "--root", help="Repository root directory."),
    registry_path: Path | None = typer.Option(
        None, "--registry", help="Optional SQLite RunRegistry path to record the manifest SHA-256."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Optional path to write canonical frozen manifest JSON."
    ),
) -> None:
    """Freeze study configs, prompts, lexicons, templates, rubrics, and guidelines into a deterministic SHA-256 manifest."""
    from lostctx.common.manifest import freeze as freeze_manifest
    from lostctx.common.registry import RunRegistry

    repo_root = _find_repo_root(root)
    if registry_path is not None:
        with RunRegistry(registry_path) as reg:
            digest, manifest = freeze_manifest(
                repo_root, study=study, registry=reg, output_path=output
            )
    else:
        digest, manifest = freeze_manifest(repo_root, study=study, output_path=output)

    typer.echo(
        json.dumps(
            {
                "study": study,
                "sha256": digest,
                "file_count": len(manifest["files"]),
                "output": str(output) if output else None,
                "registered_in": str(registry_path) if registry_path else None,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command("check-anonymity")
def check_anonymity(
    root: Path | None = typer.Option(None, "--root", help="Repository root directory to scan."),
    strict_private: bool = typer.Option(
        False,
        "--strict-private",
        help="Flag private/gitignored files (AGENTS.local.md, .env, *.sqlite) if present.",
    ),
    forbid: list[str] = typer.Option(
        [], "--forbid", help="Additional case-insensitive terms to forbid (repeatable)."
    ),
) -> None:
    """Scan repository for double-blind anonymity leaks, secrets, local paths, and CC-BY/NC-SA license mixing."""
    repo_root = _find_repo_root(root)
    script_path = repo_root / "scripts" / "export_anonymous.py"
    if not script_path.is_file():
        typer.echo(f"Anonymity checker script not found at {script_path}", err=True)
        raise typer.Exit(code=2)

    spec = importlib.util.spec_from_file_location("_lostctx_export_anonymous", script_path)
    if spec is None or spec.loader is None:
        typer.echo("Failed to load scripts/export_anonymous.py", err=True)
        raise typer.Exit(code=2)
    mod: Any = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise

    findings = mod.scan_tree(
        repo_root,
        strict_private_files=strict_private,
        extra_forbidden=list(forbid),
    )
    payload = {
        "clean": len(findings) == 0,
        "finding_count": len(findings),
        "findings": [f.to_dict() for f in findings],
    }
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    if findings:
        raise typer.Exit(code=1)


@app.command()
def status(
    registry_path: Path = typer.Option(
        Path("runs/registry.sqlite"),
        "--registry",
        help="Path to SQLite RunRegistry database.",
    ),
    forecast_remaining: float = typer.Option(
        0.0,
        "--forecast-remaining",
        help="Forecasted remaining API/GPU spend (USD) for evaluating baseline_allowed().",
    ),
) -> None:
    """Inspect RunRegistry totals, stage spend vs. envelopes, inclusion hash gate status, and baseline eligibility."""
    from lostctx.common.cost import CAPS, CostLedger
    from lostctx.common.registry import RunRegistry

    if not registry_path.is_file():
        typer.echo(
            json.dumps(
                {
                    "exists": False,
                    "registry": str(registry_path),
                    "project_cap_usd": CAPS["project"],
                    "message": "Registry file does not exist yet.",
                },
                indent=2,
            )
        )
        return

    with RunRegistry(registry_path) as reg:
        ledger = CostLedger(reg)
        summary = reg.summary()
        summary["project_cap_usd"] = CAPS["project"]
        summary["remaining_to_cap_usd"] = round(CAPS["project"] - reg.project_total(), 4)
        summary["baseline_allowed"] = ledger.baseline_allowed(forecast_remaining)
        summary["inclusion_gate_unlocked"] = reg.get_inclusion_hash() is not None
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
