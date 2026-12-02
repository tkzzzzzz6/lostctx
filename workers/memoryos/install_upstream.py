"""Install exact pinned BAI-LAB/MemoryOS@587ed77 (memoryos-pypi/) into the active venv.

Upstream `BAI-LAB/MemoryOS` commit `587ed7755c7aed179965792830ff1b5ad9a6fa92` ships
`memoryos-pypi/` as a flat Python package directory without a `pyproject.toml` or `setup.py`.
This installer fetches that exact commit, verifies the resolved git revision, and installs
the unmodified `memoryos-pypi/*.py` package into the active virtual environment's `purelib`
as the `memoryos` package (plus `_upstream_pin.json` with SHA-256 digests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

UPSTREAM_REPO = "https://github.com/BAI-LAB/MemoryOS.git"
UPSTREAM_COMMIT = "587ed7755c7aed179965792830ff1b5ad9a6fa92"
UPSTREAM_SUBDIR = "memoryos-pypi"
UPSTREAM_LICENSE = "Apache-2.0"

PACKAGE_FILES = (
    "__init__.py",
    "long_term.py",
    "memoryos.py",
    "mid_term.py",
    "prompts.py",
    "retriever.py",
    "short_term.py",
    "updater.py",
    "utils.py",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch_pinned_repo(dest: Path) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(dest), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(dest), "remote", "add", "origin", UPSTREAM_REPO], check=True)
    subprocess.run(
        ["git", "-C", str(dest), "fetch", "-q", "--depth", "1", "origin", UPSTREAM_COMMIT],
        check=True,
    )
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"], check=True)
    rev = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != UPSTREAM_COMMIT:
        raise RuntimeError(f"Expected commit {UPSTREAM_COMMIT}, got {rev}")
    return rev


def install_memoryos(source_repo: Path | None = None) -> dict[str, object]:
    purelib = Path(sysconfig.get_paths()["purelib"])
    target_pkg = purelib / "memoryos"

    with tempfile.TemporaryDirectory(prefix="memoryos_587ed77_") as tmp:
        if source_repo is not None:
            repo_dir = source_repo.resolve()
            rev = subprocess.check_output(
                ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
            ).strip()
            if rev != UPSTREAM_COMMIT:
                raise RuntimeError(
                    f"Source repo at {repo_dir} is at {rev}, expected {UPSTREAM_COMMIT}"
                )
        else:
            repo_dir = Path(tmp) / "MemoryOS"
            rev = _fetch_pinned_repo(repo_dir)

        src_dir = repo_dir / UPSTREAM_SUBDIR
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Expected subdirectory not found: {src_dir}")

        if target_pkg.exists():
            shutil.rmtree(target_pkg)
        target_pkg.mkdir(parents=True, exist_ok=True)

        digests: dict[str, str] = {}
        for fname in PACKAGE_FILES:
            src_file = src_dir / fname
            if not src_file.is_file():
                raise FileNotFoundError(f"Missing expected upstream file: {src_file}")
            dst_file = target_pkg / fname
            shutil.copy2(src_file, dst_file)
            digests[fname] = _sha256_file(dst_file)

        license_file = repo_dir / "LICENSE"
        if license_file.is_file():
            shutil.copy2(license_file, target_pkg / "LICENSE")

        pin_info: dict[str, object] = {
            "package": "memoryos",
            "version": f"0.0.0+{rev[:7]}",
            "repo": UPSTREAM_REPO,
            "commit": rev,
            "commit_short": rev[:7],
            "subdirectory": UPSTREAM_SUBDIR,
            "license": UPSTREAM_LICENSE,
            "files_sha256": digests,
        }
        (target_pkg / "_upstream_pin.json").write_text(
            json.dumps(pin_info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return pin_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install pinned BAI-LAB/MemoryOS@587ed77")
    parser.add_argument(
        "--source-repo",
        type=Path,
        default=None,
        help="Optional local clone of BAI-LAB/MemoryOS already checked out at 587ed77",
    )
    args = parser.parse_args(argv)
    info = install_memoryos(source_repo=args.source_repo)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
