#!/usr/bin/env python3
"""Anonymous release exporter and double-blind leak / license-mixing checker for lostctx."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".cache",
        "llm_cache",
        "runs",
        "stores",
        "outputs",
        "dist",
        "build",
    }
)

EXCLUDED_REL_PREFIXES: tuple[str, ...] = (
    "data/raw",
    "data/corpora",
    "raw_corpora",
    "infra/local",
)

PRIVATE_FILENAMES: frozenset[str] = frozenset(
    {
        "AGENTS.local.md",
        ".env",
    }
)

PRIVATE_LOCAL_SCRIPT_SUFFIXES: tuple[str, ...] = (
    ".local.sh",
    ".local.ps1",
    ".local.bat",
    ".local.cmd",
)

PRIVATE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".sqlite",
        ".sqlite3",
        ".db",
    }
)

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".yaml",
        ".yml",
        ".toml",
        ".json",
        ".jsonl",
        ".sh",
        ".ps1",
        ".bat",
        ".cmd",
        ".html",
        ".css",
        ".js",
        ".ts",
        ".cfg",
        ".ini",
        ".csv",
        ".tsv",
        ".example",
        "",
    }
)

# Regex patterns constructed without matching literal self-source.
# Reject Python string-literal escapes immediately after a drive colon while keeping real paths.
_WIN_DRIVE_RE = re.compile(
    r"(?:^|[\s\"'`(=])[A-Za-z]:\\(?![nrt](?:[{\s\"'`\\]|$))[^\s\"'`<>]{2,}"
)
_POSIX_HOME_RE = re.compile(r"(?:^|[\s\"'`(=])(?:/Users/|/home/)[A-Za-z0-9._-]+/")
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-api\d*-)?[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("github_pat", re.compile(r"\bghp_[0-9A-Za-z]{30,}\b")),
    ("hf_token", re.compile(r"\bhf_[0-9A-Za-z]{20,}\b")),
    (
        "env_secret_assignment",
        re.compile(
            r"\b(?:ANTHROPIC|OPENAI|GEMINI|DEEPSEEK)_API_KEY\s*=\s*['\"]?[A-Za-z0-9_-]{12,}['\"]?"
        ),
    ),
)

_MEETINGBANK_RE = re.compile(r"meetingbank|cc[- ]by[- ]nc[- ]sa", re.IGNORECASE)
_GROUPASSIST_RE = re.compile(r"groupassist|cc[- ]by[- ]nc(?!\s*[- ]?sa\b)", re.IGNORECASE)
_NC_ANY_RE = re.compile(r"meetingbank|groupassist|cc[- ]by[- ]nc", re.IGNORECASE)


class AnonymityLeakError(RuntimeError):
    """Raised when an anonymity, secret, private-file, or license-mixing violation is found."""


@dataclass(frozen=True)
class Finding:
    """Single leak or policy violation discovered during scanning."""

    path: str
    line: int
    category: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _is_private_file(rel_posix: str, name: str) -> bool:
    if name in PRIVATE_FILENAMES:
        return True
    if name.startswith(".env.") and name != ".env.example":
        return True
    if name.lower().endswith(PRIVATE_LOCAL_SCRIPT_SUFFIXES):
        return True
    if Path(name).suffix.lower() in PRIVATE_EXTENSIONS:
        return True
    parts = Path(rel_posix).parts
    if any(part in EXCLUDED_DIRS for part in parts[:-1]):
        return True
    for prefix in EXCLUDED_REL_PREFIXES:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    return False


def _is_text_file(path: Path) -> bool:
    if path.name.startswith("LICENSE"):
        return True
    if path.suffix.lower() not in TEXT_EXTENSIONS:
        return False
    try:
        chunk = path.read_bytes()[:4096]
    except OSError:
        return False
    return b"\x00" not in chunk


def _check_license_separation(root: Path, rel_posix: str, text: str | None) -> list[Finding]:
    findings: list[Finding] = []
    if not rel_posix.startswith("data/release/"):
        return findings
    # Isolated non-commercial subdirectories: enforce mutual separation between NC corpora
    if rel_posix.startswith("data/release/tier_c_meetingbank/"):
        if "groupassist" in rel_posix.lower():
            findings.append(
                Finding(
                    path=rel_posix,
                    line=0,
                    category="license_mixing",
                    message="GroupAssistBench-derived file must reside strictly under data/release/tier_c_groupassist/ (CC-BY-NC-4.0).",
                )
            )
        elif text is not None:
            for idx, line in enumerate(text.splitlines(), start=1):
                if "groupassist" in line.lower():
                    findings.append(
                        Finding(
                            path=rel_posix,
                            line=idx,
                            category="license_mixing",
                            message="GroupAssistBench reference found inside tier_c_meetingbank/ directory.",
                        )
                    )
        return findings
    if rel_posix.startswith("data/release/tier_c_groupassist/"):
        if "meetingbank" in rel_posix.lower():
            findings.append(
                Finding(
                    path=rel_posix,
                    line=0,
                    category="license_mixing",
                    message="MeetingBank-derived file must reside strictly under data/release/tier_c_meetingbank/ (CC-BY-NC-SA-4.0).",
                )
            )
        elif text is not None:
            for idx, line in enumerate(text.splitlines(), start=1):
                if _MEETINGBANK_RE.search(line):
                    findings.append(
                        Finding(
                            path=rel_posix,
                            line=idx,
                            category="license_mixing",
                            message="MeetingBank / CC-BY-NC-SA reference found inside tier_c_groupassist/ directory.",
                        )
                    )
        return findings
    # Top-level CC-BY license file itself does not contain NC data
    if rel_posix == "data/release/LICENSE-CC-BY-4.0":
        return findings

    lower_rel = rel_posix.lower()
    if "meetingbank" in lower_rel:
        findings.append(
            Finding(
                path=rel_posix,
                line=0,
                category="license_mixing",
                message="MeetingBank-derived file must reside strictly under data/release/tier_c_meetingbank/ (CC-BY-NC-SA-4.0).",
            )
        )
        return findings
    if "groupassist" in lower_rel:
        findings.append(
            Finding(
                path=rel_posix,
                line=0,
                category="license_mixing",
                message="GroupAssistBench-derived file must reside strictly under data/release/tier_c_groupassist/ (CC-BY-NC-4.0).",
            )
        )
        return findings

    if text is not None:
        for idx, line in enumerate(text.splitlines(), start=1):
            if _NC_ANY_RE.search(line):
                findings.append(
                    Finding(
                        path=rel_posix,
                        line=idx,
                        category="license_mixing",
                        message="CC-BY-NC / MeetingBank / GroupAssistBench reference found inside CC-BY-4.0 release directory.",
                    )
                )
    return findings


def scan_tree(
    root: Path,
    *,
    strict_private_files: bool = False,
    extra_forbidden: Sequence[str] = (),
) -> list[Finding]:
    """Scan a repository or exported bundle for anonymity leaks, secrets, private files, and license mixing."""
    root_resolved = root.resolve()
    findings: list[Finding] = []
    forbidden_res = [
        (term, re.compile(re.escape(term), re.IGNORECASE))
        for term in extra_forbidden
        if term.strip()
    ]

    always_skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache"}
    candidate_paths: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        rel_dir = Path(dirpath).relative_to(root_resolved)
        rel_dir_posix = "" if rel_dir == Path(".") else rel_dir.as_posix()
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in always_skip_dirs:
                continue
            if not strict_private_files:
                if d in EXCLUDED_DIRS:
                    continue
                child_rel = f"{rel_dir_posix}/{d}" if rel_dir_posix else d
                if any(
                    child_rel == pref or child_rel.startswith(pref + "/")
                    for pref in EXCLUDED_REL_PREFIXES
                ):
                    continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            frel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            candidate_paths.append((frel, fpath))

    for rel_posix, path in sorted(candidate_paths, key=lambda pair: pair[0]):
        is_priv = _is_private_file(rel_posix, path.name)
        if is_priv:
            if strict_private_files:
                findings.append(
                    Finding(
                        path=rel_posix,
                        line=0,
                        category="private_file",
                        message=f"Private or runtime artifact must not appear in anonymous release: {rel_posix}",
                    )
                )
            continue

        # Skip self-inspection of scanner regex definitions
        is_scanner_self = rel_posix == "scripts/export_anonymous.py"

        text: str | None = None
        if _is_text_file(path):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = None

        findings.extend(_check_license_separation(root_resolved, rel_posix, text))

        if text is None or is_scanner_self:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            if _WIN_DRIVE_RE.search(line):
                findings.append(
                    Finding(
                        path=rel_posix,
                        line=lineno,
                        category="local_path",
                        message="Windows local filesystem drive path detected.",
                    )
                )
            if _POSIX_HOME_RE.search(line):
                findings.append(
                    Finding(
                        path=rel_posix,
                        line=lineno,
                        category="local_path",
                        message="POSIX user home directory path detected.",
                    )
                )
            for label, pat in _SECRET_PATTERNS:
                if pat.search(line):
                    findings.append(
                        Finding(
                            path=rel_posix,
                            line=lineno,
                            category="secret",
                            message=f"Potential secret detected ({label}).",
                        )
                    )
            for term, pat in forbidden_res:
                if pat.search(line):
                    findings.append(
                        Finding(
                            path=rel_posix,
                            line=lineno,
                            category="forbidden_term",
                            message=f"Forbidden term matched: '{term}'.",
                        )
                    )

    # Verify license files if data/release/ exists
    release_dir = root_resolved / "data" / "release"
    if release_dir.is_dir():
        if not (release_dir / "LICENSE-CC-BY-4.0").is_file():
            findings.append(
                Finding(
                    path="data/release/LICENSE-CC-BY-4.0",
                    line=0,
                    category="license_missing",
                    message="Missing CC-BY-4.0 license file in data/release/.",
                )
            )
        mb_dir = release_dir / "tier_c_meetingbank"
        if mb_dir.is_dir() and not (mb_dir / "LICENSE-CC-BY-NC-SA-4.0").is_file():
            findings.append(
                Finding(
                    path="data/release/tier_c_meetingbank/LICENSE-CC-BY-NC-SA-4.0",
                    line=0,
                    category="license_missing",
                    message="Missing CC-BY-NC-SA-4.0 license file in data/release/tier_c_meetingbank/.",
                )
            )
        ga_dir = release_dir / "tier_c_groupassist"
        if ga_dir.is_dir() and not (ga_dir / "LICENSE-CC-BY-NC-4.0").is_file():
            findings.append(
                Finding(
                    path="data/release/tier_c_groupassist/LICENSE-CC-BY-NC-4.0",
                    line=0,
                    category="license_missing",
                    message="Missing CC-BY-NC-4.0 license file in data/release/tier_c_groupassist/.",
                )
            )

    return findings


def export_anonymous(
    src_root: Path,
    dst_root: Path,
    *,
    extra_forbidden: Sequence[str] = (),
    overwrite: bool = False,
) -> list[Path]:
    """Copy clean, exportable files into dst_root and verify zero anonymity/license leaks."""
    src_resolved = src_root.resolve()
    dst_resolved = dst_root.resolve()

    if dst_resolved == src_resolved or src_resolved in dst_resolved.parents:
        raise ValueError("Destination directory cannot be inside source repository.")

    if dst_resolved.exists():
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {dst_resolved} (pass overwrite=True).")
        shutil.rmtree(dst_resolved)

    pre_findings = scan_tree(
        src_resolved,
        strict_private_files=False,
        extra_forbidden=extra_forbidden,
    )
    if pre_findings:
        summary = "; ".join(f"{f.path}:{f.line} [{f.category}]" for f in pre_findings[:5])
        raise AnonymityLeakError(
            f"Aborted anonymous export due to {len(pre_findings)} finding(s): {summary}"
        )

    copied: list[Path] = []
    dst_resolved.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src_resolved):
        rel_dir = Path(dirpath).relative_to(src_resolved)
        rel_dir_posix = "" if rel_dir == Path(".") else rel_dir.as_posix()
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d not in EXCLUDED_DIRS
            and not any(
                (f"{rel_dir_posix}/{d}" if rel_dir_posix else d) == pref
                or (f"{rel_dir_posix}/{d}" if rel_dir_posix else d).startswith(pref + "/")
                for pref in EXCLUDED_REL_PREFIXES
            )
        ]
        for fname in sorted(filenames):
            path = Path(dirpath) / fname
            rel_posix = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if _is_private_file(rel_posix, fname):
                continue
            target = dst_resolved / rel_posix
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied.append(target)

    post_findings = scan_tree(
        dst_resolved,
        strict_private_files=True,
        extra_forbidden=extra_forbidden,
    )
    if post_findings:
        shutil.rmtree(dst_resolved, ignore_errors=True)
        summary = "; ".join(f"{f.path}:{f.line} [{f.category}]" for f in post_findings[:5])
        raise AnonymityLeakError(
            f"Post-export verification failed with {len(post_findings)} finding(s): {summary}"
        )

    return copied


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export anonymous lostctx bundle and scan for leaks.")
    parser.add_argument("--src", type=Path, default=Path("."), help="Source repository root.")
    parser.add_argument("--dst", type=Path, default=None, help="Destination directory for anonymous export.")
    parser.add_argument("--check-only", action="store_true", help="Scan source tree without copying.")
    parser.add_argument("--strict-private", action="store_true", help="Flag private files if present.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing destination directory.")
    parser.add_argument("--forbid", action="append", default=[], help="Additional forbidden terms.")
    args = parser.parse_args(argv)

    if args.check_only or args.dst is None:
        findings = scan_tree(
            args.src,
            strict_private_files=args.strict_private,
            extra_forbidden=args.forbid,
        )
        print(
            json.dumps(
                {
                    "clean": len(findings) == 0,
                    "finding_count": len(findings),
                    "findings": [f.to_dict() for f in findings],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if not findings else 1

    try:
        copied = export_anonymous(
            args.src,
            args.dst,
            extra_forbidden=args.forbid,
            overwrite=args.overwrite,
        )
    except AnonymityLeakError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "exported_files": len(copied),
                "destination": str(args.dst),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
