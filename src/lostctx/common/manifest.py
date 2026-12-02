"""Deterministic canonical JSON serialization and manifest freezing into RunRegistry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from lostctx.common.registry import RunRegistry

DEFAULT_MANIFEST_GLOBS: tuple[str, ...] = (
    "configs/budget.yaml",
    "configs/models.yaml",
    "configs/writers/*.yaml",
    "configs/prompts/*",
    "configs/lexicons/*",
    "src/lostctx/seeds/templates/*",
    "src/lostctx/label/rubrics/*",
    "src/lostctx/inclusion/guideline/*",
)


def canonical_json(obj: Any) -> str:
    """Serialize any JSON-compatible object deterministically (sorted keys, compact separators, UTF-8)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    return sha256_bytes(path.read_bytes())


def collect_manifest_files(
    root: Path,
    *,
    study: str | None = None,
    extra_paths: list[Path] | None = None,
) -> list[Path]:
    """Collect sorted, deduplicated files that define an experimental study configuration."""
    root_resolved = root.resolve()
    found: set[Path] = set()

    for pattern in DEFAULT_MANIFEST_GLOBS:
        for p in root_resolved.glob(pattern):
            if p.is_file():
                found.add(p.resolve())

    if study and study != "all":
        study_file = root_resolved / "configs" / "studies" / f"{study}.yaml"
        if study_file.is_file():
            found.add(study_file.resolve())
        else:
            raise FileNotFoundError(f"Study config not found: {study_file}")
    else:
        for p in (root_resolved / "configs" / "studies").glob("*.yaml"):
            if p.is_file():
                found.add(p.resolve())

    for extra in extra_paths or []:
        candidate = extra if extra.is_absolute() else (root_resolved / extra)
        if candidate.is_file():
            found.add(candidate.resolve())
        elif candidate.is_dir():
            for child in candidate.rglob("*"):
                if child.is_file():
                    found.add(child.resolve())
        else:
            raise FileNotFoundError(f"Manifest extra path not found: {candidate}")

    return sorted(found, key=lambda p: p.relative_to(root_resolved).as_posix())


def build_manifest(
    root: Path,
    *,
    study: str = "all",
    extra_paths: list[Path] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic manifest dictionary hashing configs, prompts, lexicons, templates, rubrics, and guidelines."""
    root_resolved = root.resolve()
    files = collect_manifest_files(root_resolved, study=study, extra_paths=extra_paths)

    file_hashes: dict[str, dict[str, Any]] = {}
    for fpath in files:
        rel = fpath.relative_to(root_resolved).as_posix()
        raw = fpath.read_bytes()
        file_hashes[rel] = {
            "sha256": sha256_bytes(raw),
            "bytes": len(raw),
        }

    study_config: dict[str, Any] | None = None
    if study and study != "all":
        study_path = root_resolved / "configs" / "studies" / f"{study}.yaml"
        study_config = yaml.safe_load(study_path.read_text(encoding="utf-8"))

    return {
        "schema_version": 1,
        "study": study,
        "files": file_hashes,
        "study_config": study_config,
        "metadata": metadata or {},
    }


def freeze(
    root: Path,
    *,
    study: str = "all",
    registry: RunRegistry | None = None,
    output_path: Path | None = None,
    extra_paths: list[Path] | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Freeze study inputs into canonical JSON, compute deterministic SHA-256, and register in RunRegistry."""
    manifest = build_manifest(root, study=study, extra_paths=extra_paths, metadata=metadata)
    payload = canonical_json(manifest)
    digest = sha256_bytes(payload.encode("utf-8"))

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")

    if registry is not None:
        registry.register_manifest(study=study, sha256=digest, manifest_json=payload)

    return digest, manifest
