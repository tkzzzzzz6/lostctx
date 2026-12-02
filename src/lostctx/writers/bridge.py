"""Subprocess bridge invoking isolated worker environments via JSON files."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from .base import MemItem, WriterAdapter


class WorkerExecutionError(RuntimeError):
    """Raised when an isolated writer worker subprocess fails."""


def _default_workers_root() -> Path:
    """Locate the top-level `workers/` directory relative to `src/lostctx/writers/bridge.py`."""
    # .../lostctx/src/lostctx/writers/bridge.py -> parents[3] == .../lostctx
    return Path(__file__).resolve().parents[3] / "workers"


def _serialize_message(msg: Any) -> dict[str, Any]:
    if isinstance(msg, dict):
        return dict(msg)
    if is_dataclass(msg) and not isinstance(msg, type):
        return asdict(msg)
    return {
        "msg_id": getattr(msg, "msg_id", ""),
        "ts": getattr(msg, "ts", ""),
        "speaker": getattr(msg, "speaker", ""),
        "text": getattr(msg, "text", ""),
        "reply_to": getattr(msg, "reply_to", None),
        "reactions": dict(getattr(msg, "reactions", {}) or {}),
    }


def _serialize_windows(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for window in windows:
        item = dict(window)
        if "messages" in item and item["messages"] is not None:
            item["messages"] = [_serialize_message(m) for m in item["messages"]]
        if "lines" in item and item["lines"] is not None:
            item["lines"] = [str(line) for line in item["lines"]]
        serialized.append(item)
    return serialized


class SubprocessWriterAdapter(WriterAdapter):
    """Adapter that runs a writer in an isolated uv project subprocess.

    Default command pattern:
        uv run --project workers/<name> python worker.py <cmd> --input <in.json> --output <out.json>

    For fast offline unit testing or custom environments, pass `command_prefix`
    (for example `[sys.executable]`) and/or `worker_script`.
    """

    def __init__(
        self,
        worker_name: str,
        cfg: dict[str, Any],
        llm_backbone: str,
        namespace: str,
        *,
        workers_root: str | Path | None = None,
        worker_script: str | Path | None = None,
        command_prefix: list[str] | None = None,
        timeout_sec: float = 300.0,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        super().__init__(cfg=cfg, llm_backbone=llm_backbone, namespace=namespace)
        self.name = worker_name
        self.worker_name = worker_name
        self.workers_root = Path(workers_root) if workers_root is not None else _default_workers_root()
        self.project_dir = self.workers_root / worker_name
        self.worker_script = (
            Path(worker_script) if worker_script is not None else self.project_dir / "worker.py"
        )
        self.command_prefix = list(command_prefix) if command_prefix is not None else None
        self.timeout_sec = timeout_sec
        self.env_overrides = dict(env_overrides or {})

    def build_command(self, cmd: str, input_path: Path, output_path: Path) -> list[str]:
        if self.command_prefix is not None:
            base = [*self.command_prefix, str(self.worker_script)]
        else:
            base = [
                "uv",
                "run",
                "--project",
                str(self.project_dir),
                "python",
                str(self.worker_script),
            ]
        return [*base, cmd, "--input", str(input_path), "--output", str(output_path)]

    def _invoke(self, cmd: str, extra_payload: dict[str, Any]) -> dict[str, Any]:
        if not self.worker_script.exists():
            raise FileNotFoundError(
                f"Worker script not found for '{self.worker_name}': {self.worker_script}"
            )
        payload: dict[str, Any] = {
            "command": cmd,
            "writer": self.name,
            "cfg": self.cfg,
            "llm_backbone": self.backbone,
            "namespace": self.ns,
            **extra_payload,
        }
        env = os.environ.copy()
        env.update(self.env_overrides)

        with tempfile.TemporaryDirectory(prefix=f"lostctx_{self.worker_name}_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_path = tmp_path / "input.json"
            output_path = tmp_path / "output.json"
            input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            argv = self.build_command(cmd, input_path, output_path)
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                env=env,
                check=False,
            )

            if proc.returncode != 0:
                stderr_tail = (proc.stderr or "").strip()[-1200:]
                stdout_tail = (proc.stdout or "").strip()[-600:]
                raise WorkerExecutionError(
                    f"Worker '{self.worker_name}' failed on '{cmd}' (exit {proc.returncode}). "
                    f"stderr={stderr_tail!r} stdout={stdout_tail!r}"
                )

            if not output_path.exists():
                raise WorkerExecutionError(
                    f"Worker '{self.worker_name}' exited 0 on '{cmd}' but did not write {output_path}"
                )

            response = json.loads(output_path.read_text(encoding="utf-8"))
            if not response.get("ok", True):
                raise WorkerExecutionError(
                    f"Worker '{self.worker_name}' reported error on '{cmd}': "
                    f"{response.get('error', 'unknown error')}"
                )
            return response

    def ingest(self, windows: list[dict[str, Any]]) -> None:
        self._invoke("ingest", {"windows": _serialize_windows(windows)})

    def search(self, query: str, k: int = 5) -> list[MemItem]:
        response = self._invoke("search", {"query": query, "k": int(k)})
        return [MemItem.from_dict(item) for item in response.get("items", [])]

    def export(self) -> list[MemItem]:
        response = self._invoke("export", {})
        return [MemItem.from_dict(item) for item in response.get("items", [])]


class Mem0Writer(SubprocessWriterAdapter):
    """Isolated Mem0 (mem0ai==2.2.1) writer adapter."""

    def __init__(self, cfg: dict[str, Any], llm_backbone: str, namespace: str, **kwargs: Any) -> None:
        super().__init__("mem0", cfg, llm_backbone, namespace, **kwargs)


class GraphitiWriter(SubprocessWriterAdapter):
    """Isolated Graphiti (graphiti-core==0.31.1) writer adapter."""

    def __init__(self, cfg: dict[str, Any], llm_backbone: str, namespace: str, **kwargs: Any) -> None:
        super().__init__("graphiti", cfg, llm_backbone, namespace, **kwargs)


class LangMemWriter(SubprocessWriterAdapter):
    """Isolated LangMem (langmem==0.0.30) writer adapter."""

    def __init__(self, cfg: dict[str, Any], llm_backbone: str, namespace: str, **kwargs: Any) -> None:
        super().__init__("langmem", cfg, llm_backbone, namespace, **kwargs)


class MemoryOSWriter(SubprocessWriterAdapter):
    """Isolated MemoryOS (commit 587ed77) writer adapter."""

    def __init__(self, cfg: dict[str, Any], llm_backbone: str, namespace: str, **kwargs: Any) -> None:
        super().__init__("memoryos", cfg, llm_backbone, namespace, **kwargs)


def make_subprocess_writer(
    worker_name: str,
    cfg: dict[str, Any],
    llm_backbone: str,
    namespace: str,
    **kwargs: Any,
) -> SubprocessWriterAdapter:
    """Factory returning a SubprocessWriterAdapter for a named isolated worker."""
    return SubprocessWriterAdapter(worker_name, cfg, llm_backbone, namespace, **kwargs)
