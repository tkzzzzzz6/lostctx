"""Unit tests for the shared GPU BAAI/bge-m3 embedding server and worker HTTP routing."""

from __future__ import annotations

import asyncio
import base64
import http.server
import importlib.util
import json
import math
import struct
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, module_name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_encoder(serve_mod: Any, *, dim: int = 1024, batch_size: int = 2) -> tuple[Any, list[int]]:
    """Build a deterministic pure-Python BGEM3Encoder with distinct CLS vs non-CLS tokens."""
    seen_batches: list[int] = []

    def _fake_tokenizer(
        batch: list[str],
        *,
        padding: bool = True,  # noqa: ARG001
        truncation: bool = True,  # noqa: ARG001
        max_length: int = 8192,  # noqa: ARG001
        return_tensors: str | None = None,  # noqa: ARG001
    ) -> dict[str, Any]:
        input_ids = [[101, max(1, len(text)), 102] for text in batch]
        attn_mask = [[1, 1, 1] for _ in batch]
        return {"input_ids": input_ids, "attention_mask": attn_mask, "_texts": list(batch)}

    def _fake_model(**encoded: Any) -> Any:
        texts = list(encoded["_texts"])
        seen_batches.append(len(texts))
        hidden: list[list[list[float]]] = []
        for text in texts:
            # CLS vector depends deterministically on text; non-CLS tokens are intentionally huge &
            # orthogonal so any accidental mean-pooling instead of CLS-pooling would fail assertions.
            cls_vec = [0.0] * dim
            seed_val = sum((i + 1) * ord(ch) for i, ch in enumerate(text)) % 97
            cls_vec[0] = 3.0 + (seed_val % 5)
            cls_vec[1] = 4.0
            cls_vec[min(dim - 1, 2 + (seed_val % 11))] = 1.5

            non_cls_tok = [0.0] * dim
            non_cls_tok[-1] = 1000.0
            hidden.append([cls_vec, non_cls_tok, non_cls_tok])
        return SimpleNamespace(last_hidden_state=hidden)

    cfg = serve_mod.ServerConfig(
        host="127.0.0.1",
        port=8001,
        model_id="BAAI/bge-m3",
        model_revision="5617a9f61b028005a4858fdac845db406aefb181",
        dtype="float16",
        device="cpu",
        batch_size=batch_size,
        max_length=8192,
        embedding_dim=dim,
    )
    enc = serve_mod.BGEM3Encoder(cfg, tokenizer=_fake_tokenizer, model=_fake_model)
    return enc, seen_batches


class _MockEmbeddingHTTPServer:
    """Loopback HTTP server implementing /v1/embeddings, /v1/models, and /health for worker tests."""

    def __init__(
        self,
        serve_mod: Any,
        *,
        dim: int = 1024,
        fail_first_n: int = 0,
        reverse_order: bool = False,
        override_dim: int | None = None,
    ) -> None:
        self.serve_mod = serve_mod
        self.encoder, _ = _make_fake_encoder(serve_mod, dim=dim, batch_size=64)
        self.fail_first_n = fail_first_n
        self.reverse_order = reverse_order
        self.override_dim = override_dim
        self.requests: list[dict[str, Any]] = []
        self._attempts = 0
        self._lock = threading.Lock()
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _MockEmbeddingHTTPServer:
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ARG002
                return None

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(200, outer.encoder.health_info())
                elif self.path == "/v1/models":
                    self._send_json(200, outer.serve_mod.build_models_response(outer.encoder.config))
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                with outer._lock:
                    outer._attempts += 1
                    attempt_num = outer._attempts
                    outer.requests.append(
                        {
                            "path": self.path,
                            "auth": self.headers.get("Authorization"),
                            "payload": payload,
                        }
                    )
                if attempt_num <= outer.fail_first_n:
                    self._send_json(503, {"error": "transient overload"})
                    return
                try:
                    resp = outer.serve_mod.handle_embeddings_request(outer.encoder, payload)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                if outer.override_dim is not None:
                    for item in resp["data"]:
                        item["embedding"] = item["embedding"][: outer.override_dim]
                if outer.reverse_order:
                    resp["data"] = list(reversed(resp["data"]))
                self._send_json(200, resp)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address
        return f"http://{host}:{port}/v1"

    def __exit__(self, *args: Any) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def test_serve_bge_m3_gpu_cls_pooling_l2_norm_batching_and_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_mod = _load_module("infra/serve_bge_m3_gpu.py", "_test_serve_bge_m3_gpu")

    # 1. ServerConfig defaults & revision resolution
    for var in ("HOST", "PORT", "MODEL_ID", "MODEL_PATH", "MODEL_REVISION", "DTYPE", "BATCH_SIZE", "MAX_LENGTH"):
        monkeypatch.delenv(var, raising=False)
    cfg = serve_mod.ServerConfig.from_env()
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8001
    assert cfg.model_id == "BAAI/bge-m3"
    assert cfg.dtype == "float16"
    assert cfg.batch_size == 64
    assert cfg.max_length == 8192
    assert cfg.embedding_dim == 1024

    sha = "5617a9f61b028005a4858fdac845db406aefb181"
    snap_dir = tmp_path / "models--BAAI--bge-m3" / "snapshots" / sha
    snap_dir.mkdir(parents=True)
    assert serve_mod.resolve_model_revision(str(snap_dir)) == sha
    assert serve_mod.resolve_model_revision(str(tmp_path), explicit_revision=sha) == sha

    # 2. CLS pooling + L2 normalization + micro-batching + empty/whitespace safety
    encoder, seen_batches = _make_fake_encoder(serve_mod, dim=1024, batch_size=2)
    resp = serve_mod.handle_embeddings_request(
        encoder,
        {"model": "BAAI/bge-m3", "input": ["alpha", "", "   ", "beta", "gamma"]},
    )
    assert seen_batches == [2, 2, 1]
    assert resp["object"] == "list"
    assert resp["model"] == "BAAI/bge-m3"
    assert resp["usage"]["prompt_tokens"] == 15
    assert resp["usage"]["total_tokens"] == 15
    assert len(resp["data"]) == 5
    for idx, item in enumerate(resp["data"]):
        assert item["index"] == idx
        vec = item["embedding"]
        assert len(vec) == 1024
        assert all(math.isfinite(x) for x in vec)
        # Verify CLS pooling (last dim must be 0.0, NOT polluted by non-CLS token's 1000.0)
        assert vec[-1] == pytest.approx(0.0, abs=1e-9)
        norm = math.sqrt(sum(x * x for x in vec))
        assert norm == pytest.approx(1.0, abs=1e-6)

    # 3. Single string input + base64 encoding + dimensions check
    single_resp = serve_mod.handle_embeddings_request(
        encoder,
        {"model": "BAAI/bge-m3", "input": "alpha", "dimensions": 1024},
    )
    assert len(single_resp["data"]) == 1
    assert single_resp["data"][0]["embedding"] == resp["data"][0]["embedding"]

    b64_resp = serve_mod.handle_embeddings_request(
        encoder,
        {"model": "BAAI/bge-m3", "input": "alpha", "encoding_format": "base64"},
    )
    decoded = struct.unpack("<1024f", base64.b64decode(b64_resp["data"][0]["embedding"]))
    assert list(decoded) == pytest.approx(single_resp["data"][0]["embedding"], abs=1e-6)

    with pytest.raises(ValueError, match="dimensions"):
        serve_mod.handle_embeddings_request(encoder, {"input": "alpha", "dimensions": 512})

    # 4. /v1/models and /health payloads
    models_resp = serve_mod.build_models_response(encoder.config, created_ts=1700000000)
    assert models_resp["data"][0]["id"] == "BAAI/bge-m3"
    assert models_resp["data"][0]["embedding_dim"] == 1024
    health = encoder.health_info()
    assert health["status"] == "ok"
    assert health["dim"] == 1024
    assert health["revision"] == sha
    assert health["device"] == "cpu"

    # 5. FastAPI create_app route signature must resolve annotations against module globals
    # (prevents `from __future__ import annotations` local-class NameError -> 422 query param bug)
    import inspect
    import typing

    registered_routes: dict[tuple[str, str], Any] = {}
    body_sentinel = object()

    class _FakeHTTPException(Exception):
        def __init__(self, status_code: int, detail: str) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class _FakeFastAPI:
        def __init__(self, **kwargs: Any) -> None:  # noqa: ARG002
            pass

        def get(self, path: str) -> Any:
            def _dec(fn: Any) -> Any:
                registered_routes[("GET", path)] = fn
                return fn

            return _dec

        def post(self, path: str) -> Any:
            def _dec(fn: Any) -> Any:
                registered_routes[("POST", path)] = fn
                return fn

            return _dec

    fake_fastapi = types.ModuleType("fastapi")
    fake_fastapi.FastAPI = _FakeFastAPI  # type: ignore[attr-defined]
    fake_fastapi.HTTPException = _FakeHTTPException  # type: ignore[attr-defined]
    fake_fastapi.Body = lambda default=...: (body_sentinel, default)  # type: ignore[attr-defined]
    saved_fastapi = sys.modules.get("fastapi")
    sys.modules["fastapi"] = fake_fastapi
    try:
        serve_mod.create_app(encoder)
        emb_fn = registered_routes[("POST", "/v1/embeddings")]
        # Must resolve cleanly in module globals (exact lookup FastAPI performs)
        hints = typing.get_type_hints(emb_fn, globalns=serve_mod.__dict__)
        assert hints["payload"] == dict[str, Any]
        sig = inspect.signature(emb_fn)
        assert sig.parameters["payload"].default == (body_sentinel, ...)
        out = emb_fn({"model": "BAAI/bge-m3", "input": ["route check"]})
        assert len(out["data"]) == 1 and len(out["data"][0]["embedding"]) == 1024
        with pytest.raises(_FakeHTTPException) as exc_info:
            emb_fn({"model": "BAAI/bge-m3", "input": "bad", "dimensions": 512})
        assert exc_info.value.status_code == 400
    finally:
        if saved_fastapi is None:
            sys.modules.pop("fastapi", None)
        else:
            sys.modules["fastapi"] = saved_fastapi


def test_serve_bge_m3_gpu_shell_script_hygiene() -> None:
    sh_path = REPO_ROOT / "infra" / "serve_bge_m3_gpu.sh"
    raw = sh_path.read_bytes()
    assert b"\r" not in raw, "serve_bge_m3_gpu.sh must use pure LF line endings"
    text = raw.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert 'HOST="${HOST:-127.0.0.1}"' in text
    assert 'PORT="${PORT:-8001}"' in text
    assert "0.0.0.0" not in text.split("exec python", 1)[-1]


def test_mem0_worker_remote_gpu_embedding_routing_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_mod = _load_module("infra/serve_bge_m3_gpu.py", "_test_serve_bge_m3_mem0")
    m_mod = _load_module("workers/mem0/worker.py", "_test_mem0_remote_emb")

    # Inject minimal fake mem0 package so we verify zero sentence_transformers/torch load
    orig_create_calls = {"n": 0}

    class _LocalFallbackEmbedder:
        dims = 1024

        def embed(self, text: str) -> list[float]:  # noqa: ARG002
            return [0.25] * 1024

    class _FakeEmbedderFactory:
        @classmethod
        def create(cls, provider_name: str, config: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ARG003
            orig_create_calls["n"] += 1
            return _LocalFallbackEmbedder()

    class _FakeMemory:
        @classmethod
        def from_config(cls, mem0_cfg: dict[str, Any]) -> Any:
            emb_cfg = (mem0_cfg.get("embedder") or {}).get("config") or {}
            emb = _FakeEmbedderFactory.create("huggingface", emb_cfg)
            return SimpleNamespace(embedding_model=emb, llm=None)

    fake_mem0 = types.ModuleType("mem0")
    fake_mem0.Memory = _FakeMemory  # type: ignore[attr-defined]
    fake_mem0_utils = types.ModuleType("mem0.utils")
    fake_mem0_factory = types.ModuleType("mem0.utils.factory")
    fake_mem0_factory.EmbedderFactory = _FakeEmbedderFactory  # type: ignore[attr-defined]

    injected = {
        "mem0": fake_mem0,
        "mem0.utils": fake_mem0_utils,
        "mem0.utils.factory": fake_mem0_factory,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)

    # Set a bogus ambient proxy to prove loopback trust_env=False + NO_PROXY bypass works
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)

    try:
        with _MockEmbeddingHTTPServer(serve_mod, fail_first_n=1, reverse_order=True) as srv:
            monkeypatch.setenv("LOSTCTX_EMBEDDING_BASE_URL", srv.base_url)
            m_mod._CACHED_MEM0_EMBEDDER.clear()
            base_cfg = {
                "mem0_config": {
                    "embedder": {"provider": "huggingface", "config": {"model": "BAAI/bge-m3", "embedding_dims": 1024}},
                    "vector_store": {"provider": "qdrant", "config": {"path": str(tmp_path / "q_{ns}")}},
                    "llm": {"provider": "openai", "config": {"model": "Qwen/Qwen3-14B-FP8", "openai_base_url": "http://127.0.0.1:8014/v1"}},
                }
            }
            mem = m_mod._build_memory(base_cfg, "openai/Qwen/Qwen3-14B-FP8", "ns1", read_only_export=False)
            assert orig_create_calls["n"] == 0, "Remote mode must never instantiate local HuggingFace embedder"
            assert isinstance(mem.embedding_model, m_mod._RemoteOpenAIEmbedding)

            # Retry recovers from initial 503 and re-sorts reversed server indices cleanly
            vecs = mem.embedding_model.embed_batch(["first fact", "second fact"])
            assert len(vecs) == 2
            assert len(vecs[0]) == 1024 and len(vecs[1]) == 1024
            assert vecs[0] != vecs[1]
            assert srv.requests[0]["auth"] == "Bearer EMPTY"
            assert len(srv.requests) == 2  # 1 failed 503 + 1 succeeded retry

            single = mem.embedding_model.embed("first fact")
            assert single == pytest.approx(vecs[0], abs=1e-6)
            assert "127.0.0.1" in (m_mod.os.environ.get("NO_PROXY") or "")

        # Dim mismatch must fail loudly with ValueError
        with _MockEmbeddingHTTPServer(serve_mod, override_dim=512) as bad_srv:
            bad_client = m_mod._RemoteOpenAIEmbedding(base_url=bad_srv.base_url, embedding_dims=1024, max_retries=1)
            with pytest.raises(ValueError, match="dim mismatch"):
                bad_client.embed("check dim")

        # Unsetting env var seamlessly restores local fallback
        monkeypatch.delenv("LOSTCTX_EMBEDDING_BASE_URL", raising=False)
        monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)
        mem_local = m_mod._build_memory(base_cfg, "openai/Qwen/Qwen3-14B-FP8", "ns2", read_only_export=False)
        assert orig_create_calls["n"] == 1
        assert isinstance(mem_local.embedding_model, _LocalFallbackEmbedder)
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_graphiti_worker_remote_gpu_embedding_and_skip_local_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_mod = _load_module("infra/serve_bge_m3_gpu.py", "_test_serve_bge_m3_graphiti")
    g_mod = _load_module("workers/graphiti/worker.py", "_test_graphiti_remote_emb")

    class _BaseEmbedderClient:
        pass

    class _BaseCrossEncoderClient:
        pass

    class _EmbedderConfig:
        def __init__(self, embedding_dim: int = 1024) -> None:
            self.embedding_dim = embedding_dim

    fake_gc = types.ModuleType("graphiti_core")
    fake_gc_emb = types.ModuleType("graphiti_core.embedder")
    fake_gc_emb_cli = types.ModuleType("graphiti_core.embedder.client")
    fake_gc_emb_cli.EmbedderClient = _BaseEmbedderClient  # type: ignore[attr-defined]
    fake_gc_emb_cli.EmbedderConfig = _EmbedderConfig  # type: ignore[attr-defined]
    fake_gc_ce = types.ModuleType("graphiti_core.cross_encoder")
    fake_gc_ce_cli = types.ModuleType("graphiti_core.cross_encoder.client")
    fake_gc_ce_cli.CrossEncoderClient = _BaseCrossEncoderClient  # type: ignore[attr-defined]

    injected = {
        "graphiti_core": fake_gc,
        "graphiti_core.embedder": fake_gc_emb,
        "graphiti_core.embedder.client": fake_gc_emb_cli,
        "graphiti_core.cross_encoder": fake_gc_ce,
        "graphiti_core.cross_encoder.client": fake_gc_ce_cli,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)

    def _forbid_local_st(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Local _get_sentence_transformer must not be called when remote URL is set")

    monkeypatch.setattr(g_mod, "_get_sentence_transformer", _forbid_local_st)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)

    try:
        with _MockEmbeddingHTTPServer(serve_mod, reverse_order=True) as srv:
            monkeypatch.setenv("LOSTCTX_EMBEDDING_BASE_URL", srv.base_url)
            g_mod._REMOTE_EMBEDDER_CACHE.clear()

            cfg = {"embedder": {"model": "BAAI/bge-m3", "embedding_dim": 1024}}
            emb = g_mod._build_local_embedder(cfg)
            ce = g_mod._build_local_cross_encoder(emb)

            async def _run_checks() -> None:
                v1 = await emb.create("invoice paid")
                assert len(v1) == 1024
                assert await emb.create("   ") == [0.0] * 1024
                batch = await emb.create_batch(["invoice paid", "expense retracted", ""])
                assert len(batch) == 3
                assert batch[0] == pytest.approx(v1, abs=1e-6)
                ranked = await ce.rank("invoice paid", ["expense retracted", "invoice paid"])
                assert ranked[0][0] == "invoice paid"
                assert ranked[0][1] == pytest.approx(1.0, abs=1e-5)

            asyncio.run(_run_checks())

            # _abatch_ingest with a pending job must NOT invoke _get_sentence_transformer
            async def _fake_aingest(p: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG001
                return {"graph_backend": "kuzu", "fallback_reason": None, "ingested_windows": 1, "llm_usage": {}}

            async def _fake_aexport(p: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG001
                return {"edges_count": 0, "summaries_count": 0, "items": []}

            monkeypatch.setattr(g_mod, "_aingest", _fake_aingest)
            monkeypatch.setattr(g_mod, "_aexport", _fake_aexport)
            res = asyncio.run(
                g_mod._abatch_ingest(
                    {
                        "cfg": cfg,
                        "llm_backbone": "openai/Qwen/Qwen3-14B-FP8",
                        "checkpoint_dir": str(tmp_path / "ckpts"),
                        "jobs": [{"seed_id": "S1", "namespace": "S1", "windows": []}],
                        "max_workers": 1,
                    }
                )
            )
            assert res["ok"] is True
            assert res["completed"] == 1
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_memoryos_worker_remote_gpu_embedding_httpx_and_urllib_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_mod = _load_module("infra/serve_bge_m3_gpu.py", "_test_serve_bge_m3_mos")
    mos_mod = _load_module("workers/memoryos/worker.py", "_test_memoryos_remote_emb")

    saved_fe = sys.modules.get("FlagEmbedding")
    saved_st = sys.modules.get("sentence_transformers")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)

    try:
        with _MockEmbeddingHTTPServer(serve_mod, reverse_order=True) as srv:
            # 1. Remote shim overrides pre-existing FlagEmbedding and installs lightweight ST import stub
            sys.modules["FlagEmbedding"] = types.ModuleType("FlagEmbedding")
            sys.modules.pop("sentence_transformers", None)
            monkeypatch.setenv("LOSTCTX_EMBEDDING_BASE_URL", srv.base_url)
            mos_mod._REMOTE_EMBEDDER_CACHE.clear()

            mos_mod._install_flagembedding_shim_if_needed("BAAI/bge-m3")
            fe_mod = sys.modules["FlagEmbedding"]
            st_mod = sys.modules["sentence_transformers"]
            assert getattr(fe_mod, "_lostctx_remote_url", None) == srv.base_url
            assert getattr(st_mod, "_lostctx_remote_stub", False) is True

            model = fe_mod.BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
            out = model.encode(["memory item A", "memory item B"], batch_size=2)
            vecs = out["dense_vecs"]
            assert isinstance(vecs, np.ndarray)
            assert vecs.dtype == np.float32
            assert vecs.shape == (2, 1024)
            assert np.linalg.norm(vecs[0]) == pytest.approx(1.0, abs=1e-5)

            # 2. Stdlib urllib.request fallback (matches workers/memoryos/.venv where httpx may be absent)
            urllib_client = mos_mod._RemoteOpenAIEmbeddingClient(base_url=srv.base_url)
            urllib_client._httpx_client = None
            u_vecs = urllib_client.embed_texts(["memory item A", "memory item B"])
            assert len(u_vecs) == 2
            assert u_vecs[0] == pytest.approx(vecs[0].tolist(), abs=1e-5)
            assert u_vecs[1] == pytest.approx(vecs[1].tolist(), abs=1e-5)
    finally:
        if saved_fe is None:
            sys.modules.pop("FlagEmbedding", None)
        else:
            sys.modules["FlagEmbedding"] = saved_fe
        if saved_st is None:
            sys.modules.pop("sentence_transformers", None)
        else:
            sys.modules["sentence_transformers"] = saved_st


def test_run_s0_pilot_embedding_url_cli_and_worker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    s0_mod = _load_module("scripts/run_s0_pilot.py", "_test_run_s0_pilot_emb")

    parser = s0_mod.build_arg_parser()
    args = parser.parse_args(
        [
            "--stage",
            "write",
            "--write-backbone",
            "qwen3-14b-fp8",
            "--vllm-url",
            "http://127.0.0.1:8014/v1",
            "--embedding-url",
            "http://127.0.0.1:8015/v1",
        ]
    )
    assert args.embedding_url == "http://127.0.0.1:8015/v1"

    # Explicit --embedding-url propagates to both env vars and merges loopback NO_PROXY even for DeepSeek
    monkeypatch.delenv("LOSTCTX_EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    env_ds = s0_mod._worker_env("deepseek-flash", embedding_url="http://127.0.0.1:8015/v1/embeddings")
    assert env_ds["LOSTCTX_EMBEDDING_BASE_URL"] == "http://127.0.0.1:8015/v1"
    assert env_ds["EMBEDDING_BASE_URL"] == "http://127.0.0.1:8015/v1"
    assert {"127.0.0.1", "localhost", "::1"} <= set(env_ds["NO_PROXY"].split(","))

    # Ambient LOSTCTX_EMBEDDING_BASE_URL is preserved when CLI flag is omitted
    monkeypatch.setenv("LOSTCTX_EMBEDDING_BASE_URL", "http://127.0.0.1:8033/v1")
    env_qwen = s0_mod._worker_env("qwen3-14b-fp8", vllm_url="http://127.0.0.1:8014/v1")
    assert env_qwen["LOSTCTX_EMBEDDING_BASE_URL"] == "http://127.0.0.1:8033/v1"
    assert env_qwen["EMBEDDING_BASE_URL"] == "http://127.0.0.1:8033/v1"
    assert env_qwen["VLLM_BASE_URL"] == "http://127.0.0.1:8014/v1"
