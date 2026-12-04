"""Tests for `ocr-orchestrator-admin` CLI and thin stateless stdio proxy."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import socket
from pathlib import Path

import pytest
import uvicorn

from ocr_orchestrator.cli import main as admin_main
from ocr_orchestrator.config import (
    OrchestratorConfig,
    ProviderConfig,
    SecurityConfig,
    ServerConfig,
    StorageConfig,
)
from ocr_orchestrator.models import ChunkStatus, JobStatus
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockProvider
from ocr_orchestrator.server import create_asgi_app
from ocr_orchestrator.stdio_proxy import run_stdio_bridge
from ocr_orchestrator.store import SqliteJobStore


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_admin_cli_list_resolve_and_audit_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "orchestrator.db"
    store = SqliteJobStore(db_path)
    store.init_schema()

    job, _ = store.create_accepted_job(
        auth_scope="local",
        source_path="/imports/doc.pdf",
        params_hash="p1",
        engine_family="mock",
        allow_cloud=False,
    )
    store.finalize_job_snapshot(
        job_id=job.job_id, source_sha256="sha1", snapshot_path="/snap.pdf", expected_pages=3
    )
    chunks = store.register_chunks(job.job_id, [(1, 1), (2, 2), (3, 3)])
    a0 = store.begin_attempt(chunk_id=chunks[0].chunk_id, provider_name="mock", request_digest="d0")
    a1 = store.begin_attempt(chunk_id=chunks[1].chunk_id, provider_name="mock", request_digest="d1")
    a2 = store.begin_attempt(chunk_id=chunks[2].chunk_id, provider_name="mock", request_digest="d2")
    assert a0 and a1 and a2
    store.mark_submission_unknown(
        attempt_id=a0.attempt_id, chunk_id=chunks[0].chunk_id, generation=1, reason="timeout"
    )
    store.mark_submission_unknown(
        attempt_id=a1.attempt_id, chunk_id=chunks[1].chunk_id, generation=1, reason="503"
    )
    store.mark_submission_unknown(
        attempt_id=a2.attempt_id, chunk_id=chunks[2].chunk_id, generation=1, reason="reset"
    )
    store.update_job_status(job.job_id, JobStatus.FAILED, error_detail="unresolved")

    assert admin_main(["--db-path", str(db_path), "list-unresolved"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 3

    # 1. abort
    assert (
        admin_main(
            [
                "--db-path",
                str(db_path),
                "resolve",
                "--chunk-id",
                chunks[0].chunk_id,
                "--action",
                "abort",
                "--reason",
                "duplicate verified externally",
            ]
        )
        == 0
    )
    res_abort = json.loads(capsys.readouterr().out)
    assert res_abort["new_status"] == ChunkStatus.FAILED_PERMANENT.value

    # 2. reconcile-id
    assert (
        admin_main(
            [
                "--db-path",
                str(db_path),
                "resolve",
                "--chunk-id",
                chunks[1].chunk_id,
                "--action",
                "reconcile-id",
                "--remote-task-id",
                "recovered-task-99",
                "--reason",
                "found id in upstream logs",
            ]
        )
        == 0
    )
    res_rec = json.loads(capsys.readouterr().out)
    assert res_rec["new_status"] == ChunkStatus.RUNNING_REMOTE.value
    assert res_rec["remote_task_id"] == "recovered-task-99"

    # 3. retry (re-opens FAILED job back to RUNNING)
    assert (
        admin_main(
            [
                "--db-path",
                str(db_path),
                "resolve",
                "--chunk-id",
                chunks[2].chunk_id,
                "--action",
                "retry",
                "--reason",
                "upstream confirmed never enqueued",
            ]
        )
        == 0
    )
    res_retry = json.loads(capsys.readouterr().out)
    assert res_retry["new_status"] == ChunkStatus.FAILED_RETRYABLE.value
    assert store.get_job_internal(job.job_id).status == JobStatus.RUNNING

    assert admin_main(["--db-path", str(db_path), "audit-log"]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["count"] == 3


@pytest.mark.asyncio
async def test_stdio_proxy_forwards_lines_to_stateless_http_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STDIO_PROXY_TOKEN", "bridge-secret")
    port = _find_free_port()
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    cfg = OrchestratorConfig(
        server=ServerConfig(
            host="127.0.0.1",
            port=port,
            mcp_path="/mcp",
            bearer_token_env="STDIO_PROXY_TOKEN",
            allowed_hosts=["127.0.0.1", "localhost"],
            allowed_origins=[f"http://127.0.0.1:{port}", f"http://localhost:{port}"],
        ),
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        providers={"mock": ProviderConfig(kind="mock", egress_class="local")},
    )
    sched = JobScheduler(cfg, providers={"mock": MockProvider("mock")}, use_process_pool=False)
    app = create_asgi_app(cfg, scheduler=sched, dev_no_auth=False)

    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    serve_task = asyncio.create_task(server.serve())
    try:
        import httpx

        base_url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(trust_env=False, timeout=5.0) as hc:
            for _ in range(50):
                try:
                    if (await hc.get(f"{base_url}/healthz")).status_code == 200:
                        break
                except httpx.HTTPError:
                    await asyncio.sleep(0.05)

        stdin_buf = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            + "\n"
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "ocr_probe_backends", "arguments": {}},
                }
            )
            + "\n"
        )
        stdout_buf = io.StringIO()
        rc = await run_stdio_bridge(
            endpoint_url=f"{base_url}/mcp",
            token="bridge-secret",
            origin=f"http://127.0.0.1:{port}",
            stdin=stdin_buf,
            stdout=stdout_buf,
        )
        assert rc == 0
        out_lines = [
            json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()
        ]
        assert len(out_lines) == 2
        assert len(out_lines[0]["result"]["tools"]) == 8
        assert out_lines[1]["result"]["structuredContent"]["default_engine"] == "mock"
    finally:
        server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await serve_task


@pytest.mark.asyncio
async def test_admin_cli_lock_guard_generation_alignment_and_stdio_resilience(
    tmp_path: Path,
) -> None:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "data" / "orchestrator.db"
    cfg = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=db_path,
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        providers={"mock": ProviderConfig(kind="mock", egress_class="local")},
    )
    sched = JobScheduler(cfg, providers={"mock": MockProvider("mock")}, use_process_pool=False)
    await sched.startup()
    try:
        store = SqliteJobStore(db_path)
        job, _ = store.create_accepted_job(
            auth_scope="local",
            source_path="/imports/doc.pdf",
            params_hash="p-lock",
            engine_family="mock",
            allow_cloud=False,
        )
        store.finalize_job_snapshot(
            job_id=job.job_id, source_sha256="sha-lock", snapshot_path="/snap.pdf", expected_pages=2
        )
        chunks = store.register_chunks(job.job_id, [(1, 1), (2, 2)])
        a0 = store.begin_attempt(
            chunk_id=chunks[0].chunk_id, provider_name="mock", request_digest="d0"
        )
        a1 = store.begin_attempt(
            chunk_id=chunks[1].chunk_id, provider_name="mock", request_digest="d1"
        )
        assert a0 and a1
        store.mark_remote_accepted(
            attempt_id=a0.attempt_id,
            chunk_id=chunks[0].chunk_id,
            generation=1,
            remote_task_id="t0",
        )
        # Simulates cancel failure bumping chunk generation to 2 -> NEEDS_DECISION
        store.finalize_chunk_cancel(
            chunks[0].chunk_id, remote_cancel_state="failed", detail="still running"
        )
        store.mark_submission_unknown(
            attempt_id=a1.attempt_id, chunk_id=chunks[1].chunk_id, generation=1, reason="timeout"
        )

        # 1. Admin CLI refuses `resolve` while running server holds `.lock`
        assert (
            admin_main(
                [
                    "--db-path",
                    str(db_path),
                    "resolve",
                    "--chunk-id",
                    chunks[0].chunk_id,
                    "--action",
                    "abort",
                    "--reason",
                    "while live",
                ]
            )
            == 2
        )

        # 2. Store validations: blank reason, limit <= 0, verifying job blocked
        with pytest.raises(ValueError, match="non-empty"):
            store.operator_resolve_chunk(chunk_id=chunks[0].chunk_id, action="abort", reason="   ")
        with pytest.raises(ValueError, match="limit"):
            store.list_operator_audit(limit=0)
        store.update_job_status(job.job_id, JobStatus.VERIFYING)
        with pytest.raises(ValueError, match="verifying"):
            store.operator_resolve_chunk(
                chunk_id=chunks[0].chunk_id, action="abort", reason="bad timing"
            )
        store.update_job_status(job.job_id, JobStatus.RUNNING)
    finally:
        await sched.shutdown()

    # After server stops: reconcile-id aligns chunk_attempts generation=2 and abort transitions job
    res_rec = store.operator_resolve_chunk(
        chunk_id=chunks[0].chunk_id,
        action="reconcile-id",
        reason="confirmed remote id",
        remote_task_id="t0-resumed",
    )
    assert res_rec["new_status"] == ChunkStatus.RUNNING_REMOTE.value
    atts0 = store.get_attempts(chunks[0].chunk_id)
    assert atts0[-1].generation == 2
    assert atts0[-1].remote_task_id == "t0-resumed"

    # Retry on chunk 1 increments operator retry quota
    store.operator_resolve_chunk(
        chunk_id=chunks[1].chunk_id,
        action="retry",
        reason="confirmed never enqueued",
    )
    assert store.count_operator_retries(chunks[1].chunk_id) == 1

    # Single-chunk job abort transitions RUNNING -> FAILED automatically
    job2, _ = store.create_accepted_job(
        auth_scope="local",
        source_path="/imports/doc2.pdf",
        params_hash="p-abort",
        engine_family="mock",
        allow_cloud=False,
    )
    store.finalize_job_snapshot(
        job_id=job2.job_id, source_sha256="sha-abort", snapshot_path="/snap2.pdf", expected_pages=1
    )
    c2 = store.register_chunks(job2.job_id, [(1, 1)])[0]
    a2 = store.begin_attempt(chunk_id=c2.chunk_id, provider_name="mock", request_digest="d2")
    assert a2
    store.mark_submission_unknown(
        attempt_id=a2.attempt_id, chunk_id=c2.chunk_id, generation=1, reason="lost"
    )
    store.operator_resolve_chunk(
        chunk_id=c2.chunk_id, action="abort", reason="confirmed duplicate"
    )
    assert store.get_job_internal(job2.job_id).status == JobStatus.FAILED

    # 3. Stdio proxy survives invalid JSON, oversized line, and HTTP 500 cleanly (UTF-8 preserved)
    import httpx

    def mock_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("id") == 99:
            return httpx.Response(500, text="server error")
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": payload["id"], "result": {"ok": "中文完成"}},
        )

    bad_lines = (
        "{bad json\n"
        + ("x" * 200)
        + "\n"
        + ("中" * 30)
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 100, "method": "tools/list"})
        + "\n"
    )
    out_stream = io.StringIO()
    rc = await run_stdio_bridge(
        endpoint_url="http://127.0.0.1:8765/mcp",
        max_line_bytes=64,
        stdin=io.StringIO(bad_lines),
        stdout=out_stream,
        transport=httpx.MockTransport(mock_handler),
    )
    assert rc == 0
    frames = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    assert len(frames) == 5
    assert frames[0]["error"]["code"] == -32700
    assert frames[1]["error"]["code"] == -32600
    assert frames[2]["error"]["code"] == -32600
    assert frames[3]["id"] == 99 and frames[3]["error"]["code"] == -32000
    assert frames[4] == {"jsonrpc": "2.0", "id": 100, "result": {"ok": "中文完成"}}


@pytest.mark.asyncio
async def test_operator_retry_grants_extra_attempt_on_scheduler_restart(tmp_path: Path) -> None:
    import shutil

    from ocr_orchestrator.config import RetryConfig
    from ocr_orchestrator.providers.mock import MockFaultScript

    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    src = imports / "doc.pdf"
    shutil.copy2("data/samples/phase0_sample.pdf", src)

    cfg = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        retry=RetryConfig(max_attempts=1, base_backoff_s=0.01, max_backoff_s=0.02),
        providers={"mock": ProviderConfig(kind="mock", egress_class="local", poll_interval_s=0.01)},
    )
    prov1 = MockProvider(
        "mock",
        egress_class="local",
        script=MockFaultScript(behaviors={0: ["submission_timeout"]}),
    )
    sched1 = JobScheduler(cfg, providers={"mock": prov1}, use_process_pool=False)
    await sched1.startup()
    try:
        sub = await sched1.submit_job(auth_scope="local", raw_file_path=str(src), engine="mock")
        job_id = sub["job_id"]
        for _ in range(100):
            if sched1.get_job_status(auth_scope="local", job_id=job_id)["status"] == "failed":
                break
            await asyncio.sleep(0.02)
        assert sched1.get_job_status(auth_scope="local", job_id=job_id)["status"] == "failed"
    finally:
        await sched1.shutdown()

    store = SqliteJobStore(cfg.storage.db_path)
    chunks = store.get_chunks(job_id)
    assert len(chunks) == 1
    assert chunks[0].status == ChunkStatus.SUBMISSION_UNKNOWN

    assert (
        admin_main(
            [
                "--db-path",
                str(cfg.storage.db_path),
                "resolve",
                "--chunk-id",
                chunks[0].chunk_id,
                "--action",
                "retry",
                "--reason",
                "verified never submitted upstream",
            ]
        )
        == 0
    )

    prov2 = MockProvider("mock", egress_class="local")
    sched2 = JobScheduler(cfg, providers={"mock": prov2}, use_process_pool=False)
    await sched2.startup()
    try:
        for _ in range(100):
            st = sched2.get_job_status(auth_scope="local", job_id=job_id)
            if st["status"] in {"completed", "partial", "failed"}:
                break
            await asyncio.sleep(0.02)
        final_st = sched2.get_job_status(auth_scope="local", job_id=job_id)
        assert final_st["status"] == "completed"
        assert prov2.submit_calls == 1
    finally:
        await sched2.shutdown()
