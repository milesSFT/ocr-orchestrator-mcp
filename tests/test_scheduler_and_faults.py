"""End-to-end scheduler tests covering multi-chunk OCR, fault injection, and recovery."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
from pypdf import PdfWriter

from ocr_orchestrator.config import (
    OrchestratorConfig,
    ProviderConfig,
    RetryConfig,
    SecurityConfig,
    StorageConfig,
)
from ocr_orchestrator.models import ChunkStatus, JobStatus, compute_params_hash
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockFaultScript, MockProvider
from ocr_orchestrator.store import SqliteJobStore


def _make_pdf(path: Path, pages: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=300, height=400)
    with path.open("wb") as fh:
        writer.write(fh)


def _make_config(tmp_path: Path, *, max_attempts: int = 3) -> OrchestratorConfig:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    return OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        retry=RetryConfig(max_attempts=max_attempts, base_backoff_s=0.01, max_backoff_s=0.05),
        providers={
            "mock": ProviderConfig(kind="mock", concurrency_slots=2, poll_interval_s=0.01)
        },
    )


async def _wait_for_terminal(scheduler: JobScheduler, auth_scope: str, job_id: str) -> dict:
    for _ in range(100):
        st = scheduler.get_job_status(auth_scope=auth_scope, job_id=job_id)
        if st["status"] in {"completed", "partial", "failed", "canceled"}:
            return st
        await asyncio.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal state in time")


@pytest.mark.asyncio
async def test_scheduler_normal_multi_chunk_and_paginated_read(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    src = tmp_path / "imports" / "sample.pdf"
    shutil.copy2("data/samples/phase0_sample.pdf", src)

    mock = MockProvider("mock", script=MockFaultScript(behaviors={1: ["blank_page"]}))
    sched = JobScheduler(cfg, providers={"mock": mock}, use_process_pool=True)
    await sched.startup()
    try:
        probe = await sched.probe_backends()
        assert probe["default_engine"] == "mock"

        insp = await sched.inspect_document(str(src))
        assert insp["page_count"] == 2

        sub = await sched.submit_job(auth_scope="scope-a", raw_file_path=str(src), chunk_pages=1)
        assert sub["status"] == "accepted"

        final = await _wait_for_terminal(sched, "scope-a", sub["job_id"])
        assert final["status"] == "completed"
        assert final["total_chunks"] == 2
        manifest = json.loads(Path(final["page_manifest_path"]).read_text(encoding="utf-8"))
        assert manifest["pages"][0]["status"] == "ok"
        assert manifest["pages"][1]["status"] == "blank_page"

        # Paginated reading + auth_scope isolation
        page1 = sched.read_result(auth_scope="scope-a", job_id=sub["job_id"], offset=0, limit=20)
        assert len(page1["content"].encode("utf-8")) <= 20
        assert page1["eof"] is False
        page_rest = sched.read_result(
            auth_scope="scope-a", job_id=sub["job_id"], offset=page1["next_offset"], limit=4096
        )
        assert page_rest["eof"] is True

        with pytest.raises(KeyError):
            sched.read_result(auth_scope="scope-b", job_id=sub["job_id"])
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_scheduler_never_retries_submission_unknown_and_caps_5xx(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, max_attempts=2)
    pdf = tmp_path / "imports" / "two_chunks.pdf"
    _make_pdf(pdf, 2)

    # Chunk 0 -> submission_timeout (must NOT auto-retry, stays at 1 attempt)
    # Chunk 1 -> two retryable_5xx errors -> capped at max_attempts=2 -> FAILED_PERMANENT
    script = MockFaultScript(
        behaviors={
            0: ["submission_timeout"],
            1: ["retryable_5xx", "retryable_5xx", "ok"],
        }
    )
    mock = MockProvider("mock", script=script)
    store = SqliteJobStore(cfg.storage.db_path)
    sched = JobScheduler(cfg, store=store, providers={"mock": mock}, use_process_pool=False)
    await sched.startup()
    try:
        sub = await sched.submit_job(auth_scope="local", raw_file_path=str(pdf), chunk_pages=1)
        final = await _wait_for_terminal(sched, "local", sub["job_id"])
        assert final["status"] == "failed"
        assert final["submission_unknown_count"] == 1

        chunks = store.get_chunks(sub["job_id"])
        statuses = {c.status for c in chunks}
        assert statuses == {ChunkStatus.SUBMISSION_UNKNOWN, ChunkStatus.FAILED_PERMANENT}
        for chunk in chunks:
            attempts = store.get_attempts(chunk.chunk_id)
            if chunk.status == ChunkStatus.SUBMISSION_UNKNOWN:
                assert len(attempts) == 1
            else:
                assert len(attempts) == 2
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_startup_reconcile_and_cancel_job(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = SqliteJobStore(cfg.storage.db_path)
    store.init_schema()

    # Simulate a dangling `submitting` chunk left behind by a crash before remote_task_id
    job, _ = store.create_or_attach_job(
        auth_scope="local",
        source_path="x.pdf",
        source_sha256="sha1",
        params_hash=compute_params_hash({"engine": "mock"}),
        engine_family="mock",
        allow_cloud=False,
    )
    chunks = store.register_chunks(job.job_id, [(1, 1)])
    store.begin_attempt(chunk_id=chunks[0].chunk_id, provider_name="mock", request_digest="d1")

    mock = MockProvider("mock", script=MockFaultScript(poll_delay_s=2.0))
    sched = JobScheduler(cfg, store=store, providers={"mock": mock}, use_process_pool=False)
    summary = await sched.startup()
    try:
        assert summary["marked_unknown"] == 1
        assert store.get_chunks(job.job_id)[0].status == ChunkStatus.SUBMISSION_UNKNOWN

        # Submit slow job and cancel it
        pdf = tmp_path / "imports" / "slow.pdf"
        _make_pdf(pdf, 1)
        sub = await sched.submit_job(auth_scope="local", raw_file_path=str(pdf), chunk_pages=1)
        await asyncio.sleep(0.05)
        cancel_res = await sched.cancel_job(auth_scope="local", job_id=sub["job_id"])
        assert cancel_res["status"] == JobStatus.CANCELED.value
    finally:
        await sched.shutdown()
