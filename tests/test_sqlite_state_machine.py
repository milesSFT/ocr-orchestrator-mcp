"""Unit tests for SQLite state machine, dedup isolation, cancel guards, and generation fencing."""

from __future__ import annotations

from pathlib import Path

import pytest

from ocr_orchestrator.models import (
    ChunkStatus,
    JobStatus,
    PageManifest,
    PageRecord,
    PageStatus,
    compute_params_hash,
)
from ocr_orchestrator.store import SqliteJobStore


def _make_store(tmp_path: Path) -> SqliteJobStore:
    store = SqliteJobStore(tmp_path / "orchestrator.db")
    store.init_schema()
    return store


def test_dedup_scoped_by_auth_scope_sha256_and_params_hash(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    p1 = compute_params_hash({"engine": "mineru", "chunk_pages": 25})
    p2 = compute_params_hash({"engine": "mineru", "chunk_pages": 10})

    j1, created1 = store.create_or_attach_job(
        auth_scope="tenant-a",
        source_path="/imports/book.pdf",
        source_sha256="abc123",
        params_hash=p1,
        engine_family="mineru",
        allow_cloud=False,
    )
    assert created1 is True

    j1_again, created_again = store.create_or_attach_job(
        auth_scope="tenant-a",
        source_path="/imports/book.pdf",
        source_sha256="abc123",
        params_hash=p1,
        engine_family="mineru",
        allow_cloud=False,
    )
    assert created_again is False
    assert j1_again.job_id == j1.job_id

    j2, created2 = store.create_or_attach_job(
        auth_scope="tenant-a",
        source_path="/imports/book.pdf",
        source_sha256="abc123",
        params_hash=p2,
        engine_family="mineru",
        allow_cloud=False,
    )
    assert created2 is True
    assert j2.job_id != j1.job_id

    j3, created3 = store.create_or_attach_job(
        auth_scope="tenant-b",
        source_path="/imports/book.pdf",
        source_sha256="abc123",
        params_hash=p1,
        engine_family="mineru",
        allow_cloud=False,
    )
    assert created3 is True
    assert j3.job_id != j1.job_id
    assert store.get_job(j1.job_id, auth_scope="tenant-b") is None
    assert store.get_job(j1.job_id, auth_scope="tenant-a") is not None


def test_submission_unknown_and_generation_fencing(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    job, _ = store.create_or_attach_job(
        auth_scope="local",
        source_path="/imports/scan.pdf",
        source_sha256="deadbeef",
        params_hash=compute_params_hash({"engine": "mineru", "chunk_pages": 25}),
        engine_family="mineru",
        allow_cloud=False,
    )
    chunks = store.register_chunks(job.job_id, [(1, 25)])
    chunk = chunks[0]

    att1 = store.begin_attempt(
        chunk_id=chunk.chunk_id,
        provider_name="mineru_tianshu",
        request_digest="req-1",
    )
    assert att1 is not None
    assert att1.generation == 1
    assert store.mark_submission_unknown(
        attempt_id=att1.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att1.generation,
        reason="HTTP read timeout before response",
    )
    c_unknown = store.get_chunks(job.job_id)[0]
    assert c_unknown.status == ChunkStatus.SUBMISSION_UNKNOWN
    assert c_unknown.remote_task_id is None

    # Implicit retry from submission_unknown MUST fail state guard
    with pytest.raises(ValueError, match="submission_unknown"):
        store.begin_attempt(
            chunk_id=chunk.chunk_id,
            provider_name="mineru_tianshu",
            request_digest="req-2",
        )

    # Explicit operator recovery with allow_from_unknown=True transitions to generation 2
    att2 = store.begin_attempt(
        chunk_id=chunk.chunk_id,
        provider_name="mineru_tianshu",
        request_digest="req-2",
        allow_from_unknown=True,
    )
    assert att2 is not None
    assert att2.generation == 2
    assert store.mark_remote_accepted(
        attempt_id=att2.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att2.generation,
        remote_task_id="tianshu-202",
    )
    assert store.record_staging_intent(
        attempt_id=att2.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att2.generation,
        staged_path="staging/v2",
    )
    committed = store.commit_chunk_result(
        attempt_id=att2.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att2.generation,
        artifact_path="artifacts/chunk_0000_v2.md",
        artifact_sha256="sha-v2",
    )
    assert committed is True

    # Late-arriving generation 1 result MUST be rejected
    late_ok = store.commit_chunk_result(
        attempt_id=att1.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att1.generation,
        artifact_path="artifacts/chunk_0000_v1_stale.md",
        artifact_sha256="sha-v1",
    )
    assert late_ok is False

    final_chunk = store.get_chunks(job.job_id)[0]
    assert final_chunk.status == ChunkStatus.COMMITTED
    assert final_chunk.artifact_path == "artifacts/chunk_0000_v2.md"
    assert final_chunk.artifact_sha256 == "sha-v2"

    att1_after = store.get_attempt(att1.attempt_id)
    assert att1_after is not None
    assert att1_after.status == ChunkStatus.DISCARDED_STALE


def test_cancel_state_guards_same_generation_and_terminal_protection(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    job, _ = store.create_or_attach_job(
        auth_scope="scope-1",
        source_path="/imports/doc.pdf",
        source_sha256="sha-cancel",
        params_hash="p1",
        engine_family="mock",
        allow_cloud=False,
    )
    chunks = store.register_chunks(job.job_id, [(1, 1), (2, 2)])
    att0 = store.begin_attempt(
        chunk_id=chunks[0].chunk_id, provider_name="mock", request_digest="d0"
    )
    att1 = store.begin_attempt(
        chunk_id=chunks[1].chunk_id, provider_name="mock", request_digest="d1"
    )
    assert att0 is not None and att1 is not None
    assert store.mark_remote_accepted(
        attempt_id=att0.attempt_id,
        chunk_id=chunks[0].chunk_id,
        generation=att0.generation,
        remote_task_id="remote-0",
    )

    # Cancel requested while attempt 0 is running_remote and attempt 1 is still submitting
    req_job, newly, is_alias = store.request_job_cancel(job.job_id, auth_scope="scope-1")
    assert newly is True and is_alias is False and req_job is not None
    assert req_job.status == JobStatus.CANCEL_REQUESTED

    # Even within the same generation, commit is blocked once cancel_requested=1
    assert (
        store.commit_chunk_result(
            attempt_id=att0.attempt_id,
            chunk_id=chunks[0].chunk_id,
            generation=att0.generation,
            artifact_path="a",
            artifact_sha256="s",
        )
        is False
    )

    # Finalize cancel: failed remote cancel on chunk 0 -> NEEDS_DECISION (preserves remote_task_id);
    # submitting chunk 1 without remote_task_id -> SUBMISSION_UNKNOWN (never wiped to CANCELED)
    st0 = store.finalize_chunk_cancel(
        chunks[0].chunk_id, remote_cancel_state="failed", detail="upstream 500"
    )
    st1 = store.finalize_chunk_cancel(chunks[1].chunk_id, detail="canceled mid-submit")
    assert st0 == ChunkStatus.NEEDS_DECISION
    assert st1 == ChunkStatus.SUBMISSION_UNKNOWN
    c0_after = store.get_chunks(job.job_id)[0]
    assert c0_after.remote_task_id == "remote-0"

    # Terminal job protection: COMPLETED job cannot be overwritten to CANCELED
    done_job, _ = store.create_or_attach_job(
        auth_scope="scope-1",
        source_path="/imports/done.pdf",
        source_sha256="sha-done",
        params_hash="p2",
        engine_family="mock",
        allow_cloud=False,
    )
    assert store.update_job_status(done_job.job_id, JobStatus.COMPLETED) is True
    assert store.update_job_status(done_job.job_id, JobStatus.FAILED) is False
    c_done, newly_done, _ = store.request_job_cancel(done_job.job_id, auth_scope="scope-1")
    assert newly_done is False
    assert c_done is not None and c_done.status == JobStatus.COMPLETED


def test_page_manifest_distinguishes_structural_states() -> None:
    manifest = PageManifest(
        job_id="job-1",
        expected_pages=4,
        pages=[
            PageRecord(
                global_page_index=1,
                chunk_index=0,
                local_page_index=1,
                backend_page_id="0",
                status=PageStatus.OK,
                char_count=420,
            ),
            PageRecord(
                global_page_index=2,
                chunk_index=0,
                local_page_index=2,
                backend_page_id="1",
                status=PageStatus.BLANK_PAGE,
                char_count=0,
            ),
            PageRecord(
                global_page_index=3,
                chunk_index=0,
                local_page_index=3,
                backend_page_id=None,
                status=PageStatus.MISSING,
                char_count=0,
            ),
            PageRecord(
                global_page_index=4,
                chunk_index=0,
                local_page_index=4,
                backend_page_id=None,
                status=PageStatus.UNVERIFIED,
                char_count=120,
            ),
        ],
    )
    assert manifest.summary_counts() == {
        "ok": 1,
        "blank_page": 1,
        "missing": 1,
        "unverified": 1,
    }
