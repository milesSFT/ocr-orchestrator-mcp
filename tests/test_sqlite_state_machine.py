"""Unit tests for SQLite state machine, dedup isolation, and generation fencing."""

from __future__ import annotations

from pathlib import Path

from ocr_orchestrator.models import (
    ChunkStatus,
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

    # Identical (auth_scope, source_sha256, params_hash) attaches to existing job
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

    # Changed processing params creates a distinct job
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

    # Different auth_scope cannot attach or read tenant-a's job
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

    # Generation 1 times out before obtaining remote_task_id -> submission_unknown
    att1 = store.begin_attempt(
        chunk_id=chunk.chunk_id,
        provider_name="mineru_tianshu",
        request_digest="req-1",
    )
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

    # After explicit operator authorization, generation 2 runs and commits v2
    att2 = store.begin_attempt(
        chunk_id=chunk.chunk_id,
        provider_name="mineru_tianshu",
        request_digest="req-2",
    )
    assert att2.generation == 2
    assert store.mark_remote_accepted(
        attempt_id=att2.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att2.generation,
        remote_task_id="tianshu-202",
    )
    committed = store.commit_chunk_result(
        attempt_id=att2.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att2.generation,
        artifact_path="artifacts/chunk_0000_v2.md",
        artifact_sha256="sha-v2",
    )
    assert committed is True

    # Late-arriving generation 1 result MUST be rejected and cannot overwrite v2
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
