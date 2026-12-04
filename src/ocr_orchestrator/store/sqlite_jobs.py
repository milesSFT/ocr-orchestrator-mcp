"""SQLite WAL state store with short transactions, state guards, and generation fencing."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ocr_orchestrator.models import (
    ACTIVE_JOB_STATUSES,
    TERMINAL_JOB_STATUSES,
    AttemptRecord,
    BudgetExceededError,
    ChunkRecord,
    ChunkStatus,
    JobRecord,
    JobStatus,
)

TERMINAL_VALUES = tuple(s.value for s in TERMINAL_JOB_STATUSES)
TERMINAL_PLACEHOLDERS = ",".join("?" for _ in TERMINAL_VALUES)
ACTIVE_VALUES = tuple(s.value for s in ACTIVE_JOB_STATUSES)
ACTIVE_PLACEHOLDERS = ",".join("?" for _ in ACTIVE_VALUES)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    auth_scope TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    engine_family TEXT NOT NULL,
    allow_cloud INTEGER NOT NULL,
    status TEXT NOT NULL,
    canonical_job_id TEXT,
    chunk_pages INTEGER NOT NULL DEFAULT 25,
    method TEXT NOT NULL DEFAULT 'auto',
    backend TEXT,
    provider_target TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    expected_pages INTEGER,
    snapshot_path TEXT,
    result_dir TEXT,
    result_md_path TEXT,
    clean_md_path TEXT,
    page_manifest_path TEXT,
    qa_summary_path TEXT,
    structural_passed INTEGER,
    delivery_passed INTEGER,
    error_detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_dedup
    ON jobs (auth_scope, source_sha256, params_hash);

CREATE TABLE IF NOT EXISTS job_chunks (
    chunk_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    status TEXT NOT NULL,
    current_generation INTEGER NOT NULL DEFAULT 0,
    remote_task_id TEXT,
    chunk_input_path TEXT,
    staged_path TEXT,
    staged_sha256 TEXT,
    staged_publish_path TEXT,
    artifact_path TEXT,
    artifact_sha256 TEXT,
    error_detail TEXT,
    remote_cancel_state TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE (job_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS chunk_attempts (
    attempt_id TEXT PRIMARY KEY,
    chunk_id TEXT NOT NULL REFERENCES job_chunks(chunk_id) ON DELETE CASCADE,
    generation INTEGER NOT NULL,
    provider_name TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    status TEXT NOT NULL,
    remote_task_id TEXT,
    error_detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (chunk_id, generation)
);

CREATE TABLE IF NOT EXISTS egress_budget_ledger (
    entry_id TEXT PRIMARY KEY,
    utc_day TEXT NOT NULL,
    auth_scope TEXT NOT NULL,
    job_id TEXT NOT NULL UNIQUE REFERENCES jobs(job_id) ON DELETE CASCADE,
    provider_name TEXT NOT NULL,
    egress_class TEXT NOT NULL,
    reserved_pages INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_budget_day_class
    ON egress_budget_ledger (utc_day, egress_class, status);

CREATE TABLE IF NOT EXISTS operator_audit_log (
    audit_id TEXT PRIMARY KEY,
    chunk_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    action TEXT NOT NULL,
    reason TEXT NOT NULL,
    prev_status TEXT NOT NULL,
    new_status TEXT NOT NULL,
    remote_task_id TEXT,
    created_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _opt_bool(raw: object) -> bool | None:
    if raw is None:
        return None
    return bool(raw)


def _row_to_job(row: sqlite3.Row) -> JobRecord:
    keys = set(row.keys())
    return JobRecord(
        job_id=row["job_id"],
        auth_scope=row["auth_scope"],
        source_path=row["source_path"],
        source_sha256=row["source_sha256"],
        params_hash=row["params_hash"],
        engine_family=row["engine_family"],
        allow_cloud=bool(row["allow_cloud"]),
        status=JobStatus(row["status"]),
        canonical_job_id=row["canonical_job_id"] if "canonical_job_id" in keys else None,
        chunk_pages=int(row["chunk_pages"]) if "chunk_pages" in keys and row["chunk_pages"] else 25,
        method=str(row["method"]) if "method" in keys and row["method"] else "auto",
        backend=row["backend"] if "backend" in keys else None,
        provider_target=row["provider_target"] if "provider_target" in keys else None,
        cancel_requested=bool(row["cancel_requested"]) if "cancel_requested" in keys else False,
        expected_pages=row["expected_pages"] if "expected_pages" in keys else None,
        snapshot_path=row["snapshot_path"] if "snapshot_path" in keys else None,
        result_dir=row["result_dir"] if "result_dir" in keys else None,
        result_md_path=row["result_md_path"] if "result_md_path" in keys else None,
        clean_md_path=row["clean_md_path"] if "clean_md_path" in keys else None,
        page_manifest_path=row["page_manifest_path"] if "page_manifest_path" in keys else None,
        qa_summary_path=row["qa_summary_path"] if "qa_summary_path" in keys else None,
        structural_passed=(
            _opt_bool(row["structural_passed"]) if "structural_passed" in keys else None
        ),
        delivery_passed=_opt_bool(row["delivery_passed"]) if "delivery_passed" in keys else None,
        error_detail=row["error_detail"] if "error_detail" in keys else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_attempt(row: sqlite3.Row) -> AttemptRecord:
    return AttemptRecord(
        attempt_id=row["attempt_id"],
        chunk_id=row["chunk_id"],
        generation=row["generation"],
        provider_name=row["provider_name"],
        request_digest=row["request_digest"],
        status=ChunkStatus(row["status"]),
        remote_task_id=row["remote_task_id"],
        error_detail=row["error_detail"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    keys = set(row.keys())
    return ChunkRecord(
        chunk_id=row["chunk_id"],
        job_id=row["job_id"],
        chunk_index=row["chunk_index"],
        page_start=row["page_start"],
        page_end=row["page_end"],
        status=ChunkStatus(row["status"]),
        current_generation=row["current_generation"],
        remote_task_id=row["remote_task_id"],
        chunk_input_path=row["chunk_input_path"] if "chunk_input_path" in keys else None,
        staged_path=row["staged_path"] if "staged_path" in keys else None,
        staged_sha256=row["staged_sha256"] if "staged_sha256" in keys else None,
        staged_publish_path=(
            row["staged_publish_path"] if "staged_publish_path" in keys else None
        ),
        artifact_path=row["artifact_path"],
        artifact_sha256=row["artifact_sha256"],
        error_detail=row["error_detail"] if "error_detail" in keys else None,
        remote_cancel_state=row["remote_cancel_state"] if "remote_cancel_state" in keys else None,
        updated_at=row["updated_at"],
    )


class SqliteJobStore:
    """Single-scheduler SQLite state store using short WAL transactions."""

    def __init__(self, db_path: Path, *, busy_timeout_ms: int = 5000) -> None:
        self._db_path = db_path
        self._busy_timeout_ms = busy_timeout_ms

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self._db_path),
            timeout=self._busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if write and conn.in_transaction:
                conn.execute("COMMIT")
        except Exception:
            if write and conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables and indexes idempotently, migrating missing columns."""
        with self._connect(write=False) as conn:
            conn.executescript(SCHEMA_SQL)
            self._migrate_columns(
                conn,
                "jobs",
                {
                    "canonical_job_id": "TEXT",
                    "chunk_pages": "INTEGER NOT NULL DEFAULT 25",
                    "method": "TEXT NOT NULL DEFAULT 'auto'",
                    "backend": "TEXT",
                    "provider_target": "TEXT",
                    "cancel_requested": "INTEGER NOT NULL DEFAULT 0",
                    "expected_pages": "INTEGER",
                    "snapshot_path": "TEXT",
                    "result_dir": "TEXT",
                    "result_md_path": "TEXT",
                    "clean_md_path": "TEXT",
                    "page_manifest_path": "TEXT",
                    "qa_summary_path": "TEXT",
                    "structural_passed": "INTEGER",
                    "delivery_passed": "INTEGER",
                    "error_detail": "TEXT",
                },
            )
            self._migrate_columns(
                conn,
                "job_chunks",
                {
                    "chunk_input_path": "TEXT",
                    "staged_path": "TEXT",
                    "staged_sha256": "TEXT",
                    "staged_publish_path": "TEXT",
                    "error_detail": "TEXT",
                    "remote_cancel_state": "TEXT",
                },
            )

    def _migrate_columns(
        self, conn: sqlite3.Connection, table: str, migrations: dict[str, str]
    ) -> None:
        existing_cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col, col_type in migrations.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")

    def create_accepted_job(
        self,
        *,
        auth_scope: str,
        source_path: str,
        params_hash: str,
        engine_family: str,
        allow_cloud: bool,
        chunk_pages: int = 25,
        method: str = "auto",
        backend: str | None = None,
        provider_target: str | None = None,
        max_active_jobs_per_scope: int = 16,
    ) -> tuple[JobRecord, bool]:
        """Create a fresh `accepted` job (content-based dedup happens post-snapshot)."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            active_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt FROM jobs
                WHERE auth_scope = ? AND canonical_job_id IS NULL
                  AND status IN ({ACTIVE_PLACEHOLDERS})
                """,
                (auth_scope, *ACTIVE_VALUES),
            ).fetchone()
            if active_row and int(active_row["cnt"]) >= max_active_jobs_per_scope:
                raise ValueError(
                    f"Active job quota exceeded ({max_active_jobs_per_scope}) in current scope."
                )

            job_id = f"job-{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, auth_scope, source_path, source_sha256, params_hash,
                    engine_family, allow_cloud, status, chunk_pages, method,
                    backend, provider_target, cancel_requested, created_at, updated_at
                ) VALUES (?, ?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    job_id,
                    auth_scope,
                    source_path,
                    params_hash,
                    engine_family,
                    int(allow_cloud),
                    JobStatus.ACCEPTED.value,
                    chunk_pages,
                    method,
                    backend,
                    provider_target,
                    now,
                    now,
                ),
            )
            created = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert created is not None
            return _row_to_job(created), True

    def finalize_job_snapshot(
        self,
        *,
        job_id: str,
        source_sha256: str,
        snapshot_path: str,
        expected_pages: int,
    ) -> tuple[JobRecord, str | None]:
        """Persist snapshot SHA256/pages and atomically deduplicate by content SHA256."""
        reusable = (
            JobStatus.RUNNING.value,
            JobStatus.VERIFYING.value,
            JobStatus.COMPLETED.value,
        )
        placeholders = ",".join("?" for _ in reusable)
        now = _utc_now()
        with self._connect(write=True) as conn:
            job_row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job_row is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            if job_row["cancel_requested"] or job_row["status"] in TERMINAL_VALUES:
                return _row_to_job(job_row), None

            dup = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE auth_scope = ? AND canonical_job_id IS NULL
                  AND source_sha256 = ? AND params_hash = ? AND job_id != ?
                  AND (
                      status IN ({placeholders})
                      OR EXISTS (
                          SELECT 1 FROM job_chunks c
                          WHERE c.job_id = jobs.job_id
                            AND c.status IN (?, ?)
                      )
                  )
                ORDER BY created_at DESC LIMIT 1
                """,
                (
                    job_row["auth_scope"],
                    source_sha256,
                    job_row["params_hash"],
                    job_id,
                    *reusable,
                    ChunkStatus.SUBMISSION_UNKNOWN.value,
                    ChunkStatus.NEEDS_DECISION.value,
                ),
            ).fetchone()
            if dup is not None:
                dup_id = str(dup["job_id"])
                conn.execute(
                    """
                    UPDATE jobs
                    SET source_sha256 = ?, canonical_job_id = ?, snapshot_path = NULL,
                        status = ?, error_detail = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        source_sha256,
                        dup_id,
                        JobStatus.CANCELED.value,
                        f"Deduplicated alias of canonical job {dup_id}",
                        now,
                        job_id,
                    ),
                )
                return _row_to_job(dup), dup_id

            conn.execute(
                f"""
                UPDATE jobs
                SET source_sha256 = ?, snapshot_path = ?, expected_pages = ?,
                    status = ?, updated_at = ?
                WHERE job_id = ? AND cancel_requested = 0
                  AND status NOT IN ({TERMINAL_PLACEHOLDERS})
                """,
                (
                    source_sha256,
                    snapshot_path,
                    expected_pages,
                    JobStatus.RUNNING.value,
                    now,
                    job_id,
                    *TERMINAL_VALUES,
                ),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return _row_to_job(updated), None

    def claim_verifying(self, job_id: str) -> bool:
        """Atomically transition a non-canceled `running` job into `verifying`."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = ?, updated_at = ?
                WHERE job_id = ? AND status = ? AND cancel_requested = 0
                """,
                (JobStatus.VERIFYING.value, now, job_id, JobStatus.RUNNING.value),
            )
            return cur.rowcount > 0

    def commit_job_finalized(
        self,
        job_id: str,
        status: JobStatus,
        *,
        result_dir: str,
        result_md_path: str,
        clean_md_path: str | None = None,
        page_manifest_path: str,
        qa_summary_path: str,
        structural_passed: bool,
        delivery_passed: bool,
        error_detail: str | None = None,
    ) -> bool:
        """Atomically publish final outputs only while job is non-canceled `verifying`."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    result_dir = ?,
                    result_md_path = ?,
                    clean_md_path = ?,
                    page_manifest_path = ?,
                    qa_summary_path = ?,
                    structural_passed = ?,
                    delivery_passed = ?,
                    error_detail = ?,
                    updated_at = ?
                WHERE job_id = ? AND status = ? AND cancel_requested = 0
                """,
                (
                    status.value,
                    result_dir,
                    result_md_path,
                    clean_md_path,
                    page_manifest_path,
                    qa_summary_path,
                    int(structural_passed),
                    int(delivery_passed),
                    error_detail,
                    now,
                    job_id,
                    JobStatus.VERIFYING.value,
                ),
            )
            return cur.rowcount > 0

    def update_reprocessed_job(
        self,
        job_id: str,
        *,
        result_dir: str,
        result_md_path: str,
        clean_md_path: str | None,
        page_manifest_path: str,
        qa_summary_path: str,
        delivery_passed: bool,
    ) -> JobRecord:
        """Update terminal job artifact pointers after an offline immutable reprocess."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET result_dir = ?,
                    result_md_path = ?,
                    clean_md_path = ?,
                    page_manifest_path = ?,
                    qa_summary_path = ?,
                    delivery_passed = ?,
                    updated_at = ?
                WHERE job_id = ? AND canonical_job_id IS NULL AND status IN (?, ?)
                """,
                (
                    result_dir,
                    result_md_path,
                    clean_md_path,
                    page_manifest_path,
                    qa_summary_path,
                    int(delivery_passed),
                    now,
                    job_id,
                    JobStatus.COMPLETED.value,
                    JobStatus.PARTIAL.value,
                ),
            )
            if cur.rowcount == 0:
                raise ValueError(
                    f"Job '{job_id}' is not a canonical completed/partial job."
                )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert row is not None
            return _row_to_job(row)

    def commit_job_canceled(self, job_id: str, *, error_detail: str) -> JobRecord:
        """Transition `cancel_requested` -> `canceled` and return authoritative DB job row."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE job_id = ? AND status = ?
                """,
                (
                    JobStatus.CANCELED.value,
                    error_detail,
                    now,
                    job_id,
                    JobStatus.CANCEL_REQUESTED.value,
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown job_id: {job_id}")
            return _row_to_job(row)

    def update_job_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        result_dir: str | None = None,
        result_md_path: str | None = None,
        page_manifest_path: str | None = None,
        qa_summary_path: str | None = None,
        structural_passed: bool | None = None,
        delivery_passed: bool | None = None,
        error_detail: str | None = None,
    ) -> bool:
        """Update a non-terminal job's status and optional artifact metadata."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                f"""
                UPDATE jobs
                SET status = ?,
                    result_dir = COALESCE(?, result_dir),
                    result_md_path = COALESCE(?, result_md_path),
                    page_manifest_path = COALESCE(?, page_manifest_path),
                    qa_summary_path = COALESCE(?, qa_summary_path),
                    structural_passed = COALESCE(?, structural_passed),
                    delivery_passed = COALESCE(?, delivery_passed),
                    error_detail = COALESCE(?, error_detail),
                    updated_at = ?
                WHERE job_id = ? AND status NOT IN ({TERMINAL_PLACEHOLDERS})
                """,
                (
                    status.value,
                    result_dir,
                    result_md_path,
                    page_manifest_path,
                    qa_summary_path,
                    None if structural_passed is None else int(structural_passed),
                    None if delivery_passed is None else int(delivery_passed),
                    error_detail,
                    now,
                    job_id,
                    *TERMINAL_VALUES,
                ),
            )
            return cur.rowcount > 0

    def create_or_attach_job(
        self,
        *,
        auth_scope: str,
        source_path: str,
        source_sha256: str,
        params_hash: str,
        engine_family: str,
        allow_cloud: bool,
    ) -> tuple[JobRecord, bool]:
        """Attach to an active/completed canonical job in the same auth_scope, or create one."""
        reusable = (
            JobStatus.ACCEPTED.value,
            JobStatus.SNAPSHOTING.value,
            JobStatus.RUNNING.value,
            JobStatus.VERIFYING.value,
            JobStatus.COMPLETED.value,
        )
        placeholders = ",".join("?" for _ in reusable)
        now = _utc_now()
        with self._connect(write=True) as conn:
            existing = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE auth_scope = ? AND canonical_job_id IS NULL
                  AND source_sha256 = ? AND params_hash = ?
                  AND status IN ({placeholders})
                ORDER BY created_at DESC LIMIT 1
                """,
                (auth_scope, source_sha256, params_hash, *reusable),
            ).fetchone()
            if existing is not None:
                return _row_to_job(existing), False

            job_id = f"job-{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, auth_scope, source_path, source_sha256, params_hash,
                    engine_family, allow_cloud, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    auth_scope,
                    source_path,
                    source_sha256,
                    params_hash,
                    engine_family,
                    int(allow_cloud),
                    JobStatus.ACCEPTED.value,
                    now,
                    now,
                ),
            )
            created = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert created is not None
            return _row_to_job(created), True

    def register_chunks(
        self,
        job_id: str,
        items: list[tuple[int, int] | tuple[int, int, str | None]],
    ) -> list[ChunkRecord]:
        """Register ordered chunks with optional persisted split input paths."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            for idx, item in enumerate(items):
                page_start = item[0]
                page_end = item[1]
                chunk_input_path = item[2] if len(item) >= 3 else None
                chunk_id = f"{job_id}-c{idx:04d}"
                conn.execute(
                    """
                    INSERT INTO job_chunks (
                        chunk_id, job_id, chunk_index, page_start, page_end,
                        status, current_generation, chunk_input_path, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        chunk_id,
                        job_id,
                        idx,
                        page_start,
                        page_end,
                        ChunkStatus.PENDING.value,
                        chunk_input_path,
                        now,
                    ),
                )
            rows = conn.execute(
                "SELECT * FROM job_chunks WHERE job_id = ? ORDER BY chunk_index ASC",
                (job_id,),
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def begin_attempt(
        self,
        *,
        chunk_id: str,
        provider_name: str,
        request_digest: str,
        allow_from_unknown: bool = False,
    ) -> AttemptRecord | None:
        """Persist a new attempt BEFORE remote POST, enforcing chunk and job guards."""
        now = _utc_now()
        attempt_id = f"att-{uuid.uuid4().hex[:12]}"
        allowed_prev = {ChunkStatus.PENDING.value, ChunkStatus.FAILED_RETRYABLE.value}
        if allow_from_unknown:
            allowed_prev.update(
                {ChunkStatus.SUBMISSION_UNKNOWN.value, ChunkStatus.NEEDS_DECISION.value}
            )

        with self._connect(write=True) as conn:
            row = conn.execute(
                """
                SELECT c.current_generation, c.status AS chunk_status,
                       j.status AS job_status, j.cancel_requested
                FROM job_chunks c
                JOIN jobs j ON j.job_id = c.job_id
                WHERE c.chunk_id = ?
                """,
                (chunk_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown chunk_id: {chunk_id}")
            if row["cancel_requested"] or row["job_status"] in TERMINAL_VALUES:
                return None
            chunk_status = str(row["chunk_status"])
            if chunk_status not in allowed_prev:
                raise ValueError(
                    f"Cannot begin attempt for chunk '{chunk_id}' in state '{chunk_status}'"
                )

            new_gen = int(row["current_generation"]) + 1
            conn.execute(
                """
                UPDATE job_chunks
                SET current_generation = ?, status = ?, remote_task_id = NULL,
                    staged_path = NULL, staged_sha256 = NULL, staged_publish_path = NULL,
                    error_detail = NULL, updated_at = ?
                WHERE chunk_id = ?
                """,
                (new_gen, ChunkStatus.SUBMITTING.value, now, chunk_id),
            )
            conn.execute(
                """
                INSERT INTO chunk_attempts (
                    attempt_id, chunk_id, generation, provider_name,
                    request_digest, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    chunk_id,
                    new_gen,
                    provider_name,
                    request_digest,
                    ChunkStatus.SUBMITTING.value,
                    now,
                    now,
                ),
            )
            return AttemptRecord(
                attempt_id=attempt_id,
                chunk_id=chunk_id,
                generation=new_gen,
                provider_name=provider_name,
                request_digest=request_digest,
                status=ChunkStatus.SUBMITTING,
                created_at=now,
                updated_at=now,
            )

    def mark_remote_accepted(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        remote_task_id: str,
    ) -> bool:
        """Record remote_task_id on attempt and advance chunk only while `submitting`."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            # Always keep remote_task_id in chunk_attempts for late-response reconciliation.
            conn.execute(
                "UPDATE chunk_attempts SET remote_task_id = ?, updated_at = ? WHERE attempt_id = ?",
                (remote_task_id, now, attempt_id),
            )
            cur = conn.execute(
                f"""
                UPDATE job_chunks
                SET status = ?, remote_task_id = ?, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ? AND status = ?
                  AND EXISTS (
                      SELECT 1 FROM jobs j
                      WHERE j.job_id = job_chunks.job_id
                        AND j.cancel_requested = 0
                        AND j.status NOT IN ({TERMINAL_PLACEHOLDERS})
                  )
                """,
                (
                    ChunkStatus.RUNNING_REMOTE.value,
                    remote_task_id,
                    now,
                    chunk_id,
                    generation,
                    ChunkStatus.SUBMITTING.value,
                    *TERMINAL_VALUES,
                ),
            )
            if cur.rowcount == 0:
                conn.execute(
                    "UPDATE chunk_attempts SET status = ?, updated_at = ? WHERE attempt_id = ?",
                    (ChunkStatus.DISCARDED_STALE.value, now, attempt_id),
                )
                return False

            conn.execute(
                "UPDATE chunk_attempts SET status = ?, updated_at = ? WHERE attempt_id = ?",
                (ChunkStatus.RUNNING_REMOTE.value, now, attempt_id),
            )
            return True

    def mark_submission_unknown(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        reason: str,
    ) -> bool:
        """Transition a `submitting` chunk to `submission_unknown` without auto-retry."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ? AND status = ?
                """,
                (
                    ChunkStatus.SUBMISSION_UNKNOWN.value,
                    reason,
                    now,
                    chunk_id,
                    generation,
                    ChunkStatus.SUBMITTING.value,
                ),
            )
            if cur.rowcount == 0:
                conn.execute(
                    """
                    UPDATE chunk_attempts
                    SET status = ?, error_detail = ?, updated_at = ?
                    WHERE attempt_id = ?
                    """,
                    (ChunkStatus.DISCARDED_STALE.value, reason, now, attempt_id),
                )
                return False

            conn.execute(
                """
                UPDATE chunk_attempts
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE attempt_id = ?
                """,
                (ChunkStatus.SUBMISSION_UNKNOWN.value, reason, now, attempt_id),
            )
            return True

    def record_staging_intent(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        staged_path: str,
        staged_sha256: str | None = None,
        staged_publish_path: str | None = None,
    ) -> bool:
        """Persist staging intent + expected manifest hash before publishing chunk outputs."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                f"""
                UPDATE job_chunks
                SET status = ?, staged_path = ?, staged_sha256 = ?,
                    staged_publish_path = ?, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ? AND status IN (?, ?)
                  AND EXISTS (
                      SELECT 1 FROM jobs j
                      WHERE j.job_id = job_chunks.job_id
                        AND j.cancel_requested = 0
                        AND j.status NOT IN ({TERMINAL_PLACEHOLDERS})
                  )
                """,
                (
                    ChunkStatus.STAGING.value,
                    staged_path,
                    staged_sha256,
                    staged_publish_path,
                    now,
                    chunk_id,
                    generation,
                    ChunkStatus.RUNNING_REMOTE.value,
                    ChunkStatus.STAGING.value,
                    *TERMINAL_VALUES,
                ),
            )
            if cur.rowcount == 0:
                conn.execute(
                    "UPDATE chunk_attempts SET status = ?, updated_at = ? WHERE attempt_id = ?",
                    (ChunkStatus.DISCARDED_STALE.value, now, attempt_id),
                )
                return False
            conn.execute(
                "UPDATE chunk_attempts SET status = ?, updated_at = ? WHERE attempt_id = ?",
                (ChunkStatus.STAGING.value, now, attempt_id),
            )
            return True

    def commit_chunk_result(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        artifact_path: str,
        artifact_sha256: str,
    ) -> bool:
        """Commit published artifact only if generation, active state, and parent guard hold."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                f"""
                UPDATE job_chunks
                SET status = ?, artifact_path = ?, artifact_sha256 = ?,
                    staged_path = NULL, staged_sha256 = NULL, staged_publish_path = NULL,
                    error_detail = NULL, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ? AND status IN (?, ?)
                  AND EXISTS (
                      SELECT 1 FROM jobs j
                      WHERE j.job_id = job_chunks.job_id
                        AND j.cancel_requested = 0
                        AND j.status NOT IN ({TERMINAL_PLACEHOLDERS})
                  )
                """,
                (
                    ChunkStatus.COMMITTED.value,
                    artifact_path,
                    artifact_sha256,
                    now,
                    chunk_id,
                    generation,
                    ChunkStatus.RUNNING_REMOTE.value,
                    ChunkStatus.STAGING.value,
                    *TERMINAL_VALUES,
                ),
            )
            if cur.rowcount == 0:
                conn.execute(
                    "UPDATE chunk_attempts SET status = ?, updated_at = ? WHERE attempt_id = ?",
                    (ChunkStatus.DISCARDED_STALE.value, now, attempt_id),
                )
                return False

            conn.execute(
                "UPDATE chunk_attempts SET status = ?, updated_at = ? WHERE attempt_id = ?",
                (ChunkStatus.COMMITTED.value, now, attempt_id),
            )
            return True

    def mark_chunk_needs_decision(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        reason: str,
        remote_cancel_state: str | None = None,
    ) -> bool:
        """Park a chunk with an existing `remote_task_id` without issuing another POST."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, error_detail = ?,
                    remote_cancel_state = COALESCE(?, remote_cancel_state),
                    updated_at = ?
                WHERE chunk_id = ? AND current_generation = ? AND status IN (?, ?)
                """,
                (
                    ChunkStatus.NEEDS_DECISION.value,
                    reason,
                    remote_cancel_state,
                    now,
                    chunk_id,
                    generation,
                    ChunkStatus.RUNNING_REMOTE.value,
                    ChunkStatus.STAGING.value,
                ),
            )
            if cur.rowcount == 0:
                conn.execute(
                    """
                    UPDATE chunk_attempts
                    SET status = ?, error_detail = ?, updated_at = ?
                    WHERE attempt_id = ?
                    """,
                    (ChunkStatus.DISCARDED_STALE.value, reason, now, attempt_id),
                )
                return False
            conn.execute(
                """
                UPDATE chunk_attempts
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE attempt_id = ?
                """,
                (ChunkStatus.NEEDS_DECISION.value, reason, now, attempt_id),
            )
            return True

    def mark_chunk_remote_canceled(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        reason: str,
    ) -> bool:
        """Record remote-confirmed cancellation for the active generation."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, error_detail = ?, remote_cancel_state = 'confirmed', updated_at = ?
                WHERE chunk_id = ? AND current_generation = ? AND status IN (?, ?)
                """,
                (
                    ChunkStatus.CANCELED.value,
                    reason,
                    now,
                    chunk_id,
                    generation,
                    ChunkStatus.RUNNING_REMOTE.value,
                    ChunkStatus.STAGING.value,
                ),
            )
            if cur.rowcount == 0:
                return False
            conn.execute(
                """
                UPDATE chunk_attempts
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE attempt_id = ?
                """,
                (ChunkStatus.CANCELED.value, reason, now, attempt_id),
            )
            return True

    def mark_chunk_failed(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        permanent: bool,
        reason: str,
    ) -> bool:
        """Mark attempt and chunk as retryable or permanently failed with state guard."""
        target = ChunkStatus.FAILED_PERMANENT if permanent else ChunkStatus.FAILED_RETRYABLE
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ? AND status IN (?, ?, ?)
                """,
                (
                    target.value,
                    reason,
                    now,
                    chunk_id,
                    generation,
                    ChunkStatus.SUBMITTING.value,
                    ChunkStatus.RUNNING_REMOTE.value,
                    ChunkStatus.STAGING.value,
                ),
            )
            if cur.rowcount == 0:
                conn.execute(
                    """
                    UPDATE chunk_attempts
                    SET status = ?, error_detail = ?, updated_at = ?
                    WHERE attempt_id = ?
                    """,
                    (ChunkStatus.DISCARDED_STALE.value, reason, now, attempt_id),
                )
                return False

            conn.execute(
                """
                UPDATE chunk_attempts
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE attempt_id = ?
                """,
                (target.value, reason, now, attempt_id),
            )
            return True

    def mark_chunk_prep_failed(self, chunk_id: str, reason: str) -> bool:
        """Mark a pre-submit chunk permanently failed even before any attempt exists."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                f"""
                UPDATE job_chunks
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE chunk_id = ? AND status IN (?, ?)
                  AND EXISTS (
                      SELECT 1 FROM jobs j
                      WHERE j.job_id = job_chunks.job_id
                        AND j.status NOT IN ({TERMINAL_PLACEHOLDERS})
                  )
                """,
                (
                    ChunkStatus.FAILED_PERMANENT.value,
                    reason,
                    now,
                    chunk_id,
                    ChunkStatus.PENDING.value,
                    ChunkStatus.FAILED_RETRYABLE.value,
                    *TERMINAL_VALUES,
                ),
            )
            return cur.rowcount > 0

    def request_job_cancel(
        self, job_id: str, *, auth_scope: str
    ) -> tuple[JobRecord | None, bool, bool]:
        """Atomically record cancel intent; protect terminal and canonical aliased jobs."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ? AND auth_scope = ?",
                (job_id, auth_scope),
            ).fetchone()
            if row is None:
                return None, False, False
            job = _row_to_job(row)
            if job.canonical_job_id is not None:
                return job, False, True
            if job.status in TERMINAL_JOB_STATUSES or job.cancel_requested:
                return job, False, False

            conn.execute(
                """
                UPDATE jobs
                SET cancel_requested = 1, status = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (JobStatus.CANCEL_REQUESTED.value, now, job_id),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return _row_to_job(updated), True, False

    def finalize_chunk_cancel(
        self,
        chunk_id: str,
        *,
        remote_cancel_state: str | None = None,
        detail: str | None = None,
    ) -> ChunkStatus:
        """Apply generation-bumped fenced cancel transition preserving uncertainty & remote IDs."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM job_chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown chunk_id: {chunk_id}")
            current = ChunkStatus(row["status"])
            gen = int(row["current_generation"])

            if current in (
                ChunkStatus.COMMITTED,
                ChunkStatus.FAILED_PERMANENT,
                ChunkStatus.CANCELED,
                ChunkStatus.SUBMISSION_UNKNOWN,
            ):
                return current

            if current == ChunkStatus.SUBMITTING and not row["remote_task_id"]:
                conn.execute(
                    """
                    UPDATE job_chunks
                    SET status = ?, error_detail = COALESCE(?, error_detail), updated_at = ?
                    WHERE chunk_id = ?
                    """,
                    (ChunkStatus.SUBMISSION_UNKNOWN.value, detail, now, chunk_id),
                )
                conn.execute(
                    """
                    UPDATE chunk_attempts
                    SET status = ?, error_detail = COALESCE(?, error_detail), updated_at = ?
                    WHERE chunk_id = ? AND generation = ?
                    """,
                    (ChunkStatus.SUBMISSION_UNKNOWN.value, detail, now, chunk_id, gen),
                )
                return ChunkStatus.SUBMISSION_UNKNOWN

            new_gen = gen + 1
            if current in (ChunkStatus.PENDING, ChunkStatus.FAILED_RETRYABLE):
                target = ChunkStatus.CANCELED
            elif remote_cancel_state == "confirmed":
                target = ChunkStatus.CANCELED
            else:
                target = ChunkStatus.NEEDS_DECISION

            conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, current_generation = ?, staged_path = NULL,
                    staged_sha256 = NULL, staged_publish_path = NULL,
                    remote_cancel_state = COALESCE(?, remote_cancel_state),
                    error_detail = COALESCE(?, error_detail),
                    updated_at = ?
                WHERE chunk_id = ?
                """,
                (target.value, new_gen, remote_cancel_state, detail, now, chunk_id),
            )
            conn.execute(
                """
                UPDATE chunk_attempts
                SET status = ?, error_detail = COALESCE(?, error_detail), updated_at = ?
                WHERE chunk_id = ? AND generation = ?
                """,
                (target.value, detail, now, chunk_id, gen),
            )
            return target

    def count_outstanding_remote_chunks(self, provider_name: str) -> int:
        """Count chunks currently occupying or potentially occupying remote capacity."""
        active_remote = (
            ChunkStatus.SUBMITTING.value,
            ChunkStatus.RUNNING_REMOTE.value,
            ChunkStatus.SUBMISSION_UNKNOWN.value,
            ChunkStatus.NEEDS_DECISION.value,
            ChunkStatus.STAGING.value,
        )
        placeholders = ",".join("?" for _ in active_remote)
        with self._connect(write=False) as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM job_chunks c
                JOIN jobs j ON j.job_id = c.job_id
                WHERE j.canonical_job_id IS NULL
                  AND j.engine_family = ?
                  AND c.status IN ({placeholders})
                """,
                (provider_name, *active_remote),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_daily_cloud_usage(self, utc_day: str | None = None) -> dict[str, Any]:
        """Return reserved + committed cloud pages and USD spend for the UTC day."""
        day = utc_day or datetime.now(UTC).strftime("%Y-%m-%d")
        with self._connect(write=False) as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(reserved_pages), 0) AS pages,
                       COALESCE(SUM(estimated_cost_usd), 0.0) AS cost_usd
                FROM egress_budget_ledger
                WHERE utc_day = ? AND egress_class = 'cloud' AND status IN ('reserved', 'committed')
                """,
                (day,),
            ).fetchone()
            return {
                "utc_day": day,
                "used_pages": int(row["pages"]) if row else 0,
                "used_cost_usd": round(float(row["cost_usd"]), 6) if row else 0.0,
            }

    def reserve_cloud_budget(
        self,
        *,
        job_id: str,
        auth_scope: str,
        provider_name: str,
        pages: int,
        cost_per_page_usd: float,
        daily_page_limit: int,
        daily_cost_limit: float,
        per_job_page_limit: int,
        per_job_cost_limit: float,
    ) -> dict[str, Any]:
        """Atomically enforce per-job + daily cloud budgets inside `BEGIN IMMEDIATE`."""
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        now = _utc_now()
        est_cost = round(pages * cost_per_page_usd, 6)
        if pages > per_job_page_limit:
            raise BudgetExceededError(
                f"Job pages ({pages}) exceed per_job_cloud_page_limit ({per_job_page_limit})."
            )
        if est_cost > per_job_cost_limit + 1e-9:
            raise BudgetExceededError(
                f"Estimated cost ${est_cost:.4f} exceeds "
                f"per_job_cloud_cost_usd_limit (${per_job_cost_limit:.4f})."
            )

        with self._connect(write=True) as conn:
            existing = conn.execute(
                "SELECT * FROM egress_budget_ledger WHERE job_id = ?", (job_id,)
            ).fetchone()
            if existing is not None and str(existing["status"]) in ("reserved", "committed"):
                return {
                    "utc_day": existing["utc_day"],
                    "reserved_pages": int(existing["reserved_pages"]),
                    "estimated_cost_usd": float(existing["estimated_cost_usd"]),
                }

            row = conn.execute(
                """
                SELECT COALESCE(SUM(reserved_pages), 0) AS pages,
                       COALESCE(SUM(estimated_cost_usd), 0.0) AS cost_usd
                FROM egress_budget_ledger
                WHERE utc_day = ? AND egress_class = 'cloud' AND status IN ('reserved', 'committed')
                """,
                (day,),
            ).fetchone()
            used_pages = int(row["pages"]) if row else 0
            used_cost = float(row["cost_usd"]) if row else 0.0
            if used_pages + pages > daily_page_limit:
                raise BudgetExceededError(
                    f"Daily cloud page limit reached ({used_pages} + {pages} > {daily_page_limit})."
                )
            if used_cost + est_cost > daily_cost_limit + 1e-9:
                raise BudgetExceededError(
                    f"Daily cloud spend limit reached "
                    f"(${used_cost:.4f} + ${est_cost:.4f} > ${daily_cost_limit:.4f})."
                )

            if existing is not None:
                conn.execute(
                    """
                    UPDATE egress_budget_ledger
                    SET utc_day = ?, auth_scope = ?, provider_name = ?,
                        reserved_pages = ?, estimated_cost_usd = ?,
                        status = 'reserved', updated_at = ?
                    WHERE job_id = ?
                    """,
                    (day, auth_scope, provider_name, pages, est_cost, now, job_id),
                )
            else:
                entry_id = f"bdg-{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO egress_budget_ledger (
                        entry_id, utc_day, auth_scope, job_id, provider_name,
                        egress_class, reserved_pages, estimated_cost_usd,
                        status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'cloud', ?, ?, 'reserved', ?, ?)
                    """,
                    (entry_id, day, auth_scope, job_id, provider_name, pages, est_cost, now, now),
                )
            return {
                "utc_day": day,
                "reserved_pages": pages,
                "estimated_cost_usd": est_cost,
            }

    def settle_cloud_budget(
        self,
        job_id: str,
        *,
        committed_pages: int,
        cost_per_page_usd: float,
        release_all: bool = False,
    ) -> None:
        """Finalize or release a previously reserved cloud budget ledger row."""
        now = _utc_now()
        new_status = "released" if release_all else "committed"
        final_pages = 0 if release_all else max(0, committed_pages)
        final_cost = 0.0 if release_all else round(final_pages * cost_per_page_usd, 6)
        with self._connect(write=True) as conn:
            conn.execute(
                """
                UPDATE egress_budget_ledger
                SET status = ?, reserved_pages = ?, estimated_cost_usd = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (new_status, final_pages, final_cost, now, job_id),
            )

    def list_unresolved_chunks(self) -> list[dict[str, Any]]:
        """List chunks awaiting operator action (`submission_unknown` or `needs_decision`)."""
        with self._connect(write=False) as conn:
            rows = conn.execute(
                """
                SELECT c.chunk_id, c.job_id, c.chunk_index, c.page_start, c.page_end,
                       c.status AS chunk_status, c.current_generation, c.remote_task_id,
                       c.remote_cancel_state, c.error_detail, c.updated_at,
                       j.auth_scope, j.engine_family, j.provider_target, j.status AS job_status
                FROM job_chunks c
                JOIN jobs j ON j.job_id = c.job_id
                WHERE c.status IN (?, ?)
                ORDER BY c.updated_at ASC
                """,
                (ChunkStatus.SUBMISSION_UNKNOWN.value, ChunkStatus.NEEDS_DECISION.value),
            ).fetchall()
            return [dict(r) for r in rows]

    def count_operator_retries(self, chunk_id: str) -> int:
        """Count explicit operator-authorized retries recorded for `chunk_id`."""
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM operator_audit_log "
                "WHERE chunk_id = ? AND action = 'retry'",
                (chunk_id,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def operator_resolve_chunk(
        self,
        *,
        chunk_id: str,
        action: str,
        reason: str,
        remote_task_id: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly resolve an unresolved chunk with an audited DB transition."""
        if action not in ("retry", "abort", "reconcile-id"):
            raise ValueError(f"Unsupported operator action '{action}'.")
        clean_reason = reason.strip()
        if not clean_reason:
            raise ValueError("Operator resolution reason must be non-empty.")
        now = _utc_now()
        with self._connect(write=True) as conn:
            row = conn.execute(
                """
                SELECT c.*, j.status AS job_status, j.cancel_requested, j.engine_family
                FROM job_chunks c
                JOIN jobs j ON j.job_id = c.job_id
                WHERE c.chunk_id = ?
                """,
                (chunk_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown chunk_id: {chunk_id}")

            prev_status = str(row["status"])
            if prev_status not in (
                ChunkStatus.SUBMISSION_UNKNOWN.value,
                ChunkStatus.NEEDS_DECISION.value,
            ):
                raise ValueError(
                    f"Chunk '{chunk_id}' is in '{prev_status}', "
                    "not submission_unknown/needs_decision."
                )

            job_id = str(row["job_id"])
            job_status = str(row["job_status"])
            if job_status == JobStatus.VERIFYING.value:
                raise ValueError(f"Cannot resolve chunk while job '{job_id}' is verifying.")

            gen = int(row["current_generation"])
            assigned_remote_id = row["remote_task_id"]

            if action == "abort":
                new_status = ChunkStatus.FAILED_PERMANENT.value
            else:
                if row["cancel_requested"] or job_status in (
                    JobStatus.CANCEL_REQUESTED.value,
                    JobStatus.CANCELED.value,
                ):
                    raise ValueError(
                        f"Cannot {action} chunk of canceled or canceling job '{job_id}'."
                    )
                if action == "retry":
                    new_status = ChunkStatus.FAILED_RETRYABLE.value
                else:
                    if not remote_task_id or not remote_task_id.strip():
                        raise ValueError(
                            "action='reconcile-id' requires non-empty --remote-task-id."
                        )
                    assigned_remote_id = remote_task_id.strip()
                    new_status = ChunkStatus.RUNNING_REMOTE.value

            audit_detail = f"[operator:{action}] {clean_reason}"
            conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, remote_task_id = ?, error_detail = ?, updated_at = ?
                WHERE chunk_id = ?
                """,
                (new_status, assigned_remote_id, audit_detail, now, chunk_id),
            )
            cur_attempt = conn.execute(
                "SELECT attempt_id FROM chunk_attempts WHERE chunk_id = ? AND generation = ?",
                (chunk_id, gen),
            ).fetchone()
            if cur_attempt is not None:
                conn.execute(
                    """
                    UPDATE chunk_attempts
                    SET status = ?, remote_task_id = COALESCE(?, remote_task_id),
                        error_detail = ?, updated_at = ?
                    WHERE chunk_id = ? AND generation = ?
                    """,
                    (new_status, assigned_remote_id, audit_detail, now, chunk_id, gen),
                )
            elif action == "reconcile-id":
                latest_att = conn.execute(
                    """
                    SELECT provider_name, request_digest
                    FROM chunk_attempts WHERE chunk_id = ?
                    ORDER BY generation DESC LIMIT 1
                    """,
                    (chunk_id,),
                ).fetchone()
                prov_name = (
                    str(latest_att["provider_name"]) if latest_att else str(row["engine_family"])
                )
                req_digest = (
                    str(latest_att["request_digest"])
                    if latest_att
                    else "operator-reconciled"
                )
                conn.execute(
                    """
                    INSERT INTO chunk_attempts (
                        attempt_id, chunk_id, generation, provider_name, request_digest,
                        status, remote_task_id, error_detail, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"att-{uuid.uuid4().hex[:12]}",
                        chunk_id,
                        gen,
                        prov_name,
                        req_digest,
                        new_status,
                        assigned_remote_id,
                        audit_detail,
                        now,
                        now,
                    ),
                )
            else:
                latest_att = conn.execute(
                    """
                    SELECT attempt_id FROM chunk_attempts WHERE chunk_id = ?
                    ORDER BY generation DESC LIMIT 1
                    """,
                    (chunk_id,),
                ).fetchone()
                if latest_att is not None:
                    conn.execute(
                        """
                        UPDATE chunk_attempts
                        SET status = ?, remote_task_id = COALESCE(?, remote_task_id),
                            error_detail = ?, updated_at = ?
                        WHERE attempt_id = ?
                        """,
                        (
                            new_status,
                            assigned_remote_id,
                            audit_detail,
                            now,
                            latest_att["attempt_id"],
                        ),
                    )

            if action in ("retry", "reconcile-id") and job_status in (
                JobStatus.FAILED.value,
                JobStatus.PARTIAL.value,
            ):
                conn.execute(
                    "UPDATE jobs SET status = ?, updated_at = ? WHERE job_id = ?",
                    (JobStatus.RUNNING.value, now, job_id),
                )
            elif action == "abort" and job_status == JobStatus.RUNNING.value:
                sibling_rows = conn.execute(
                    "SELECT status FROM job_chunks WHERE job_id = ?", (job_id,)
                ).fetchall()
                unresolved_or_active = {
                    ChunkStatus.PENDING.value,
                    ChunkStatus.SUBMITTING.value,
                    ChunkStatus.RUNNING_REMOTE.value,
                    ChunkStatus.STAGING.value,
                    ChunkStatus.FAILED_RETRYABLE.value,
                    ChunkStatus.SUBMISSION_UNKNOWN.value,
                    ChunkStatus.NEEDS_DECISION.value,
                }
                statuses = [str(r["status"]) for r in sibling_rows]
                if not any(s in unresolved_or_active for s in statuses) and not any(
                    s == ChunkStatus.COMMITTED.value for s in statuses
                ):
                    conn.execute(
                        "UPDATE jobs SET status = ?, error_detail = ?, updated_at = ? "
                        "WHERE job_id = ?",
                        (
                            JobStatus.FAILED.value,
                            f"Aborted by operator: {clean_reason}",
                            now,
                            job_id,
                        ),
                    )

            audit_id = f"aud-{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO operator_audit_log (
                    audit_id, chunk_id, job_id, action, reason,
                    prev_status, new_status, remote_task_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    chunk_id,
                    job_id,
                    action,
                    clean_reason,
                    prev_status,
                    new_status,
                    assigned_remote_id,
                    now,
                ),
            )
            return {
                "audit_id": audit_id,
                "chunk_id": chunk_id,
                "job_id": job_id,
                "action": action,
                "prev_status": prev_status,
                "new_status": new_status,
                "remote_task_id": assigned_remote_id,
            }

    def list_operator_audit(
        self, *, chunk_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """List recent operator resolution audit records."""
        if limit < 1:
            raise ValueError("limit must be >= 1.")
        with self._connect(write=False) as conn:
            if chunk_id:
                rows = conn.execute(
                    "SELECT * FROM operator_audit_log "
                    "WHERE chunk_id = ? ORDER BY created_at DESC LIMIT ?",
                    (chunk_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM operator_audit_log ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def resolve_job(self, job_id: str, *, auth_scope: str) -> tuple[JobRecord | None, bool]:
        """Resolve `job_id` or its canonical target strictly inside `auth_scope`."""
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ? AND auth_scope = ?",
                (job_id, auth_scope),
            ).fetchone()
            if row is None:
                return None, False
            job = _row_to_job(row)
            if job.canonical_job_id is None:
                return job, False
            canon_row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ? AND auth_scope = ?",
                (job.canonical_job_id, auth_scope),
            ).fetchone()
            if canon_row is None:
                return None, True
            return _row_to_job(canon_row), True

    def get_job(self, job_id: str, *, auth_scope: str) -> JobRecord | None:
        """Fetch an exact job record strictly within the caller's `auth_scope`."""
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ? AND auth_scope = ?",
                (job_id, auth_scope),
            ).fetchone()
            return _row_to_job(row) if row is not None else None

    def get_job_internal(self, job_id: str) -> JobRecord | None:
        """Internal lookup by job_id for startup recovery within the single scheduler."""
        with self._connect(write=False) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return _row_to_job(row) if row is not None else None

    def get_recoverable_jobs(self) -> list[JobRecord]:
        """Return canonical active jobs that need startup reconciliation or recovery."""
        with self._connect(write=False) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE canonical_job_id IS NULL AND status IN ({ACTIVE_PLACEHOLDERS})
                ORDER BY created_at ASC
                """,
                (*ACTIVE_VALUES,),
            ).fetchall()
            return [_row_to_job(r) for r in rows]

    def get_chunks(self, job_id: str) -> list[ChunkRecord]:
        """List chunks for a job ordered by `chunk_index`."""
        with self._connect(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM job_chunks WHERE job_id = ? ORDER BY chunk_index ASC",
                (job_id,),
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def list_jobs(self, *, auth_scope: str, limit: int = 20) -> list[JobRecord]:
        """List recent jobs belonging to `auth_scope`."""
        with self._connect(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE auth_scope = ? ORDER BY created_at DESC LIMIT ?",
                (auth_scope, limit),
            ).fetchall()
            return [_row_to_job(r) for r in rows]

    def get_attempt(self, attempt_id: str) -> AttemptRecord | None:
        """Fetch a single attempt record by ID."""
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM chunk_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            return _row_to_attempt(row) if row is not None else None

    def get_attempts(self, chunk_id: str) -> list[AttemptRecord]:
        """List all attempts for a chunk ordered by generation."""
        with self._connect(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM chunk_attempts WHERE chunk_id = ? ORDER BY generation ASC",
                (chunk_id,),
            ).fetchall()
            return [_row_to_attempt(r) for r in rows]

    def get_reattachable_chunks(self) -> list[ChunkRecord]:
        """Return chunks currently in `running_remote` with an assigned `remote_task_id`."""
        with self._connect(write=False) as conn:
            rows = conn.execute(
                """
                SELECT * FROM job_chunks
                WHERE status = ? AND remote_task_id IS NOT NULL
                ORDER BY updated_at ASC
                """,
                (ChunkStatus.RUNNING_REMOTE.value,),
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def reconcile_on_startup(self) -> dict[str, int]:
        """Mark dangling `submitting` chunks as `submission_unknown` and summarize recovery work."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE status = ? AND remote_task_id IS NULL
                """,
                (
                    ChunkStatus.SUBMISSION_UNKNOWN.value,
                    "Process restarted before remote_task_id was recorded",
                    now,
                    ChunkStatus.SUBMITTING.value,
                ),
            )
            conn.execute(
                """
                UPDATE chunk_attempts
                SET status = ?, error_detail = ?, updated_at = ?
                WHERE status = ? AND remote_task_id IS NULL
                """,
                (
                    ChunkStatus.SUBMISSION_UNKNOWN.value,
                    "Process restarted before remote_task_id was recorded",
                    now,
                    ChunkStatus.SUBMITTING.value,
                ),
            )
            reattach_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM job_chunks
                WHERE status = ? AND remote_task_id IS NOT NULL
                """,
                (ChunkStatus.RUNNING_REMOTE.value,),
            ).fetchone()
            staging_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM job_chunks WHERE status = ?",
                (ChunkStatus.STAGING.value,),
            ).fetchone()
            rec_jobs_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt FROM jobs
                WHERE canonical_job_id IS NULL AND status IN ({ACTIVE_PLACEHOLDERS})
                """,
                (*ACTIVE_VALUES,),
            ).fetchone()
            return {
                "marked_unknown": int(cur.rowcount),
                "reattachable_remote": int(reattach_row["cnt"]) if reattach_row else 0,
                "staging_chunks": int(staging_row["cnt"]) if staging_row else 0,
                "recoverable_jobs": int(rec_jobs_row["cnt"]) if rec_jobs_row else 0,
            }
