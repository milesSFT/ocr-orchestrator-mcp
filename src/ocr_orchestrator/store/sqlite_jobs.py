"""SQLite WAL state store with short transactions and generation-fenced commits."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ocr_orchestrator.models import (
    AttemptRecord,
    ChunkRecord,
    ChunkStatus,
    JobRecord,
    JobStatus,
)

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
    expected_pages INTEGER,
    snapshot_path TEXT,
    result_dir TEXT,
    result_md_path TEXT,
    page_manifest_path TEXT,
    error_detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_dedup
    ON jobs (auth_scope, source_sha256, params_hash);

CREATE INDEX IF NOT EXISTS idx_jobs_pending_path
    ON jobs (auth_scope, source_path, params_hash);

CREATE TABLE IF NOT EXISTS job_chunks (
    chunk_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    status TEXT NOT NULL,
    current_generation INTEGER NOT NULL DEFAULT 0,
    remote_task_id TEXT,
    artifact_path TEXT,
    artifact_sha256 TEXT,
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
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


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
        expected_pages=row["expected_pages"] if "expected_pages" in keys else None,
        snapshot_path=row["snapshot_path"] if "snapshot_path" in keys else None,
        result_dir=row["result_dir"] if "result_dir" in keys else None,
        result_md_path=row["result_md_path"] if "result_md_path" in keys else None,
        page_manifest_path=row["page_manifest_path"] if "page_manifest_path" in keys else None,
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
    return ChunkRecord(
        chunk_id=row["chunk_id"],
        job_id=row["job_id"],
        chunk_index=row["chunk_index"],
        page_start=row["page_start"],
        page_end=row["page_end"],
        status=ChunkStatus(row["status"]),
        current_generation=row["current_generation"],
        remote_task_id=row["remote_task_id"],
        artifact_path=row["artifact_path"],
        artifact_sha256=row["artifact_sha256"],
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
        """Create tables and indexes idempotently, migrating missing job columns."""
        with self._connect(write=False) as conn:
            conn.executescript(SCHEMA_SQL)
            existing_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            migrations = {
                "expected_pages": "INTEGER",
                "snapshot_path": "TEXT",
                "result_dir": "TEXT",
                "result_md_path": "TEXT",
                "page_manifest_path": "TEXT",
                "error_detail": "TEXT",
            }
            for col, col_type in migrations.items():
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {col_type}")

    def create_accepted_job(
        self,
        *,
        auth_scope: str,
        source_path: str,
        params_hash: str,
        engine_family: str,
        allow_cloud: bool,
    ) -> tuple[JobRecord, bool]:
        """Create an `accepted` job immediately before background snapshotting."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            existing = conn.execute(
                """
                SELECT * FROM jobs
                WHERE auth_scope = ? AND source_path = ? AND params_hash = ?
                  AND status IN (?, ?)
                ORDER BY created_at DESC LIMIT 1
                """,
                (
                    auth_scope,
                    source_path,
                    params_hash,
                    JobStatus.ACCEPTED.value,
                    JobStatus.SNAPSHOTING.value,
                ),
            ).fetchone()
            if existing is not None:
                return _row_to_job(existing), False

            job_id = f"job-{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, auth_scope, source_path, source_sha256, params_hash,
                    engine_family, allow_cloud, status, created_at, updated_at
                ) VALUES (?, ?, ?, '', ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    auth_scope,
                    source_path,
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

    def finalize_job_snapshot(
        self,
        *,
        job_id: str,
        source_sha256: str,
        snapshot_path: str,
        expected_pages: int,
    ) -> tuple[JobRecord, str | None]:
        """Persist snapshot SHA256/pages and detect existing matching job in same auth_scope."""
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

            dup = conn.execute(
                f"""
                SELECT * FROM jobs
                WHERE auth_scope = ? AND source_sha256 = ? AND params_hash = ?
                  AND job_id != ? AND status IN ({placeholders})
                ORDER BY created_at DESC LIMIT 1
                """,
                (
                    job_row["auth_scope"],
                    source_sha256,
                    job_row["params_hash"],
                    job_id,
                    *reusable,
                ),
            ).fetchone()
            if dup is not None:
                conn.execute(
                    """
                    UPDATE jobs
                    SET source_sha256 = ?, status = ?, error_detail = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        source_sha256,
                        JobStatus.CANCELED.value,
                        f"Deduplicated into existing job {dup['job_id']}",
                        now,
                        job_id,
                    ),
                )
                return _row_to_job(dup), str(dup["job_id"])

            conn.execute(
                """
                UPDATE jobs
                SET source_sha256 = ?, snapshot_path = ?, expected_pages = ?,
                    status = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (
                    source_sha256,
                    snapshot_path,
                    expected_pages,
                    JobStatus.RUNNING.value,
                    now,
                    job_id,
                ),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            assert updated is not None
            return _row_to_job(updated), None

    def update_job_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        result_dir: str | None = None,
        result_md_path: str | None = None,
        page_manifest_path: str | None = None,
        error_detail: str | None = None,
    ) -> None:
        """Update job status and optional result paths."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    result_dir = COALESCE(?, result_dir),
                    result_md_path = COALESCE(?, result_md_path),
                    page_manifest_path = COALESCE(?, page_manifest_path),
                    error_detail = COALESCE(?, error_detail),
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status.value,
                    result_dir,
                    result_md_path,
                    page_manifest_path,
                    error_detail,
                    now,
                    job_id,
                ),
            )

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
        """Attach to an active/completed matching job in the same auth_scope, or create one."""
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
                WHERE auth_scope = ? AND source_sha256 = ? AND params_hash = ?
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

    def register_chunks(self, job_id: str, ranges: list[tuple[int, int]]) -> list[ChunkRecord]:
        """Register ordered `(page_start, page_end)` chunks for a job."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            for idx, (page_start, page_end) in enumerate(ranges):
                chunk_id = f"{job_id}-c{idx:04d}"
                conn.execute(
                    """
                    INSERT INTO job_chunks (
                        chunk_id, job_id, chunk_index, page_start, page_end,
                        status, current_generation, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        chunk_id,
                        job_id,
                        idx,
                        page_start,
                        page_end,
                        ChunkStatus.PENDING.value,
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
    ) -> AttemptRecord:
        """Persist a new attempt row and bump generation BEFORE sending a remote request."""
        now = _utc_now()
        attempt_id = f"att-{uuid.uuid4().hex[:12]}"
        with self._connect(write=True) as conn:
            row = conn.execute(
                "SELECT current_generation FROM job_chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown chunk_id: {chunk_id}")

            new_gen = int(row["current_generation"]) + 1
            conn.execute(
                """
                UPDATE job_chunks
                SET current_generation = ?, status = ?, remote_task_id = NULL, updated_at = ?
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
        """Record remote_task_id and transition to `running_remote` if generation matches."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, remote_task_id = ?, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ?
                """,
                (ChunkStatus.RUNNING_REMOTE.value, remote_task_id, now, chunk_id, generation),
            )
            if cur.rowcount == 0:
                conn.execute(
                    "UPDATE chunk_attempts SET status = ?, updated_at = ? WHERE attempt_id = ?",
                    (ChunkStatus.DISCARDED_STALE.value, now, attempt_id),
                )
                return False

            conn.execute(
                """
                UPDATE chunk_attempts
                SET status = ?, remote_task_id = ?, updated_at = ?
                WHERE attempt_id = ?
                """,
                (ChunkStatus.RUNNING_REMOTE.value, remote_task_id, now, attempt_id),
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
        """Transition chunk to `submission_unknown` without triggering automatic retry."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ?
                """,
                (ChunkStatus.SUBMISSION_UNKNOWN.value, now, chunk_id, generation),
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

    def commit_chunk_result(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        artifact_path: str,
        artifact_sha256: str,
    ) -> bool:
        """Atomically commit staged artifact only if `generation` is still current."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, artifact_path = ?, artifact_sha256 = ?, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ?
                """,
                (
                    ChunkStatus.COMMITTED.value,
                    artifact_path,
                    artifact_sha256,
                    now,
                    chunk_id,
                    generation,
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

    def get_job(self, job_id: str, *, auth_scope: str) -> JobRecord | None:
        """Fetch a job record strictly within the caller's `auth_scope`."""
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

    def mark_chunk_failed(
        self,
        *,
        attempt_id: str,
        chunk_id: str,
        generation: int,
        permanent: bool,
        reason: str,
    ) -> bool:
        """Mark attempt and chunk as retryable or permanently failed when generation matches."""
        target = ChunkStatus.FAILED_PERMANENT if permanent else ChunkStatus.FAILED_RETRYABLE
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, updated_at = ?
                WHERE chunk_id = ? AND current_generation = ?
                """,
                (target.value, now, chunk_id, generation),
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

    def mark_chunk_canceled(self, chunk_id: str) -> None:
        """Mark a non-committed chunk as canceled."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, updated_at = ?
                WHERE chunk_id = ? AND status != ?
                """,
                (ChunkStatus.CANCELED.value, now, chunk_id, ChunkStatus.COMMITTED.value),
            )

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
        """Mark dangling `submitting` chunks as `submission_unknown` (never auto-retry)."""
        now = _utc_now()
        with self._connect(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE job_chunks
                SET status = ?, updated_at = ?
                WHERE status = ? AND remote_task_id IS NULL
                """,
                (
                    ChunkStatus.SUBMISSION_UNKNOWN.value,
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
            return {
                "marked_unknown": int(cur.rowcount),
                "reattachable_remote": int(reattach_row["cnt"]) if reattach_row else 0,
            }
