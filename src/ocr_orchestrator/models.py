"""Domain models, state enums, and deterministic spec hashing."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class JobStatus(StrEnum):
    """Top-level asynchronous OCR job lifecycle states."""

    ACCEPTED = "accepted"
    SNAPSHOTING = "snapshotting"
    RUNNING = "running"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELED = "canceled"


TERMINAL_JOB_STATUSES = frozenset(
    {JobStatus.COMPLETED, JobStatus.PARTIAL, JobStatus.FAILED, JobStatus.CANCELED}
)
ACTIVE_JOB_STATUSES = frozenset(
    {JobStatus.ACCEPTED, JobStatus.SNAPSHOTING, JobStatus.RUNNING, JobStatus.VERIFYING}
)


class ChunkStatus(StrEnum):
    """Chunk execution states supporting explicit failure vs `submission_unknown`."""

    PENDING = "pending"
    SUBMITTING = "submitting"
    RUNNING_REMOTE = "running_remote"
    SUBMISSION_UNKNOWN = "submission_unknown"
    NEEDS_DECISION = "needs_decision"
    STAGING = "staging"
    COMMITTED = "committed"
    DISCARDED_STALE = "discarded_stale"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_PERMANENT = "failed_permanent"
    CANCELED = "canceled"


class PageStatus(StrEnum):
    """Structural page integrity verdict independent of content quality."""

    OK = "ok"
    BLANK_PAGE = "blank_page"
    MISSING = "missing"
    UNVERIFIED = "unverified"


class PageRecord(BaseModel):
    """Traceable per-page record mapping global page index to backend output."""

    global_page_index: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    local_page_index: int = Field(ge=1)
    backend_page_id: str | None = None
    status: PageStatus
    char_count: int = Field(default=0, ge=0)
    artifact_ref: str | None = None


class PageManifest(BaseModel):
    """Structural page-coverage manifest produced before Markdown merging."""

    job_id: str
    expected_pages: int = Field(ge=1)
    pages: list[PageRecord] = Field(default_factory=list)

    def summary_counts(self) -> dict[str, int]:
        """Count pages by structural status."""
        counts = {status.value: 0 for status in PageStatus}
        for page in self.pages:
            counts[page.status.value] += 1
        return counts


class PdfInspectSummary(BaseModel):
    """Lightweight pre-flight PDF inspection result without full-file hashing."""

    file_path: str
    size_bytes: int = Field(ge=0)
    page_count: int = Field(ge=1)
    is_encrypted: bool = False
    producer: str | None = None
    sample_chars_first_pages: int = Field(default=0, ge=0)
    recommended_tier: str
    warnings: list[str] = Field(default_factory=list)


class JobRecord(BaseModel):
    """Persisted OCR job record scoped to an `auth_scope`."""

    job_id: str
    auth_scope: str
    source_path: str
    source_sha256: str
    params_hash: str
    engine_family: str
    allow_cloud: bool
    status: JobStatus
    expected_pages: int | None = None
    snapshot_path: str | None = None
    result_dir: str | None = None
    result_md_path: str | None = None
    page_manifest_path: str | None = None
    error_detail: str | None = None
    created_at: str
    updated_at: str


class ChunkRecord(BaseModel):
    """Persisted chunk state with generation fence and committed artifact metadata."""

    chunk_id: str
    job_id: str
    chunk_index: int = Field(ge=0)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    status: ChunkStatus
    current_generation: int = Field(ge=0)
    remote_task_id: str | None = None
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    updated_at: str


class AttemptRecord(BaseModel):
    """Single execution attempt bound to a monotonic chunk `generation`."""

    attempt_id: str
    chunk_id: str
    generation: int = Field(ge=1)
    provider_name: str
    request_digest: str
    status: ChunkStatus
    remote_task_id: str | None = None
    error_detail: str | None = None
    created_at: str
    updated_at: str


def compute_params_hash(params: dict[str, Any]) -> str:
    """Return deterministic SHA256 digest of normalized processing parameters."""
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
