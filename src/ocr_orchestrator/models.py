"""Domain models, state enums, deterministic spec hashing, and MCP tool schemas."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class JobStatus(StrEnum):
    """Top-level asynchronous OCR job lifecycle states."""

    ACCEPTED = "accepted"
    SNAPSHOTING = "snapshotting"
    RUNNING = "running"
    VERIFYING = "verifying"
    CANCEL_REQUESTED = "cancel_requested"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELED = "canceled"


TERMINAL_JOB_STATUSES = frozenset(
    {JobStatus.COMPLETED, JobStatus.PARTIAL, JobStatus.FAILED, JobStatus.CANCELED}
)
ACTIVE_JOB_STATUSES = frozenset(
    {
        JobStatus.ACCEPTED,
        JobStatus.SNAPSHOTING,
        JobStatus.RUNNING,
        JobStatus.VERIFYING,
        JobStatus.CANCEL_REQUESTED,
    }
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
    canonical_job_id: str | None = None
    chunk_pages: int = Field(default=25, ge=1)
    method: str = "auto"
    backend: str | None = None
    provider_target: str | None = None
    cancel_requested: bool = False
    expected_pages: int | None = None
    snapshot_path: str | None = None
    result_dir: str | None = None
    result_md_path: str | None = None
    clean_md_path: str | None = None
    page_manifest_path: str | None = None
    qa_summary_path: str | None = None
    structural_passed: bool | None = None
    delivery_passed: bool | None = None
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
    chunk_input_path: str | None = None
    staged_path: str | None = None
    staged_sha256: str | None = None
    staged_publish_path: str | None = None
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    error_detail: str | None = None
    remote_cancel_state: str | None = None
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


class BudgetExceededError(RuntimeError):
    """Raised when a cloud OCR job would violate configured daily or per-job budgets."""


class BackendProbeItem(BaseModel):
    """Health, auth, circuit, and slot availability summary for one OCR backend."""

    provider: str
    available: bool
    network_alive: bool
    authenticated: bool
    accepting_tasks: bool
    egress_class: str
    circuit_state: str = "closed"
    cost_per_page_usd: float = 0.0
    latency_ms: float
    queue_depth: int | None = None
    concurrency_slots: int
    available_slots: int
    detail: str | None = None


class ProbeBackendsResponse(BaseModel):
    """Structured response for `ocr_probe_backends`."""

    backends: list[BackendProbeItem] = Field(default_factory=list)
    default_engine: str | None = None
    cloud_budget: dict[str, Any] | None = None


class InspectDocumentResponse(PdfInspectSummary):
    """Structured response for `ocr_inspect_document`."""

    cloud_allowed_by_policy: bool
    cloud_allowed_by_default: bool
    cloud_allowed_with_override: bool


class SubmitJobResponse(BaseModel):
    """Structured response for `ocr_submit_job`."""

    job_id: str
    status: str
    deduplicated: bool
    engine: str
    allow_cloud: bool
    source_path: str


class JobStatusResponse(BaseModel):
    """Structured response for `ocr_job_status`."""

    job_id: str
    canonical_job_id: str | None = None
    aliased: bool = False
    status: str
    engine_family: str
    expected_pages: int | None = None
    total_chunks: int
    chunk_status_counts: dict[str, int] = Field(default_factory=dict)
    submission_unknown_count: int = 0
    needs_decision_count: int = 0
    structural_passed: bool | None = None
    delivery_passed: bool | None = None
    result_md_path: str | None = None
    clean_md_path: str | None = None
    page_manifest_path: str | None = None
    error_detail: str | None = None
    qa_summary: dict[str, Any] | None = None


class ReadResultResponse(BaseModel):
    """Structured response for bounded UTF-8 `ocr_read_result` slicing."""

    job_id: str
    status: str
    served_variant: Literal["raw", "clean"] = "raw"
    offset: int
    next_offset: int
    total_bytes: int
    eof: bool
    content: str
    page_manifest_summary: dict[str, Any] | None = None


class RenderedQaPage(BaseModel):
    """Metadata and immutable path for one visually rendered snapshot page."""

    page_number: int
    png_path: str
    sha256: str
    width: int
    height: int
    effective_dpi: int
    size_bytes: int
    manifest_status: str
    char_count: int | None = None


class RenderQaPagesResponse(BaseModel):
    """Structured response for `ocr_render_qa_pages`."""

    job_id: str
    canonical_job_id: str | None = None
    requested_dpi: int
    auto_selected: bool
    pages: list[RenderedQaPage] = Field(default_factory=list)


class CancelJobResponse(BaseModel):
    """Structured response for fenced `ocr_cancel_job`."""

    job_id: str
    status: str
    canonical_job_id: str | None = None
    aliased_cancel: bool = False
    already_terminal: bool = False
    remote_tasks_canceled: int = 0
    remote_cancels_failed: int = 0
    chunk_status_counts: dict[str, int] = Field(default_factory=dict)


class JobListItem(BaseModel):
    """Compact summary entry returned by `ocr_list_jobs`."""

    job_id: str
    status: str
    canonical_job_id: str | None = None
    engine_family: str
    source_path: str
    expected_pages: int | None = None
    structural_passed: bool | None = None
    delivery_passed: bool | None = None
    created_at: str
    updated_at: str


class ListJobsResponse(BaseModel):
    """Structured response for `ocr_list_jobs`."""

    jobs: list[JobListItem] = Field(default_factory=list)


def compute_params_hash(params: dict[str, Any]) -> str:
    """Return deterministic SHA256 digest of normalized processing parameters."""
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
