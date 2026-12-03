"""Provider protocol, response dataclasses, and error semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class ProviderDefiniteError(RuntimeError):
    """Error where remote non-acceptance or explicit pre-queue failure is proven."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class ProviderSubmissionUnknownError(RuntimeError):
    """Error after sending submit payload where remote acceptance is unknown."""


@dataclass(frozen=True)
class ProbeResult:
    """Health, auth, egress, and capacity snapshot returned by a backend probe."""

    provider_name: str
    available: bool
    latency_ms: float
    queue_depth: int | None = None
    concurrency_slots: int = 1
    available_slots: int | None = None
    network_alive: bool = False
    authenticated: bool = False
    accepting_tasks: bool = False
    egress_class: str = "unclassified"
    detail: str | None = None


@dataclass(frozen=True)
class SubmitResult:
    """Confirmed remote acceptance containing a verified non-empty remote task ID."""

    remote_task_id: str
    raw_status: str = "pending"


@dataclass
class ChunkOutput:
    """Normalized OCR output extracted from a completed backend task."""

    markdown: str
    page_json: list[dict[str, Any]] | None = None
    images: dict[str, bytes] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class PollResult:
    """Status snapshot from polling an accepted remote task."""

    # "running" | "completed" | "remote_failed" | "remote_canceled"
    # | "observation_unavailable" | "local_deadline"
    state: str
    error_message: str | None = None
    output: ChunkOutput | None = None


@dataclass(frozen=True)
class CancelResult:
    """Auditable outcome of a remote cancellation attempt."""

    request_sent: bool
    upstream_confirmed: bool
    remote_terminal: bool = False
    detail: str | None = None


class OcrProvider(Protocol):
    """Asynchronous protocol implemented by every black-box OCR backend."""

    @property
    def name(self) -> str: ...

    @property
    def egress_class(self) -> str: ...

    @property
    def target_identity(self) -> str: ...

    async def probe(self) -> ProbeResult: ...

    async def submit_chunk(
        self,
        chunk_pdf_path: Path,
        *,
        backend: str | None = None,
        method: str | None = None,
    ) -> SubmitResult: ...

    async def poll_task(self, remote_task_id: str) -> PollResult: ...

    async def cancel_task(self, remote_task_id: str) -> CancelResult: ...

    async def aclose(self) -> None: ...
