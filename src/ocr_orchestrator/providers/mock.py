"""Deterministic MockProvider with programmable fault, barrier, and page-anomaly injection."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from ocr_orchestrator.providers.base import (
    CancelResult,
    ChunkOutput,
    PollResult,
    ProbeResult,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
    SubmitResult,
)


@dataclass
class MockFaultScript:
    """Per-submit fault choreography for deterministic unit and integration tests."""

    healthy: bool = True
    authenticated: bool = True
    behaviors: dict[int, list[str]] = field(default_factory=dict)
    poll_delay_s: float = 0.01
    on_poll_entered: asyncio.Event | None = None
    poll_release_event: asyncio.Event | None = None


class MockProvider:
    """In-memory OCR provider simulating normal OCR, blank/missing pages, and faults."""

    def __init__(
        self,
        provider_name: str = "mock",
        *,
        concurrency_slots: int = 4,
        egress_class: str = "local",
        script: MockFaultScript | None = None,
    ) -> None:
        self._name = provider_name
        self._slots = concurrency_slots
        self._egress_class = egress_class
        self._script = script or MockFaultScript()
        self.submit_calls = 0
        self.remote_accepted_count = 0
        self._tasks: dict[str, tuple[ChunkOutput, float, str]] = {}
        self.canceled_task_ids: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def egress_class(self) -> str:
        return self._egress_class

    @property
    def target_identity(self) -> str:
        return f"mock:{self._name}"

    async def aclose(self) -> None:
        return None

    async def probe(self) -> ProbeResult:
        accepting = self._script.healthy and self._script.authenticated
        return ProbeResult(
            provider_name=self._name,
            available=accepting,
            latency_ms=1.0,
            queue_depth=len(self._tasks),
            concurrency_slots=self._slots,
            network_alive=self._script.healthy,
            authenticated=self._script.authenticated,
            accepting_tasks=accepting,
            egress_class=self._egress_class,
            detail="healthy" if accepting else "mock unavailable",
        )

    def _chunk_index_from_path(self, chunk_pdf_path: Path) -> int:
        stem = chunk_pdf_path.stem
        if stem.startswith("chunk_") and "_" in stem[6:]:
            try:
                return int(stem.split("_", 2)[1])
            except ValueError:
                return 0
        return 0

    def _next_behavior(self, chunk_pdf_path: Path) -> str:
        idx = self._chunk_index_from_path(chunk_pdf_path)
        queue = self._script.behaviors.get(idx)
        if queue:
            return queue.pop(0)
        return "ok"

    async def submit_chunk(
        self,
        chunk_pdf_path: Path,
        *,
        backend: str | None = None,
        method: str | None = None,
    ) -> SubmitResult:
        del backend, method
        self.submit_calls += 1
        behavior = self._next_behavior(chunk_pdf_path)
        if behavior == "pre_send_connect_error" or behavior == "retryable_connect":
            raise ProviderDefiniteError("Mock simulated pre-send connect failure", retryable=True)
        if behavior in ("submission_timeout", "ambiguous_5xx", "retryable_5xx"):
            if behavior in ("ambiguous_5xx", "submission_timeout"):
                self.remote_accepted_count += 1
            raise ProviderSubmissionUnknownError(
                f"Mock simulated ambiguous post-send outcome ({behavior})"
            )
        if behavior == "permanent_error":
            raise ProviderDefiniteError("Mock simulated HTTP 400", retryable=False)

        self.remote_accepted_count += 1
        with chunk_pdf_path.open("rb") as fh:
            page_count = len(PdfReader(fh, strict=False).pages)
        page_json: list[dict[str, Any]] = []
        md_lines: list[str] = []
        for p0 in range(page_count):
            if behavior == "missing_page" and p0 == page_count - 1:
                continue
            if behavior == "blank_page" and p0 == page_count - 1:
                page_json.append(
                    {"type": "text", "text": "", "bbox": [0, 0, 1000, 1000], "page_idx": p0}
                )
                continue
            if behavior == "malformed_blocks" and p0 == page_count - 1:
                page_json.append({"type": "unknown_blob", "foo": "bar", "page_idx": p0})
                continue
            line = f"Mock extracted text for {chunk_pdf_path.name} page {p0 + 1}"
            page_json.append(
                {"type": "text", "text": line, "bbox": [50, 50, 500, 120], "page_idx": p0}
            )
            md_lines.append(line)

        task_id = f"mock-{uuid.uuid4().hex[:10]}"
        output = ChunkOutput(markdown="\n\n".join(md_lines), page_json=page_json)
        ready_at = asyncio.get_running_loop().time() + self._script.poll_delay_s
        self._tasks[task_id] = (output, ready_at, behavior)
        return SubmitResult(remote_task_id=task_id, raw_status="pending")

    async def poll_task(self, remote_task_id: str) -> PollResult:
        if self._script.on_poll_entered is not None:
            self._script.on_poll_entered.set()
        if self._script.poll_release_event is not None:
            await self._script.poll_release_event.wait()

        if remote_task_id in self.canceled_task_ids:
            return PollResult(state="remote_canceled", error_message="Canceled on mock")
        item = self._tasks.get(remote_task_id)
        if item is None:
            return PollResult(
                state="observation_unavailable", error_message="Unknown mock task"
            )
        output, ready_at, behavior = item
        if behavior == "poll_observation_error":
            return PollResult(
                state="observation_unavailable", error_message="Mock poll HTTP 503"
            )
        if behavior == "poll_never_finishes":
            return PollResult(state="running")
        if asyncio.get_running_loop().time() < ready_at:
            return PollResult(state="running")
        if behavior == "poll_remote_failed":
            return PollResult(state="remote_failed", error_message="Mock remote task failed")
        return PollResult(state="completed", output=output)

    async def cancel_task(self, remote_task_id: str) -> CancelResult:
        item = self._tasks.get(remote_task_id)
        if item is not None and item[2] == "cancel_fails":
            return CancelResult(
                request_sent=True,
                upstream_confirmed=False,
                detail="Mock remote refused cancel",
            )
        self.canceled_task_ids.append(remote_task_id)
        return CancelResult(request_sent=True, upstream_confirmed=True, remote_terminal=True)
