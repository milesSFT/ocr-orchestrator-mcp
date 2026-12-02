"""Deterministic MockProvider with programmable fault and page-anomaly injection."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from ocr_orchestrator.providers.base import (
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
    # Map chunk filename or sequence index (0-based submit count) -> list of behaviors
    behaviors: dict[int, list[str]] = field(default_factory=dict)
    poll_delay_s: float = 0.01


class MockProvider:
    """In-memory OCR provider simulating normal OCR, blank pages, missing pages, and faults."""

    def __init__(
        self,
        provider_name: str = "mock",
        *,
        concurrency_slots: int = 4,
        script: MockFaultScript | None = None,
    ) -> None:
        self._name = provider_name
        self._slots = concurrency_slots
        self._script = script or MockFaultScript()
        self._submit_count = 0
        self._tasks: dict[str, tuple[ChunkOutput, float]] = {}
        self.canceled_task_ids: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    async def aclose(self) -> None:
        return None

    async def probe(self) -> ProbeResult:
        return ProbeResult(
            provider_name=self._name,
            available=self._script.healthy,
            latency_ms=1.0,
            queue_depth=len(self._tasks),
            concurrency_slots=self._slots,
            detail="healthy" if self._script.healthy else "mock unhealthy",
        )

    def _next_behavior(self, chunk_pdf_path: Path) -> str:
        idx = 0
        stem = chunk_pdf_path.stem
        if stem.startswith("chunk_") and "_" in stem[6:]:
            try:
                idx = int(stem.split("_", 2)[1])
            except ValueError:
                idx = 0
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
        behavior = self._next_behavior(chunk_pdf_path)
        if behavior == "submission_timeout":
            raise ProviderSubmissionUnknownError("Mock simulated read timeout after submit")
        if behavior == "retryable_5xx":
            raise ProviderDefiniteError("Mock simulated HTTP 503", retryable=True)
        if behavior == "permanent_error":
            raise ProviderDefiniteError("Mock simulated HTTP 400", retryable=False)

        page_count = len(PdfReader(str(chunk_pdf_path), strict=False).pages)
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
            line = f"Mock extracted text for {chunk_pdf_path.name} page {p0 + 1}"
            page_json.append(
                {"type": "text", "text": line, "bbox": [50, 50, 500, 120], "page_idx": p0}
            )
            md_lines.append(line)

        task_id = f"mock-{uuid.uuid4().hex[:10]}"
        output = ChunkOutput(markdown="\n\n".join(md_lines), page_json=page_json)
        ready_at = asyncio.get_running_loop().time() + self._script.poll_delay_s
        self._tasks[task_id] = (output, ready_at)
        return SubmitResult(remote_task_id=task_id, raw_status="pending")

    async def poll_task(self, remote_task_id: str) -> PollResult:
        if remote_task_id in self.canceled_task_ids:
            return PollResult(state="canceled")
        item = self._tasks.get(remote_task_id)
        if item is None:
            return PollResult(state="failed", error_message="Unknown mock task")
        output, ready_at = item
        if asyncio.get_running_loop().time() < ready_at:
            return PollResult(state="running")
        return PollResult(state="completed", output=output)

    async def cancel_task(self, remote_task_id: str) -> bool:
        self.canceled_task_ids.append(remote_task_id)
        return True
