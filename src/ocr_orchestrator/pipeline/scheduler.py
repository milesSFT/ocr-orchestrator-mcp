"""Single-scheduler async job orchestrator with bounded retries and recovery."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from ocr_orchestrator.config import (
    OrchestratorConfig,
    is_cloud_allowed,
    resolve_allowed_input_path,
)
from ocr_orchestrator.models import (
    ChunkRecord,
    ChunkStatus,
    JobRecord,
    JobStatus,
    compute_params_hash,
)
from ocr_orchestrator.pipeline.artifacts import assemble_job_outputs, stage_and_publish_chunk
from ocr_orchestrator.pipeline.pdf_utils import inspect_pdf, snapshot_and_hash, split_pdf_lossless
from ocr_orchestrator.providers.base import (
    OcrProvider,
    PollResult,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
)
from ocr_orchestrator.store.sqlite_jobs import SqliteJobStore

MAX_READ_LIMIT_BYTES = 131072
DEFAULT_READ_LIMIT_BYTES = 32768


def _backoff_seconds(base_s: float, max_s: float, attempt_num: int) -> float:
    raw = min(max_s, base_s * (2 ** max(0, attempt_num - 1)))
    return raw * (0.8 + 0.4 * random.random())


def _assemble_job_outputs_sync(
    artifact_root: Path,
    job_id: str,
    expected_pages: int,
    chunks: list[ChunkRecord],
) -> tuple[Path, Path, Path]:
    return assemble_job_outputs(
        artifact_root=artifact_root,
        job_id=job_id,
        expected_pages=expected_pages,
        chunks=chunks,
    )


class JobScheduler:
    """Single in-process async coordinator owning SQLite state and chunk execution."""

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        store: SqliteJobStore | None = None,
        providers: dict[str, OcrProvider] | None = None,
        use_process_pool: bool = True,
    ) -> None:
        self._cfg = config
        self._store = store or SqliteJobStore(config.storage.db_path)
        self._providers: dict[str, OcrProvider] = providers or {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._executor: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(max_workers=2) if use_process_pool else None
        )
        self._started = False

    def register_provider(self, provider: OcrProvider, *, concurrency_slots: int = 2) -> None:
        """Register or replace an OCR provider and its concurrency semaphore."""
        self._providers[provider.name] = provider
        self._semaphores[provider.name] = asyncio.Semaphore(max(1, concurrency_slots))

    async def startup(self) -> dict[str, int]:
        """Initialize SQLite schema, reconcile dangling submissions, and re-attach tasks."""
        self._store.init_schema()
        for name, prov_cfg in self._cfg.providers.items():
            if name in self._providers and name not in self._semaphores:
                self._semaphores[name] = asyncio.Semaphore(prov_cfg.concurrency_slots)
        for name in self._providers:
            self._semaphores.setdefault(name, asyncio.Semaphore(2))

        summary = self._store.reconcile_on_startup()
        self._started = True

        for chunk in self._store.get_reattachable_chunks():
            job = self._store.get_job_internal(chunk.job_id)
            if job is None or job.engine_family not in self._providers:
                continue
            key = f"reattach-{chunk.chunk_id}"
            task = asyncio.create_task(self._reattach_chunk(job, chunk))
            self._active_tasks[key] = task
            task.add_done_callback(lambda _, k=key: self._active_tasks.pop(k, None))

        return summary

    async def shutdown(self) -> None:
        """Cancel background orchestration tasks and close provider/executor resources."""
        tasks = list(self._active_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._active_tasks.clear()

        for prov in self._providers.values():
            await prov.aclose()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)

    async def _run_cpu(self, fn: Any, *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, fn, *args)

    def _select_provider(self, engine: str) -> OcrProvider:
        if engine != "auto":
            if engine not in self._providers:
                raise ValueError(f"Unknown or disabled engine '{engine}'.")
            return self._providers[engine]

        for name, prov in self._providers.items():
            cfg = self._cfg.providers.get(name)
            if cfg is None or cfg.enabled:
                return prov
        raise ValueError("No enabled OCR providers registered.")

    async def probe_backends(self) -> dict[str, Any]:
        """Concurrently probe all registered providers and report available slots."""
        if not self._providers:
            return {"backends": [], "default_engine": None}

        results = await asyncio.gather(*(p.probe() for p in self._providers.values()))
        backends = [
            {
                "provider": r.provider_name,
                "available": r.available,
                "latency_ms": r.latency_ms,
                "queue_depth": r.queue_depth,
                "concurrency_slots": r.concurrency_slots,
                "detail": r.detail,
            }
            for r in results
        ]
        default_engine = next((r.provider_name for r in results if r.available), None)
        return {"backends": backends, "default_engine": default_engine}

    async def inspect_document(self, raw_file_path: str) -> dict[str, Any]:
        """Validate path within import roots and return lightweight PDF inspection metadata."""
        resolved = resolve_allowed_input_path(raw_file_path, self._cfg.security)
        summary = await self._run_cpu(inspect_pdf, resolved)
        payload = summary.model_dump(mode="json")
        payload["cloud_allowed_by_policy"] = is_cloud_allowed(
            resolved, requested_allow_cloud=False, security=self._cfg.security
        )
        return payload

    async def submit_job(
        self,
        *,
        auth_scope: str,
        raw_file_path: str,
        engine: str = "auto",
        chunk_pages: int = 25,
        method: str = "auto",
        allow_cloud: bool = False,
    ) -> dict[str, Any]:
        """Accept an OCR job non-blockingly and launch background snapshot/split/OCR pipeline."""
        if chunk_pages < 1:
            raise ValueError("chunk_pages must be >= 1")
        resolved = resolve_allowed_input_path(raw_file_path, self._cfg.security)
        provider = self._select_provider(engine)
        effective_cloud = is_cloud_allowed(
            resolved, requested_allow_cloud=allow_cloud, security=self._cfg.security
        )
        params = {
            "engine": provider.name,
            "chunk_pages": chunk_pages,
            "method": method,
            "allow_cloud": effective_cloud,
        }
        params_hash = compute_params_hash(params)
        job, created = self._store.create_accepted_job(
            auth_scope=auth_scope,
            source_path=str(resolved),
            params_hash=params_hash,
            engine_family=provider.name,
            allow_cloud=effective_cloud,
        )

        if created:
            task = asyncio.create_task(
                self._run_job_pipeline(job.job_id, resolved, provider, chunk_pages, method)
            )
            self._active_tasks[job.job_id] = task
            task.add_done_callback(lambda _, jid=job.job_id: self._active_tasks.pop(jid, None))

        return {
            "job_id": job.job_id,
            "status": job.status.value,
            "deduplicated": not created,
            "engine": provider.name,
            "allow_cloud": effective_cloud,
            "source_path": str(resolved),
        }

    async def _run_job_pipeline(
        self,
        job_id: str,
        resolved_source: Path,
        provider: OcrProvider,
        chunk_pages: int,
        method: str,
    ) -> None:
        try:
            self._store.update_job_status(job_id, JobStatus.SNAPSHOTING)
            snapshot_path = self._cfg.storage.artifact_root / job_id / "input" / "source.pdf"
            source_sha256 = await self._run_cpu(snapshot_and_hash, resolved_source, snapshot_path)
            pdf_info = await self._run_cpu(inspect_pdf, snapshot_path)

            active_job, dup_job_id = self._store.finalize_job_snapshot(
                job_id=job_id,
                source_sha256=source_sha256,
                snapshot_path=str(snapshot_path),
                expected_pages=pdf_info.page_count,
            )
            if dup_job_id is not None:
                return

            chunks_dir = self._cfg.storage.artifact_root / job_id / "input" / "chunks"
            split_items = await self._run_cpu(
                split_pdf_lossless, snapshot_path, chunks_dir, chunk_pages
            )
            ranges = [(start, end) for _, start, end, _ in split_items]
            chunk_records = self._store.register_chunks(active_job.job_id, ranges)

            await asyncio.gather(
                *(
                    self._process_chunk(
                        active_job.job_id,
                        chunk_rec,
                        split_items[chunk_rec.chunk_index][3],
                        provider,
                        method,
                    )
                    for chunk_rec in chunk_records
                )
            )
            await self._finalize_job(active_job.job_id, pdf_info.page_count)
        except asyncio.CancelledError:
            self._store.update_job_status(job_id, JobStatus.CANCELED, error_detail="Job canceled")
            raise
        except Exception as exc:
            self._store.update_job_status(job_id, JobStatus.FAILED, error_detail=str(exc))

    async def _reattach_chunk(self, job: JobRecord, chunk: ChunkRecord) -> None:
        """Resume polling a remote task after restart without re-submitting."""
        provider = self._providers[job.engine_family]
        attempts = self._store.get_attempts(chunk.chunk_id)
        if not attempts or not chunk.remote_task_id:
            return
        latest = attempts[-1]
        poll_res = await self._poll_until_done(provider, chunk.remote_task_id)
        if poll_res.state == "completed" and poll_res.output is not None:
            pub_dir, art_sha = stage_and_publish_chunk(
                staging_root=self._cfg.storage.staging_root,
                artifact_root=self._cfg.storage.artifact_root,
                job_id=job.job_id,
                chunk=chunk,
                attempt_id=latest.attempt_id,
                generation=latest.generation,
                markdown=poll_res.output.markdown,
                page_json=poll_res.output.page_json,
                images=poll_res.output.images,
            )
            self._store.commit_chunk_result(
                attempt_id=latest.attempt_id,
                chunk_id=chunk.chunk_id,
                generation=latest.generation,
                artifact_path=str(pub_dir),
                artifact_sha256=art_sha,
            )
        else:
            self._store.mark_chunk_failed(
                attempt_id=latest.attempt_id,
                chunk_id=chunk.chunk_id,
                generation=latest.generation,
                permanent=True,
                reason=poll_res.error_message or f"Reattached task ended as {poll_res.state}",
            )
        if job.expected_pages:
            await self._finalize_job(job.job_id, job.expected_pages)

    async def _poll_until_done(self, provider: OcrProvider, remote_task_id: str) -> PollResult:
        prov_cfg = self._cfg.providers.get(provider.name)
        poll_interval = prov_cfg.poll_interval_s if prov_cfg else 0.05
        deadline_s = prov_cfg.deadline_s if prov_cfg else 600.0
        deadline = time.monotonic() + deadline_s

        while time.monotonic() < deadline:
            res = await provider.poll_task(remote_task_id)
            if res.state != "running":
                return res
            await asyncio.sleep(poll_interval)
        return PollResult(state="failed", error_message=f"Exceeded deadline {deadline_s}s")

    async def _process_chunk(
        self,
        job_id: str,
        chunk: ChunkRecord,
        chunk_pdf_path: Path,
        provider: OcrProvider,
        method: str,
    ) -> None:
        max_attempts = self._cfg.retry.max_attempts
        sem = self._semaphores.setdefault(provider.name, asyncio.Semaphore(2))
        req_digest = hashlib.sha256(chunk_pdf_path.read_bytes()).hexdigest()

        for attempt_idx in range(1, max_attempts + 1):
            attempt = self._store.begin_attempt(
                chunk_id=chunk.chunk_id,
                provider_name=provider.name,
                request_digest=req_digest,
            )
            try:
                async with sem:
                    sub = await provider.submit_chunk(chunk_pdf_path, method=method)
            except ProviderSubmissionUnknownError as exc:
                self._store.mark_submission_unknown(
                    attempt_id=attempt.attempt_id,
                    chunk_id=chunk.chunk_id,
                    generation=attempt.generation,
                    reason=str(exc),
                )
                return  # NEVER auto-retry submission_unknown
            except ProviderDefiniteError as exc:
                is_perm = (not exc.retryable) or (attempt_idx >= max_attempts)
                self._store.mark_chunk_failed(
                    attempt_id=attempt.attempt_id,
                    chunk_id=chunk.chunk_id,
                    generation=attempt.generation,
                    permanent=is_perm,
                    reason=str(exc),
                )
                if is_perm:
                    return
                await asyncio.sleep(
                    _backoff_seconds(
                        self._cfg.retry.base_backoff_s,
                        self._cfg.retry.max_backoff_s,
                        attempt_idx,
                    )
                )
                continue

            accepted = self._store.mark_remote_accepted(
                attempt_id=attempt.attempt_id,
                chunk_id=chunk.chunk_id,
                generation=attempt.generation,
                remote_task_id=sub.remote_task_id,
            )
            if not accepted:
                return

            poll_res = await self._poll_until_done(provider, sub.remote_task_id)
            if poll_res.state == "completed" and poll_res.output is not None:
                pub_dir, art_sha = stage_and_publish_chunk(
                    staging_root=self._cfg.storage.staging_root,
                    artifact_root=self._cfg.storage.artifact_root,
                    job_id=job_id,
                    chunk=chunk,
                    attempt_id=attempt.attempt_id,
                    generation=attempt.generation,
                    markdown=poll_res.output.markdown,
                    page_json=poll_res.output.page_json,
                    images=poll_res.output.images,
                )
                self._store.commit_chunk_result(
                    attempt_id=attempt.attempt_id,
                    chunk_id=chunk.chunk_id,
                    generation=attempt.generation,
                    artifact_path=str(pub_dir),
                    artifact_sha256=art_sha,
                )
                return

            if poll_res.state == "canceled":
                self._store.mark_chunk_canceled(chunk.chunk_id)
                return

            is_perm = attempt_idx >= max_attempts
            self._store.mark_chunk_failed(
                attempt_id=attempt.attempt_id,
                chunk_id=chunk.chunk_id,
                generation=attempt.generation,
                permanent=is_perm,
                reason=poll_res.error_message or f"Poll returned {poll_res.state}",
            )
            if is_perm:
                return
            await asyncio.sleep(
                _backoff_seconds(
                    self._cfg.retry.base_backoff_s,
                    self._cfg.retry.max_backoff_s,
                    attempt_idx,
                )
            )

    async def _finalize_job(self, job_id: str, expected_pages: int) -> None:
        chunks = self._store.get_chunks(job_id)
        if not chunks:
            self._store.update_job_status(job_id, JobStatus.FAILED, error_detail="No chunks found")
            return

        committed = [c for c in chunks if c.status == ChunkStatus.COMMITTED]
        unknown = [c for c in chunks if c.status == ChunkStatus.SUBMISSION_UNKNOWN]
        canceled = [c for c in chunks if c.status == ChunkStatus.CANCELED]

        if len(committed) == len(chunks):
            self._store.update_job_status(job_id, JobStatus.VERIFYING)
            raw_md, manifest_json, qa_json = await self._run_cpu(
                _assemble_job_outputs_sync,
                self._cfg.storage.artifact_root,
                job_id,
                expected_pages,
                chunks,
            )
            self._store.update_job_status(
                job_id,
                JobStatus.COMPLETED,
                result_dir=str(raw_md.parent),
                result_md_path=str(raw_md),
                page_manifest_path=str(manifest_json),
            )
            del qa_json
            return

        if committed:
            raw_md, manifest_json, _ = await self._run_cpu(
                _assemble_job_outputs_sync,
                self._cfg.storage.artifact_root,
                job_id,
                expected_pages,
                committed,
            )
            detail = (
                f"{len(committed)}/{len(chunks)} chunks committed; "
                f"{len(unknown)} submission_unknown"
            )
            self._store.update_job_status(
                job_id,
                JobStatus.PARTIAL,
                result_dir=str(raw_md.parent),
                result_md_path=str(raw_md),
                page_manifest_path=str(manifest_json),
                error_detail=detail,
            )
            return

        if len(canceled) == len(chunks):
            self._store.update_job_status(job_id, JobStatus.CANCELED, error_detail="Canceled")
            return

        detail = (
            f"0/{len(chunks)} chunks committed; {len(unknown)} submission_unknown"
            if unknown
            else f"0/{len(chunks)} chunks committed"
        )
        self._store.update_job_status(job_id, JobStatus.FAILED, error_detail=detail)

    def get_job_status(self, *, auth_scope: str, job_id: str) -> dict[str, Any]:
        """Return job status, chunk state counts, and structural QA summary."""
        job = self._store.get_job(job_id, auth_scope=auth_scope)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found in current auth_scope.")

        chunks = self._store.get_chunks(job_id)
        counts: dict[str, int] = {}
        for chunk in chunks:
            counts[chunk.status.value] = counts.get(chunk.status.value, 0) + 1

        qa_summary: dict[str, Any] | None = None
        if job.result_dir:
            qa_path = Path(job.result_dir) / "qa_summary.json"
            if qa_path.is_file():
                qa_summary = json.loads(qa_path.read_text(encoding="utf-8"))

        return {
            "job_id": job.job_id,
            "status": job.status.value,
            "engine_family": job.engine_family,
            "expected_pages": job.expected_pages,
            "total_chunks": len(chunks),
            "chunk_status_counts": counts,
            "submission_unknown_count": counts.get(ChunkStatus.SUBMISSION_UNKNOWN.value, 0),
            "result_md_path": job.result_md_path,
            "page_manifest_path": job.page_manifest_path,
            "error_detail": job.error_detail,
            "qa_summary": qa_summary,
        }

    def read_result(
        self,
        *,
        auth_scope: str,
        job_id: str,
        offset: int = 0,
        limit: int = DEFAULT_READ_LIMIT_BYTES,
    ) -> dict[str, Any]:
        """Read a bounded UTF-8 slice of the assembled Markdown artifact."""
        if offset < 0:
            raise ValueError("offset must be >= 0")
        capped_limit = max(1, min(limit, MAX_READ_LIMIT_BYTES))

        job = self._store.get_job(job_id, auth_scope=auth_scope)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found in current auth_scope.")
        if not job.result_md_path or not Path(job.result_md_path).is_file():
            raise FileNotFoundError(f"Result markdown is not available for job '{job_id}'.")

        raw_bytes = Path(job.result_md_path).read_bytes()
        total_bytes = len(raw_bytes)
        slice_bytes = raw_bytes[offset : offset + capped_limit]
        next_offset = min(total_bytes, offset + len(slice_bytes))

        manifest_summary: dict[str, Any] | None = None
        if job.page_manifest_path and Path(job.page_manifest_path).is_file():
            mdata = json.loads(Path(job.page_manifest_path).read_text(encoding="utf-8"))
            manifest_summary = {
                "expected_pages": mdata.get("expected_pages"),
                "recorded_pages": len(mdata.get("pages", [])),
            }

        return {
            "job_id": job.job_id,
            "status": job.status.value,
            "offset": offset,
            "next_offset": next_offset,
            "total_bytes": total_bytes,
            "eof": next_offset >= total_bytes,
            "content": slice_bytes.decode("utf-8", errors="replace"),
            "page_manifest_summary": manifest_summary,
        }

    async def cancel_job(self, *, auth_scope: str, job_id: str) -> dict[str, Any]:
        """Cancel local scheduling task and request remote cancellation for active chunks."""
        job = self._store.get_job(job_id, auth_scope=auth_scope)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found in current auth_scope.")

        task = self._active_tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()

        provider = self._providers.get(job.engine_family)
        remote_canceled = 0
        for chunk in self._store.get_chunks(job_id):
            if chunk.status == ChunkStatus.RUNNING_REMOTE and chunk.remote_task_id and provider:
                if await provider.cancel_task(chunk.remote_task_id):
                    remote_canceled += 1
            self._store.mark_chunk_canceled(chunk.chunk_id)

        self._store.update_job_status(job_id, JobStatus.CANCELED, error_detail="Canceled by caller")
        return {
            "job_id": job_id,
            "status": JobStatus.CANCELED.value,
            "remote_tasks_canceled": remote_canceled,
        }

    def list_jobs(self, *, auth_scope: str, limit: int = 20) -> dict[str, Any]:
        """List recent jobs visible inside `auth_scope`."""
        capped = max(1, min(limit, 100))
        items = self._store.list_jobs(auth_scope=auth_scope, limit=capped)
        return {
            "jobs": [
                {
                    "job_id": j.job_id,
                    "status": j.status.value,
                    "engine_family": j.engine_family,
                    "source_path": j.source_path,
                    "expected_pages": j.expected_pages,
                    "created_at": j.created_at,
                    "updated_at": j.updated_at,
                }
                for j in items
            ]
        }
