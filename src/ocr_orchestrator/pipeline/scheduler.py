"""Single-scheduler async job coordinator with strict state guards and recovery."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO, Literal

from ocr_orchestrator.config import (
    FILE_ATTRIBUTE_REPARSE_POINT,
    OrchestratorConfig,
    PathAccessDeniedError,
    PostprocessConfig,
    is_cloud_allowed,
    open_allowed_input_file,
)
from ocr_orchestrator.models import (
    TERMINAL_JOB_STATUSES,
    AttemptRecord,
    BudgetExceededError,
    ChunkRecord,
    ChunkStatus,
    JobRecord,
    JobStatus,
    compute_params_hash,
)
from ocr_orchestrator.pipeline.artifacts import (
    assemble_job_outputs,
    chunk_publish_dir,
    cleanup_unreferenced_artifacts,
    publish_staged_chunk,
    stage_chunk_artifact,
    verify_chunk_artifact,
)
from ocr_orchestrator.pipeline.pdf_utils import (
    inspect_pdf,
    inspect_pdf_stream,
    sha256_file_stream,
    snapshot_open_file_and_hash,
    split_pdf_lossless,
)
from ocr_orchestrator.pipeline.qa_render import (
    render_pdf_pages_to_png,
    select_qa_pages_from_manifest,
)
from ocr_orchestrator.pipeline.routing import CircuitBreaker
from ocr_orchestrator.providers.base import (
    OcrProvider,
    PollResult,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
)
from ocr_orchestrator.store.sqlite_jobs import SqliteJobStore

MAX_READ_LIMIT_BYTES = 131072
DEFAULT_READ_LIMIT_BYTES = 32768
MIN_UTF8_READ_LIMIT_BYTES = 4

ACTIVE_CHUNK_STATES = frozenset(
    {
        ChunkStatus.PENDING,
        ChunkStatus.SUBMITTING,
        ChunkStatus.RUNNING_REMOTE,
        ChunkStatus.STAGING,
        ChunkStatus.FAILED_RETRYABLE,
    }
)


def _backoff_seconds(base_s: float, max_s: float, attempt_num: int) -> float:
    raw = min(max_s, base_s * (2 ** max(0, attempt_num - 1)))
    return raw * (0.8 + 0.4 * random.random())


def _trim_incomplete_utf8_tail(data: bytes) -> bytes:
    """Trim up to 3 trailing bytes if a slice ends mid-codepoint."""
    if not data:
        return data
    n = len(data)
    check_start = max(0, n - 4)
    start_idx = n - 1
    while start_idx >= check_start and (data[start_idx] & 0xC0) == 0x80:
        start_idx -= 1
    if start_idx < check_start:
        return data
    lead = data[start_idx]
    if lead < 0x80:
        expected_len = 1
    elif (lead & 0xE0) == 0xC0:
        expected_len = 2
    elif (lead & 0xF0) == 0xE0:
        expected_len = 3
    elif (lead & 0xF8) == 0xF0:
        expected_len = 4
    else:
        return data
    if n - start_idx < expected_len:
        return data[:start_idx]
    return data


def _inspect_pdf_sync(path: Path, max_pages: int) -> Any:
    return inspect_pdf(path, max_pages=max_pages)


def _assemble_job_outputs_sync(
    artifact_root: Path,
    job_id: str,
    expected_pages: int,
    chunks: list[ChunkRecord],
    postprocess_config: PostprocessConfig,
) -> tuple[Path, Path, Path]:
    return assemble_job_outputs(
        artifact_root=artifact_root,
        job_id=job_id,
        expected_pages=expected_pages,
        chunks=chunks,
        postprocess_config=postprocess_config,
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
        self._upload_sems: dict[str, asyncio.Semaphore] = {}
        self._inflight_sems: dict[str, asyncio.Semaphore] = {}
        self._breakers: dict[str, CircuitBreaker] = {}
        self._job_tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._use_process_pool = use_process_pool
        self._executor: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(max_workers=2) if use_process_pool else None
        )
        self._db_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="ocr-db"
        )
        self._render_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ocr-qa-render"
        )
        self._lock_fh: BinaryIO | None = None
        self._started = False
        self._shutting_down = False
        self._last_startup_summary: dict[str, int] = {}

    def _ensure_provider_semaphores(self, name: str, *, upload_slots: int | None = None) -> None:
        prov_cfg = self._cfg.providers.get(name)
        up = max(1, upload_slots or (prov_cfg.concurrency_slots if prov_cfg else 2))
        inflight = max(
            1,
            (prov_cfg.max_remote_inflight if prov_cfg and prov_cfg.max_remote_inflight else up),
        )
        self._upload_sems.setdefault(name, asyncio.Semaphore(up))
        self._inflight_sems.setdefault(name, asyncio.Semaphore(inflight))
        if name not in self._breakers:
            thresh = prov_cfg.circuit_failure_threshold if prov_cfg else 3
            cooldown = prov_cfg.circuit_cooldown_s if prov_cfg else 60.0
            self._breakers[name] = CircuitBreaker(failure_threshold=thresh, cooldown_s=cooldown)

    def get_circuit_breaker(self, name: str) -> CircuitBreaker:
        """Return or initialize the circuit breaker for `name`."""
        self._ensure_provider_semaphores(name)
        return self._breakers[name]

    def register_provider(self, provider: OcrProvider, *, concurrency_slots: int = 2) -> None:
        """Register or replace an OCR provider and its upload/in-flight semaphores."""
        self._providers[provider.name] = provider
        self._upload_sems[provider.name] = asyncio.Semaphore(max(1, concurrency_slots))
        prov_cfg = self._cfg.providers.get(provider.name)
        inflight = max(
            1,
            (
                prov_cfg.max_remote_inflight
                if prov_cfg and prov_cfg.max_remote_inflight
                else concurrency_slots
            ),
        )
        self._inflight_sems[provider.name] = asyncio.Semaphore(inflight)
        thresh = prov_cfg.circuit_failure_threshold if prov_cfg else 3
        cooldown = prov_cfg.circuit_cooldown_s if prov_cfg else 60.0
        self._breakers[provider.name] = CircuitBreaker(
            failure_threshold=thresh, cooldown_s=cooldown
        )

    async def _db(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._db_executor, lambda: fn(*args, **kwargs))

    async def _run_cpu(self, fn: Any, *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, fn, *args)

    def _acquire_instance_lock(self) -> None:
        if self._lock_fh is not None:
            return
        lock_path = self._cfg.storage.db_path.with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = lock_path.open("a+b")
        try:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise RuntimeError(
                f"Another ocr-orchestrator instance holds lock '{lock_path}'."
            ) from exc
        self._lock_fh = fh

    def _release_instance_lock(self) -> None:
        fh = self._lock_fh
        if fh is None:
            return
        self._lock_fh = None
        try:
            fh.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            fh.close()

    async def startup(self) -> dict[str, int]:
        """Acquire instance lock, reconcile DB, and launch per-job recovery coordinators."""
        if self._started:
            return dict(self._last_startup_summary)

        self._shutting_down = False
        self._acquire_instance_lock()
        if self._use_process_pool and self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=2)
        await self._db(self._store.init_schema)
        for name in self._providers:
            self._ensure_provider_semaphores(name)

        summary = await self._db(self._store.reconcile_on_startup)
        self._started = True
        self._last_startup_summary = dict(summary)

        recoverable_jobs = await self._db(self._store.get_recoverable_jobs)
        for job in recoverable_jobs:
            if job.status in (JobStatus.ACCEPTED, JobStatus.SNAPSHOTING):
                await self._settle_cloud_budget_if_needed(job, [])
                await self._db(
                    self._store.update_job_status,
                    job.job_id,
                    JobStatus.FAILED,
                    error_detail="Process restarted before input snapshot completed",
                )
                continue
            if job.status == JobStatus.CANCEL_REQUESTED:
                self._launch_job_task(job.job_id, self._recover_cancel_job(job))
                continue
            self._launch_job_task(job.job_id, self._recover_job_coordinator(job))

        return summary

    def _launch_job_task(self, job_id: str, coro: Any) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self._job_tasks[job_id] = task
        task.add_done_callback(
            lambda t, jid=job_id: self._job_tasks.pop(jid, None)
            if self._job_tasks.get(jid) is t
            else None
        )
        return task

    async def shutdown(self) -> None:
        """Gracefully stop local scheduling and await writers before releasing locks."""
        self._shutting_down = True
        tasks = list(self._job_tasks.values()) + list(self._cancel_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._job_tasks.clear()
        self._cancel_tasks.clear()

        for prov in self._providers.values():
            await prov.aclose()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._render_executor.shutdown(wait=True, cancel_futures=False)
        self._db_executor.shutdown(wait=True, cancel_futures=False)
        self._release_instance_lock()
        self._started = False

    def _check_provider_egress(self, provider: OcrProvider, *, allow_cloud: bool) -> None:
        egress = getattr(provider, "egress_class", "unclassified")
        if egress == "unclassified":
            raise PathAccessDeniedError(
                f"Provider '{provider.name}' has unclassified egress_class; refusing upload."
            )
        if egress == "cloud" and not allow_cloud:
            raise PathAccessDeniedError(
                f"Cloud egress disallowed by server/job policy for provider '{provider.name}'."
            )
        if egress not in ("local", "cloud"):
            raise PathAccessDeniedError(f"Invalid egress_class '{egress}' on '{provider.name}'.")

    def _select_provider(self, engine: str, *, allow_cloud: bool) -> OcrProvider:
        if engine != "auto":
            prov = self._providers.get(engine)
            if prov is None:
                raise ValueError(f"Unknown or disabled engine '{engine}'.")
            cfg = self._cfg.providers.get(engine)
            if cfg is not None and not cfg.enabled:
                raise ValueError(f"Engine '{engine}' is disabled.")
            self._check_provider_egress(prov, allow_cloud=allow_cloud)
            if not self.get_circuit_breaker(engine).allow_request():
                raise RuntimeError(f"Circuit breaker is open for provider '{engine}'.")
            return prov

        # Pass 1: local-first routing across healthy/closed/half_open local providers
        for name, prov in self._providers.items():
            cfg = self._cfg.providers.get(name)
            if cfg is not None and not cfg.enabled:
                continue
            if getattr(prov, "egress_class", "unclassified") == "local":
                if self.get_circuit_breaker(name).allow_request():
                    return prov

        # Pass 2: authorized cloud failover ONLY when allow_cloud=True and local is unavailable
        if allow_cloud:
            for name, prov in self._providers.items():
                cfg = self._cfg.providers.get(name)
                if cfg is not None and not cfg.enabled:
                    continue
                if getattr(prov, "egress_class", "unclassified") == "cloud":
                    if self.get_circuit_breaker(name).allow_request():
                        return prov

        msg = (
            "No eligible OCR provider available (all enabled local and cloud providers "
            "unavailable or circuit-open)."
            if allow_cloud
            else (
                "No eligible OCR provider available "
                "(local unavailable/tripped and cloud disallowed)."
            )
        )
        raise PathAccessDeniedError(msg)

    async def probe_backends(self) -> dict[str, Any]:
        """Concurrently probe providers and report live slots, circuit state & cloud budget."""
        usage = await self._db(self._store.get_daily_cloud_usage)
        cloud_budget = {
            **usage,
            "daily_page_limit": self._cfg.budget.daily_cloud_page_limit,
            "daily_cost_usd_limit": self._cfg.budget.daily_cloud_cost_usd_limit,
            "per_job_page_limit": self._cfg.budget.per_job_cloud_page_limit,
            "per_job_cost_usd_limit": self._cfg.budget.per_job_cloud_cost_usd_limit,
        }
        if not self._providers:
            return {"backends": [], "default_engine": None, "cloud_budget": cloud_budget}

        results = await asyncio.gather(*(p.probe() for p in self._providers.values()))
        backends = []
        for r in results:
            sem = self._inflight_sems.get(r.provider_name)
            prov_cfg = self._cfg.providers.get(r.provider_name)
            max_inflight = (
                prov_cfg.max_remote_inflight
                if prov_cfg and prov_cfg.max_remote_inflight
                else r.concurrency_slots
            )
            outstanding = await self._db(
                self._store.count_outstanding_remote_chunks, r.provider_name
            )
            sem_slots = sem._value if sem is not None else r.concurrency_slots
            avail_slots = max(0, min(sem_slots, max_inflight - outstanding))
            breaker_state = self.get_circuit_breaker(r.provider_name).state
            cost_pp = prov_cfg.cost_per_page_usd if prov_cfg else 0.0
            backends.append(
                {
                    "provider": r.provider_name,
                    "available": r.available and breaker_state != "open",
                    "network_alive": r.network_alive,
                    "authenticated": r.authenticated,
                    "accepting_tasks": r.accepting_tasks,
                    "egress_class": r.egress_class,
                    "circuit_state": breaker_state,
                    "cost_per_page_usd": cost_pp,
                    "latency_ms": r.latency_ms,
                    "queue_depth": r.queue_depth,
                    "concurrency_slots": r.concurrency_slots,
                    "available_slots": avail_slots,
                    "detail": r.detail,
                }
            )
        default_engine = next(
            (b["provider"] for b in backends if b["available"] and b["egress_class"] == "local"),
            None,
        ) or next((b["provider"] for b in backends if b["available"]), None)
        return {
            "backends": backends,
            "default_engine": default_engine,
            "cloud_budget": cloud_budget,
        }

    async def inspect_document(self, raw_file_path: str) -> dict[str, Any]:
        """Verify open handle within import roots and inspect PDF from that exact handle."""
        resolved, fh = await asyncio.to_thread(
            open_allowed_input_file, raw_file_path, self._cfg.security
        )
        try:
            size_bytes = os.fstat(fh.fileno()).st_size
            summary = await asyncio.to_thread(
                inspect_pdf_stream,
                fh,
                display_path=str(resolved),
                size_bytes=size_bytes,
                max_pages=self._cfg.security.max_pages_per_job,
            )
        finally:
            fh.close()
        payload = summary.model_dump(mode="json")
        by_default = is_cloud_allowed(
            resolved, requested_allow_cloud=None, security=self._cfg.security
        )
        with_override = is_cloud_allowed(
            resolved, requested_allow_cloud=True, security=self._cfg.security
        )
        payload["cloud_allowed_by_policy"] = by_default
        payload["cloud_allowed_by_default"] = by_default
        payload["cloud_allowed_with_override"] = with_override
        return payload

    async def submit_job(
        self,
        *,
        auth_scope: str,
        raw_file_path: str,
        engine: str = "auto",
        chunk_pages: int = 25,
        method: str = "auto",
        allow_cloud: bool | None = None,
    ) -> dict[str, Any]:
        """Accept an OCR job using handle-bound snapshot and launch one coordinator task."""
        if chunk_pages < 1 or chunk_pages > self._cfg.security.max_chunk_pages:
            raise ValueError(
                f"chunk_pages must be within [1, {self._cfg.security.max_chunk_pages}]."
            )

        resolved, open_fh = await asyncio.to_thread(
            open_allowed_input_file, raw_file_path, self._cfg.security
        )
        selected_provider: OcrProvider | None = None
        try:
            effective_cloud = is_cloud_allowed(
                resolved, requested_allow_cloud=allow_cloud, security=self._cfg.security
            )
            provider = self._select_provider(engine, allow_cloud=effective_cloud)
            selected_provider = provider
            self._ensure_provider_semaphores(provider.name)
            prov_cfg = self._cfg.providers.get(provider.name)
            backend_name = prov_cfg.default_backend if prov_cfg else "pipeline"
            image_digest = prov_cfg.image_digest if prov_cfg else None
            target_id = getattr(provider, "target_identity", provider.name)

            params: dict[str, Any] = {
                "engine": provider.name,
                "provider_target": target_id,
                "backend": backend_name,
                "method": method,
                "chunk_pages": chunk_pages,
                "allow_cloud": effective_cloud,
                "image_digest": image_digest,
            }
            if prov_cfg and prov_cfg.kind == "openai_vlm":
                params["vlm_render_dpi"] = prov_cfg.vlm_render_dpi
                if prov_cfg.vlm_prompt and prov_cfg.vlm_prompt.strip():
                    params["vlm_prompt"] = prov_cfg.vlm_prompt.strip()
                if prov_cfg.vlm_image_first:
                    params["vlm_image_first"] = True
            params_hash = compute_params_hash(params)
            job, created = await self._db(
                self._store.create_accepted_job,
                auth_scope=auth_scope,
                source_path=str(resolved),
                params_hash=params_hash,
                engine_family=provider.name,
                allow_cloud=effective_cloud,
                chunk_pages=chunk_pages,
                method=method,
                backend=backend_name,
                provider_target=target_id,
                max_active_jobs_per_scope=self._cfg.security.max_active_jobs_per_scope,
            )
        except Exception:
            if selected_provider is not None:
                self.get_circuit_breaker(selected_provider.name).release_probe()
            open_fh.close()
            raise

        self._launch_job_task(
            job.job_id,
            self._run_job_pipeline(job, open_fh, provider, chunk_pages, method, backend_name),
        )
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
        job: JobRecord,
        open_fh: BinaryIO,
        provider: OcrProvider,
        chunk_pages: int,
        method: str,
        backend: str,
    ) -> None:
        job_id = job.job_id
        try:
            try:
                await self._db(self._store.update_job_status, job_id, JobStatus.SNAPSHOTING)
                snapshot_path = self._cfg.storage.artifact_root / job_id / "input" / "source.pdf"
                source_sha256 = await asyncio.to_thread(
                    snapshot_open_file_and_hash,
                    open_fh,
                    snapshot_path,
                    max_bytes=self._cfg.security.max_file_bytes,
                )
            finally:
                open_fh.close()

            pdf_info = await self._run_cpu(
                _inspect_pdf_sync, snapshot_path, self._cfg.security.max_pages_per_job
            )
            active_job, dup_job_id = await self._db(
                self._store.finalize_job_snapshot,
                job_id=job_id,
                source_sha256=source_sha256,
                snapshot_path=str(snapshot_path),
                expected_pages=pdf_info.page_count,
            )
            if dup_job_id is not None:
                self.get_circuit_breaker(provider.name).release_probe()
                await asyncio.to_thread(
                    shutil.rmtree, self._cfg.storage.artifact_root / job_id, True
                )
                return
            if active_job.cancel_requested or active_job.status in TERMINAL_JOB_STATUSES:
                self.get_circuit_breaker(provider.name).release_probe()
                return

            if getattr(provider, "egress_class", "unclassified") == "cloud":
                prov_cfg = self._cfg.providers.get(provider.name)
                cost_pp = prov_cfg.cost_per_page_usd if prov_cfg else 0.0
                try:
                    await self._db(
                        self._store.reserve_cloud_budget,
                        job_id=active_job.job_id,
                        auth_scope=active_job.auth_scope,
                        provider_name=provider.name,
                        pages=pdf_info.page_count,
                        cost_per_page_usd=cost_pp,
                        daily_page_limit=self._cfg.budget.daily_cloud_page_limit,
                        daily_cost_limit=self._cfg.budget.daily_cloud_cost_usd_limit,
                        per_job_page_limit=self._cfg.budget.per_job_cloud_page_limit,
                        per_job_cost_limit=self._cfg.budget.per_job_cloud_cost_usd_limit,
                    )
                except BudgetExceededError as exc:
                    self.get_circuit_breaker(provider.name).release_probe()
                    await self._db(
                        self._store.update_job_status,
                        active_job.job_id,
                        JobStatus.FAILED,
                        error_detail=f"Cloud budget denied: {exc}",
                    )
                    return

            chunks_dir = self._cfg.storage.artifact_root / job_id / "input" / "chunks"
            split_items = await asyncio.to_thread(
                split_pdf_lossless,
                snapshot_path,
                chunks_dir,
                chunk_pages,
                max_pages=self._cfg.security.max_pages_per_job,
                max_chunks=self._cfg.security.max_chunks_per_job,
            )
            chunk_specs = [(start, end, str(cpath)) for _, start, end, cpath in split_items]
            chunk_records = await self._db(
                self._store.register_chunks, active_job.job_id, chunk_specs
            )

            await asyncio.gather(
                *(
                    self._process_chunk_safe(
                        active_job.job_id,
                        chunk_rec,
                        split_items[chunk_rec.chunk_index][3],
                        provider,
                        method,
                        backend,
                    )
                    for chunk_rec in chunk_records
                )
            )
            await self._finalize_job(active_job.job_id, pdf_info.page_count)
        except asyncio.CancelledError:
            self.get_circuit_breaker(provider.name).release_probe()
            raise
        except Exception as exc:
            self.get_circuit_breaker(provider.name).release_probe()
            with contextlib.suppress(Exception):
                cur_job = await self._db(self._store.get_job_internal, job_id)
                cur_chunks = await self._db(self._store.get_chunks, job_id)
                await self._settle_cloud_budget_if_needed(cur_job or job, cur_chunks)
            await self._db(
                self._store.update_job_status,
                job_id,
                JobStatus.FAILED,
                error_detail=str(exc),
            )

    async def _recover_cancel_job(self, job: JobRecord) -> None:
        try:
            await self._cancel_remote_and_finalize_chunks(job)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            with contextlib.suppress(Exception):
                cur_chunks = await self._db(self._store.get_chunks, job.job_id)
                await self._settle_cloud_budget_if_needed(job, cur_chunks)
            await self._db(
                self._store.commit_job_canceled,
                job.job_id,
                error_detail=f"Cancel recovery completed with error: {exc}",
            )

    async def _recover_job_coordinator(self, job: JobRecord) -> None:
        """Single job-unit coordinator validating current egress + target then recovering chunks."""
        try:
            provider = self._providers.get(job.engine_family)
            if provider is None:
                await self._settle_cloud_budget_if_needed(job, [])
                await self._db(
                    self._store.update_job_status,
                    job.job_id,
                    JobStatus.FAILED,
                    error_detail=f"Recovery failed: provider '{job.engine_family}' not registered",
                )
                return

            current_target = getattr(provider, "target_identity", provider.name)
            if not job.provider_target or current_target != job.provider_target:
                cur_chunks = await self._db(self._store.get_chunks, job.job_id)
                await self._settle_cloud_budget_if_needed(job, cur_chunks)
                await self._db(
                    self._store.update_job_status,
                    job.job_id,
                    JobStatus.FAILED,
                    error_detail=(
                        f"Recovery blocked: provider target mismatch "
                        f"(persisted={job.provider_target!r}, current={current_target!r})"
                    ),
                )
                return

            current_cloud_allowed = is_cloud_allowed(
                Path(job.source_path),
                requested_allow_cloud=job.allow_cloud,
                security=self._cfg.security,
            )
            effective_cloud = bool(job.allow_cloud and current_cloud_allowed)
            try:
                self._check_provider_egress(provider, allow_cloud=effective_cloud)
            except PathAccessDeniedError as exc:
                cur_chunks = await self._db(self._store.get_chunks, job.job_id)
                await self._settle_cloud_budget_if_needed(job, cur_chunks)
                await self._db(
                    self._store.update_job_status,
                    job.job_id,
                    JobStatus.FAILED,
                    error_detail=f"Recovery blocked by current egress policy: {exc}",
                )
                return

            self._ensure_provider_semaphores(provider.name)
            chunks = await self._db(self._store.get_chunks, job.job_id)
            coros = [self._recover_single_chunk(job, c, provider) for c in chunks]
            if coros:
                await asyncio.gather(*coros)

            expected_pages = job.expected_pages or max((c.page_end for c in chunks), default=0)
            await self._finalize_job(job.job_id, expected_pages, allow_already_verifying=True)
        except asyncio.CancelledError:
            self.get_circuit_breaker(provider.name).release_probe()
            raise
        except Exception as exc:
            with contextlib.suppress(Exception):
                cur_chunks = await self._db(self._store.get_chunks, job.job_id)
                await self._settle_cloud_budget_if_needed(job, cur_chunks)
            await self._db(
                self._store.update_job_status,
                job.job_id,
                JobStatus.FAILED,
                error_detail=f"Recovery coordinator error: {exc}",
            )

    async def _recover_staging_chunk(
        self, job: JobRecord, chunk: ChunkRecord, provider: OcrProvider
    ) -> None:
        attempts = await self._db(self._store.get_attempts, chunk.chunk_id)
        latest = attempts[-1] if attempts else None
        if latest is None:
            return

        expected_sha = chunk.staged_sha256
        pub_candidate = (
            Path(chunk.staged_publish_path)
            if chunk.staged_publish_path
            else chunk_publish_dir(
                self._cfg.storage.artifact_root,
                job.job_id,
                chunk.chunk_index,
                latest.generation,
                latest.attempt_id,
            )
        )
        if pub_candidate.is_dir():
            ok, _ = await asyncio.to_thread(verify_chunk_artifact, pub_candidate, expected_sha)
            if ok:
                manifest_sha = expected_sha or hashlib.sha256(
                    (pub_candidate / "artifact_manifest.json").read_bytes()
                ).hexdigest()
                await self._db(
                    self._store.commit_chunk_result,
                    attempt_id=latest.attempt_id,
                    chunk_id=chunk.chunk_id,
                    generation=latest.generation,
                    artifact_path=str(pub_candidate),
                    artifact_sha256=manifest_sha,
                )
                return

        if chunk.staged_path and Path(chunk.staged_path).is_dir():
            stage_dir = Path(chunk.staged_path)
            ok, _ = await asyncio.to_thread(verify_chunk_artifact, stage_dir, expected_sha)
            if ok:
                manifest_sha = expected_sha or hashlib.sha256(
                    (stage_dir / "artifact_manifest.json").read_bytes()
                ).hexdigest()
                pub_dir = await asyncio.to_thread(
                    publish_staged_chunk,
                    stage_dir=stage_dir,
                    artifact_root=self._cfg.storage.artifact_root,
                    job_id=job.job_id,
                    chunk_index=chunk.chunk_index,
                    generation=latest.generation,
                    attempt_id=latest.attempt_id,
                    expected_sha256=manifest_sha,
                )
                await self._db(
                    self._store.commit_chunk_result,
                    attempt_id=latest.attempt_id,
                    chunk_id=chunk.chunk_id,
                    generation=latest.generation,
                    artifact_path=str(pub_dir),
                    artifact_sha256=manifest_sha,
                )
                return

        if chunk.remote_task_id:
            await self._reattach_running_chunk(job, chunk, latest, len(attempts), provider)
            return

        await self._db(
            self._store.mark_chunk_needs_decision,
            attempt_id=latest.attempt_id,
            chunk_id=chunk.chunk_id,
            generation=latest.generation,
            reason="STAGING recovery could not verify local artifact and no remote_task_id",
        )

    async def _recover_single_chunk(
        self, job: JobRecord, chunk: ChunkRecord, provider: OcrProvider
    ) -> None:
        if chunk.status in (
            ChunkStatus.COMMITTED,
            ChunkStatus.SUBMISSION_UNKNOWN,
            ChunkStatus.NEEDS_DECISION,
            ChunkStatus.FAILED_PERMANENT,
            ChunkStatus.CANCELED,
        ):
            return

        if chunk.status == ChunkStatus.STAGING:
            await self._recover_staging_chunk(job, chunk, provider)
            return

        attempts = await self._db(self._store.get_attempts, chunk.chunk_id)
        if chunk.status == ChunkStatus.RUNNING_REMOTE and chunk.remote_task_id:
            if not attempts:
                return
            await self._reattach_running_chunk(job, chunk, attempts[-1], len(attempts), provider)
            return

        if chunk.status in (ChunkStatus.PENDING, ChunkStatus.FAILED_RETRYABLE):
            extra_retries = await self._db(self._store.count_operator_retries, chunk.chunk_id)
            effective_max = self._cfg.retry.max_attempts + extra_retries
            next_attempt = len(attempts) + 1
            if next_attempt > effective_max:
                if attempts:
                    latest = attempts[-1]
                    await self._db(
                        self._store.mark_chunk_failed,
                        attempt_id=latest.attempt_id,
                        chunk_id=chunk.chunk_id,
                        generation=latest.generation,
                        permanent=True,
                        reason=f"Retry budget exhausted ({effective_max})",
                    )
                else:
                    await self._db(
                        self._store.mark_chunk_prep_failed,
                        chunk.chunk_id,
                        "Retry budget exhausted",
                    )
                return

            if chunk.chunk_input_path and Path(chunk.chunk_input_path).is_file():
                await self._process_chunk_safe(
                    job.job_id,
                    chunk,
                    Path(chunk.chunk_input_path),
                    provider,
                    job.method,
                    job.backend,
                    starting_attempt_idx=next_attempt,
                    max_attempts_override=effective_max,
                )
            else:
                await self._db(
                    self._store.mark_chunk_prep_failed,
                    chunk.chunk_id,
                    "Missing chunk_input_path during recovery",
                )

    async def _reattach_running_chunk(
        self,
        job: JobRecord,
        chunk: ChunkRecord,
        latest: AttemptRecord,
        total_attempts: int,
        provider: OcrProvider,
    ) -> None:
        assert chunk.remote_task_id is not None
        inflight_sem = self._inflight_sems[provider.name]
        extra_retries = await self._db(self._store.count_operator_retries, chunk.chunk_id)
        effective_max = self._cfg.retry.max_attempts + extra_retries
        is_final = total_attempts >= effective_max
        async with inflight_sem:
            poll_res = await self._poll_until_done(provider, chunk.remote_task_id)
            outcome = await self._settle_poll_outcome(
                job_id=job.job_id,
                chunk=chunk,
                attempt_id=latest.attempt_id,
                generation=latest.generation,
                poll_res=poll_res,
                is_final_attempt=is_final,
                provider_name=provider.name,
                defer_breaker_to_poll=bool(
                    getattr(provider, "defer_breaker_success_to_poll", False)
                ),
            )
        if outcome == "retry" and chunk.chunk_input_path and Path(chunk.chunk_input_path).is_file():
            await self._process_chunk_safe(
                job.job_id,
                chunk,
                Path(chunk.chunk_input_path),
                provider,
                job.method,
                job.backend,
                starting_attempt_idx=total_attempts + 1,
                max_attempts_override=effective_max,
            )

    async def _poll_until_done(self, provider: OcrProvider, remote_task_id: str) -> PollResult:
        prov_cfg = self._cfg.providers.get(provider.name)
        poll_interval = prov_cfg.poll_interval_s if prov_cfg else 0.05
        deadline_s = prov_cfg.deadline_s if prov_cfg else 600.0
        deadline = time.monotonic() + deadline_s

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                res = await asyncio.wait_for(provider.poll_task(remote_task_id), timeout=remaining)
            except TimeoutError:
                break
            if res.state != "running":
                return res
            sleep_for = min(poll_interval, max(0.0, deadline - time.monotonic()))
            if sleep_for <= 0:
                break
            await asyncio.sleep(sleep_for)
        return PollResult(
            state="local_deadline",
            error_message=f"Exceeded local poll deadline {deadline_s}s for task {remote_task_id}",
        )

    async def _settle_poll_outcome(
        self,
        *,
        job_id: str,
        chunk: ChunkRecord,
        attempt_id: str,
        generation: int,
        poll_res: PollResult,
        is_final_attempt: bool,
        provider_name: str | None = None,
        defer_breaker_to_poll: bool = False,
    ) -> str:
        """Persist poll result with strict separation of remote_failed vs observation failure."""
        if poll_res.state == "completed" and poll_res.output is not None:
            if provider_name and defer_breaker_to_poll:
                self.get_circuit_breaker(provider_name).record_success()
            stage_dir, art_sha = await asyncio.to_thread(
                stage_chunk_artifact,
                artifact_root=self._cfg.storage.artifact_root,
                job_id=job_id,
                chunk=chunk,
                attempt_id=attempt_id,
                generation=generation,
                markdown=poll_res.output.markdown,
                page_json=poll_res.output.page_json,
                images=poll_res.output.images,
                extra_warnings=poll_res.output.warnings,
            )
            expected_pub = chunk_publish_dir(
                self._cfg.storage.artifact_root,
                job_id,
                chunk.chunk_index,
                generation,
                attempt_id,
            )
            intent_ok = await self._db(
                self._store.record_staging_intent,
                attempt_id=attempt_id,
                chunk_id=chunk.chunk_id,
                generation=generation,
                staged_path=str(stage_dir),
                staged_sha256=art_sha,
                staged_publish_path=str(expected_pub),
            )
            if not intent_ok:
                await asyncio.to_thread(shutil.rmtree, stage_dir, True)
                return "stale"

            pub_dir = await asyncio.to_thread(
                publish_staged_chunk,
                stage_dir=stage_dir,
                artifact_root=self._cfg.storage.artifact_root,
                job_id=job_id,
                chunk_index=chunk.chunk_index,
                generation=generation,
                attempt_id=attempt_id,
                expected_sha256=art_sha,
            )
            committed = await self._db(
                self._store.commit_chunk_result,
                attempt_id=attempt_id,
                chunk_id=chunk.chunk_id,
                generation=generation,
                artifact_path=str(pub_dir),
                artifact_sha256=art_sha,
            )
            return "committed" if committed else "stale"

        if poll_res.state == "remote_canceled":
            if provider_name and defer_breaker_to_poll:
                self.get_circuit_breaker(provider_name).release_probe()
            await self._db(
                self._store.mark_chunk_remote_canceled,
                attempt_id=attempt_id,
                chunk_id=chunk.chunk_id,
                generation=generation,
                reason=poll_res.error_message or "Remote task canceled",
            )
            return "settled"

        if poll_res.state in ("observation_unavailable", "local_deadline"):
            if provider_name and defer_breaker_to_poll:
                self.get_circuit_breaker(provider_name).record_failure()
            await self._db(
                self._store.mark_chunk_needs_decision,
                attempt_id=attempt_id,
                chunk_id=chunk.chunk_id,
                generation=generation,
                reason=poll_res.error_message or f"Observation state: {poll_res.state}",
            )
            return "settled"

        if provider_name and defer_breaker_to_poll:
            self.get_circuit_breaker(provider_name).record_failure()
        await self._db(
            self._store.mark_chunk_failed,
            attempt_id=attempt_id,
            chunk_id=chunk.chunk_id,
            generation=generation,
            permanent=is_final_attempt,
            reason=poll_res.error_message or f"Remote failure: {poll_res.state}",
        )
        return "settled" if is_final_attempt else "retry"

    async def _process_chunk_safe(
        self,
        job_id: str,
        chunk: ChunkRecord,
        chunk_pdf_path: Path,
        provider: OcrProvider,
        method: str,
        backend: str | None,
        *,
        starting_attempt_idx: int = 1,
        max_attempts_override: int | None = None,
    ) -> None:
        try:
            await self._process_chunk(
                job_id,
                chunk,
                chunk_pdf_path,
                provider,
                method,
                backend,
                starting_attempt_idx=starting_attempt_idx,
                max_attempts_override=max_attempts_override,
            )
        except asyncio.CancelledError:
            self.get_circuit_breaker(provider.name).release_probe()
            raise
        except Exception as exc:
            chunks = await self._db(self._store.get_chunks, job_id)
            cur = next((c for c in chunks if c.chunk_id == chunk.chunk_id), None)
            attempts = await self._db(self._store.get_attempts, chunk.chunk_id)
            latest = attempts[-1] if attempts else None
            if cur is None or cur.status in (ChunkStatus.PENDING, ChunkStatus.FAILED_RETRYABLE):
                self.get_circuit_breaker(provider.name).release_probe()
                await self._db(
                    self._store.mark_chunk_prep_failed,
                    chunk.chunk_id,
                    f"Unexpected pre-submit chunk error: {exc}",
                )
            elif cur.status == ChunkStatus.SUBMITTING and latest and cur.remote_task_id is None:
                await self._db(
                    self._store.mark_submission_unknown,
                    attempt_id=latest.attempt_id,
                    chunk_id=chunk.chunk_id,
                    generation=latest.generation,
                    reason=f"Unexpected error during submit boundary: {exc}",
                )
            elif (
                cur.status in (ChunkStatus.RUNNING_REMOTE, ChunkStatus.STAGING)
                and latest is not None
            ):
                if getattr(provider, "defer_breaker_success_to_poll", False):
                    self.get_circuit_breaker(provider.name).release_probe()
                await self._db(
                    self._store.mark_chunk_needs_decision,
                    attempt_id=latest.attempt_id,
                    chunk_id=chunk.chunk_id,
                    generation=latest.generation,
                    reason=f"Unexpected error while observing/staging remote task: {exc}",
                )

    async def _process_chunk(
        self,
        job_id: str,
        chunk: ChunkRecord,
        chunk_pdf_path: Path,
        provider: OcrProvider,
        method: str,
        backend: str | None,
        *,
        starting_attempt_idx: int = 1,
        max_attempts_override: int | None = None,
    ) -> None:
        max_attempts = (
            max_attempts_override
            if max_attempts_override is not None
            else self._cfg.retry.max_attempts
        )
        self._ensure_provider_semaphores(provider.name)
        upload_sem = self._upload_sems[provider.name]
        inflight_sem = self._inflight_sems[provider.name]
        req_digest = await asyncio.to_thread(sha256_file_stream, chunk_pdf_path)

        for attempt_idx in range(starting_attempt_idx, max_attempts + 1):
            should_retry = False
            async with inflight_sem:
                async with upload_sem:
                    attempt = await self._db(
                        self._store.begin_attempt,
                        chunk_id=chunk.chunk_id,
                        provider_name=provider.name,
                        request_digest=req_digest,
                    )
                    if attempt is None:
                        self.get_circuit_breaker(provider.name).release_probe()
                        return
                    defer_breaker = bool(getattr(provider, "defer_breaker_success_to_poll", False))
                    try:
                        sub = await provider.submit_chunk(
                            chunk_pdf_path, backend=backend, method=method
                        )
                        if not defer_breaker:
                            self.get_circuit_breaker(provider.name).record_success()
                    except ProviderSubmissionUnknownError as exc:
                        self.get_circuit_breaker(provider.name).record_failure()
                        await self._db(
                            self._store.mark_submission_unknown,
                            attempt_id=attempt.attempt_id,
                            chunk_id=chunk.chunk_id,
                            generation=attempt.generation,
                            reason=str(exc),
                        )
                        return  # NEVER auto-retry submission_unknown or fail over
                    except ProviderDefiniteError as exc:
                        if exc.retryable:
                            self.get_circuit_breaker(provider.name).record_failure()
                        else:
                            self.get_circuit_breaker(provider.name).release_probe()
                        is_perm = (not exc.retryable) or (attempt_idx >= max_attempts)
                        await self._db(
                            self._store.mark_chunk_failed,
                            attempt_id=attempt.attempt_id,
                            chunk_id=chunk.chunk_id,
                            generation=attempt.generation,
                            permanent=is_perm,
                            reason=str(exc),
                        )
                        if is_perm:
                            return
                        should_retry = True

                if not should_retry:
                    accepted = await self._db(
                        self._store.mark_remote_accepted,
                        attempt_id=attempt.attempt_id,
                        chunk_id=chunk.chunk_id,
                        generation=attempt.generation,
                        remote_task_id=sub.remote_task_id,
                    )
                    if not accepted:
                        if defer_breaker:
                            self.get_circuit_breaker(provider.name).release_probe()
                        return
                    poll_res = await self._poll_until_done(provider, sub.remote_task_id)
                    outcome = await self._settle_poll_outcome(
                        job_id=job_id,
                        chunk=chunk,
                        attempt_id=attempt.attempt_id,
                        generation=attempt.generation,
                        poll_res=poll_res,
                        is_final_attempt=(attempt_idx >= max_attempts),
                        provider_name=provider.name,
                        defer_breaker_to_poll=defer_breaker,
                    )
                    if outcome != "retry":
                        return

            await asyncio.sleep(
                _backoff_seconds(
                    self._cfg.retry.base_backoff_s,
                    self._cfg.retry.max_backoff_s,
                    attempt_idx,
                )
            )

    async def _finalize_job(
        self, job_id: str, expected_pages: int, *, allow_already_verifying: bool = False
    ) -> None:
        job = await self._db(self._store.get_job_internal, job_id)
        if job is None or job.cancel_requested or job.status in TERMINAL_JOB_STATUSES:
            return

        chunks = await self._db(self._store.get_chunks, job_id)
        if not chunks:
            await self._settle_cloud_budget_if_needed(job, [])
            await self._db(
                self._store.update_job_status,
                job_id,
                JobStatus.FAILED,
                error_detail="No chunks registered",
            )
            return

        if any(c.status in ACTIVE_CHUNK_STATES for c in chunks):
            return

        committed = [c for c in chunks if c.status == ChunkStatus.COMMITTED]
        unknown = [c for c in chunks if c.status == ChunkStatus.SUBMISSION_UNKNOWN]
        needs_decision = [c for c in chunks if c.status == ChunkStatus.NEEDS_DECISION]
        canceled = [c for c in chunks if c.status == ChunkStatus.CANCELED]

        if committed:
            claimed = await self._db(self._store.claim_verifying, job_id)
            if not claimed and not (allow_already_verifying and job.status == JobStatus.VERIFYING):
                return

            raw_md, manifest_json, qa_json = await self._run_cpu(
                _assemble_job_outputs_sync,
                self._cfg.storage.artifact_root,
                job_id,
                expected_pages,
                chunks,
                self._cfg.postprocess,
            )
            qa_data = json.loads(qa_json.read_text(encoding="utf-8"))
            structural_ok = bool(qa_data["structural_integrity"]["passed"])
            delivery_ok = bool(qa_data["delivery_integrity"]["passed"])
            all_committed = len(committed) == len(chunks)

            final_status = (
                JobStatus.COMPLETED
                if (all_committed and structural_ok and delivery_ok)
                else JobStatus.PARTIAL
            )
            detail: str | None = None
            if final_status == JobStatus.PARTIAL:
                detail = (
                    f"{len(committed)}/{len(chunks)} chunks committed; "
                    f"{len(unknown)} submission_unknown; {len(needs_decision)} needs_decision; "
                    f"structural_passed={structural_ok}; delivery_passed={delivery_ok}"
                )

            await self._settle_cloud_budget_if_needed(job, chunks)
            clean_candidate = raw_md.parent / "clean.md"
            committed_final = await self._db(
                self._store.commit_job_finalized,
                job_id,
                final_status,
                result_dir=str(raw_md.parent),
                result_md_path=str(raw_md),
                clean_md_path=str(clean_candidate) if clean_candidate.is_file() else None,
                page_manifest_path=str(manifest_json),
                qa_summary_path=str(qa_json),
                structural_passed=structural_ok,
                delivery_passed=delivery_ok,
                error_detail=detail,
            )
            if not committed_final:
                await asyncio.to_thread(shutil.rmtree, raw_md.parent, True)
                return

            referenced_chunks = {Path(c.artifact_path) for c in committed if c.artifact_path}
            await asyncio.to_thread(
                cleanup_unreferenced_artifacts,
                self._cfg.storage.artifact_root,
                job_id,
                referenced_chunks,
                raw_md.parent,
            )
            return

        if len(canceled) == len(chunks):
            await self._settle_cloud_budget_if_needed(job, chunks)
            await self._db(
                self._store.update_job_status,
                job_id,
                JobStatus.CANCELED,
                error_detail="Canceled",
            )
            return

        await self._settle_cloud_budget_if_needed(job, chunks)
        detail = (
            f"0/{len(chunks)} chunks committed; "
            f"{len(unknown)} submission_unknown; {len(needs_decision)} needs_decision"
        )
        await self._db(
            self._store.update_job_status,
            job_id,
            JobStatus.FAILED,
            error_detail=detail,
        )

    async def _settle_cloud_budget_if_needed(
        self, job: JobRecord, chunks: list[ChunkRecord]
    ) -> None:
        prov = self._providers.get(job.engine_family)
        prov_cfg = self._cfg.providers.get(job.engine_family)
        is_cloud = (getattr(prov, "egress_class", None) == "cloud") or (
            prov_cfg is not None and prov_cfg.egress_class == "cloud"
        )
        if not is_cloud:
            return
        cost_pp = prov_cfg.cost_per_page_usd if prov_cfg else 0.0
        submitted = [
            c
            for c in chunks
            if c.status
            in (
                ChunkStatus.COMMITTED,
                ChunkStatus.SUBMISSION_UNKNOWN,
                ChunkStatus.NEEDS_DECISION,
                ChunkStatus.RUNNING_REMOTE,
            )
            or bool(c.remote_task_id)
        ]
        committed_pages = sum(c.page_end - c.page_start + 1 for c in submitted)
        await self._db(
            self._store.settle_cloud_budget,
            job.job_id,
            committed_pages=committed_pages,
            cost_per_page_usd=cost_pp,
            release_all=(committed_pages == 0),
        )

    async def _cancel_remote_and_finalize_chunks(self, job: JobRecord) -> dict[str, Any]:
        provider = self._providers.get(job.engine_family)
        current_target = getattr(provider, "target_identity", None) if provider else None
        target_matches = bool(
            provider is not None and job.provider_target and current_target == job.provider_target
        )
        chunks = await self._db(self._store.get_chunks, job.job_id)
        remote_confirmed = 0
        remote_failed = 0
        final_chunk_states: dict[str, int] = {}

        for chunk in chunks:
            remote_state: str | None = None
            detail: str | None = None
            if (
                chunk.status in (ChunkStatus.RUNNING_REMOTE, ChunkStatus.STAGING)
                and chunk.remote_task_id
            ):
                if target_matches and provider is not None:
                    cres = await provider.cancel_task(chunk.remote_task_id)
                    if cres.upstream_confirmed:
                        remote_state = "confirmed"
                        remote_confirmed += 1
                    else:
                        remote_state = "failed"
                        remote_failed += 1
                    detail = cres.detail or "Cancel requested by caller"
                else:
                    remote_state = "target_mismatch"
                    remote_failed += 1
                    detail = (
                        f"Skipped remote cancel due to provider target mismatch "
                        f"(persisted={job.provider_target!r}, current={current_target!r})"
                    )
            elif chunk.status in (ChunkStatus.PENDING, ChunkStatus.FAILED_RETRYABLE):
                detail = "Canceled before remote submit"

            new_state = await self._db(
                self._store.finalize_chunk_cancel,
                chunk.chunk_id,
                remote_cancel_state=remote_state,
                detail=detail,
            )
            final_chunk_states[new_state.value] = final_chunk_states.get(new_state.value, 0) + 1

        detail_msg = (
            f"Canceled by caller (remote_confirmed={remote_confirmed}, "
            f"remote_failed={remote_failed})"
        )
        final_chunks = await self._db(self._store.get_chunks, job.job_id)
        await self._settle_cloud_budget_if_needed(job, final_chunks)
        authoritative = await self._db(
            self._store.commit_job_canceled,
            job.job_id,
            error_detail=detail_msg,
        )
        return {
            "job_id": authoritative.job_id,
            "status": authoritative.status.value,
            "remote_tasks_canceled": remote_confirmed,
            "remote_cancels_failed": remote_failed,
            "chunk_status_counts": final_chunk_states,
        }

    def get_job_status(self, *, auth_scope: str, job_id: str) -> dict[str, Any]:
        """Return job status, chunk state counts, and structural/delivery QA summary."""
        job, is_alias = self._store.resolve_job(job_id, auth_scope=auth_scope)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found in current auth_scope.")

        chunks = self._store.get_chunks(job.job_id)
        counts: dict[str, int] = {}
        for chunk in chunks:
            counts[chunk.status.value] = counts.get(chunk.status.value, 0) + 1

        qa_summary: dict[str, Any] | None = None
        qa_file = (
            Path(job.qa_summary_path)
            if job.qa_summary_path
            else (Path(job.result_dir) / "qa_summary.json" if job.result_dir else None)
        )
        if qa_file is not None and qa_file.is_file():
            qa_summary = json.loads(qa_file.read_text(encoding="utf-8"))

        return {
            "job_id": job_id,
            "canonical_job_id": job.job_id if is_alias else None,
            "aliased": is_alias,
            "status": job.status.value,
            "engine_family": job.engine_family,
            "expected_pages": job.expected_pages,
            "total_chunks": len(chunks),
            "chunk_status_counts": counts,
            "submission_unknown_count": counts.get(ChunkStatus.SUBMISSION_UNKNOWN.value, 0),
            "needs_decision_count": counts.get(ChunkStatus.NEEDS_DECISION.value, 0),
            "structural_passed": job.structural_passed,
            "delivery_passed": job.delivery_passed,
            "result_md_path": job.result_md_path,
            "clean_md_path": job.clean_md_path,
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
        variant: Literal["raw", "clean"] = "raw",
    ) -> dict[str, Any]:
        """Read a UTF-8 boundary-safe bounded slice using `seek(offset)`."""
        if variant not in ("raw", "clean"):
            raise ValueError(f"Unsupported result variant '{variant}'; expected 'raw' or 'clean'.")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        if limit < MIN_UTF8_READ_LIMIT_BYTES:
            raise ValueError(f"limit must be >= {MIN_UTF8_READ_LIMIT_BYTES} bytes for UTF-8")
        capped_limit = min(limit, MAX_READ_LIMIT_BYTES)

        job, _ = self._store.resolve_job(job_id, auth_scope=auth_scope)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found in current auth_scope.")

        served_variant: Literal["raw", "clean"] = "raw"
        md_path: Path | None = None
        if variant == "clean":
            clean_candidate = (
                Path(job.clean_md_path)
                if job.clean_md_path
                else (Path(job.result_dir) / "clean.md" if job.result_dir else None)
            )
            if clean_candidate is not None and clean_candidate.is_file():
                md_path = clean_candidate
                served_variant = "clean"

        if md_path is None:
            if not job.result_md_path or not Path(job.result_md_path).is_file():
                raise FileNotFoundError(f"Result markdown is not available for job '{job_id}'.")
            md_path = Path(job.result_md_path)
            served_variant = "raw"

        with md_path.open("rb") as fh:
            total_bytes = os.fstat(fh.fileno()).st_size
            if offset > total_bytes:
                raise ValueError(f"offset {offset} exceeds total_bytes {total_bytes}")
            fh.seek(offset)
            raw_slice = fh.read(capped_limit)

        if raw_slice and (raw_slice[0] & 0xC0) == 0x80:
            raise ValueError(f"offset {offset} lands inside a multi-byte UTF-8 character.")

        valid_slice = _trim_incomplete_utf8_tail(raw_slice)
        content = valid_slice.decode("utf-8", errors="strict")
        next_offset = offset + len(valid_slice)

        manifest_summary: dict[str, Any] | None = None
        qa_file = (
            Path(job.qa_summary_path)
            if job.qa_summary_path
            else (Path(job.result_dir) / "qa_summary.json" if job.result_dir else None)
        )
        if qa_file is not None and qa_file.is_file():
            qa = json.loads(qa_file.read_text(encoding="utf-8"))
            si = qa.get("structural_integrity", {})
            manifest_summary = {
                "expected_pages": si.get("expected_pages"),
                "recorded_pages": si.get("tracked_pages"),
                "structural_passed": si.get("passed"),
            }

        return {
            "job_id": job.job_id,
            "status": job.status.value,
            "served_variant": served_variant,
            "offset": offset,
            "next_offset": next_offset,
            "total_bytes": total_bytes,
            "eof": next_offset >= total_bytes,
            "content": content,
            "page_manifest_summary": manifest_summary,
        }

    async def render_qa_pages(
        self,
        *,
        auth_scope: str,
        job_id: str,
        pages: list[int] | None = None,
        dpi: int | None = None,
    ) -> dict[str, Any]:
        """Render selected or auto-sampled snapshot pages to bounded PNGs for visual QA."""
        job, _is_alias = await self._db(
            self._store.resolve_job, job_id, auth_scope=auth_scope
        )
        if job is None:
            raise KeyError(f"Job '{job_id}' not found in current auth_scope.")
        if job.status in (JobStatus.ACCEPTED, JobStatus.SNAPSHOTING) or not job.snapshot_path:
            raise RuntimeError(
                f"Snapshot PDF is not ready yet for job '{job.job_id}' (status={job.status.value})."
            )

        requested_dpi = self._cfg.qa_render.default_dpi if dpi is None else dpi
        if requested_dpi < 72 or requested_dpi > 300:
            raise ValueError("dpi must be within [72, 300].")

        expected_input_dir = (
            self._cfg.storage.artifact_root / job.job_id / "input"
        ).resolve(strict=False)
        raw_snap = Path(job.snapshot_path)
        if raw_snap.is_symlink():
            raise PathAccessDeniedError("Refusing symlink snapshot path.")
        if sys.platform == "win32" and raw_snap.exists():
            attrs = os.lstat(raw_snap).st_file_attributes
            if attrs & FILE_ATTRIBUTE_REPARSE_POINT:
                raise PathAccessDeniedError("Refusing reparse-point snapshot path.")
        resolved_snap = raw_snap.resolve(strict=True)
        if not resolved_snap.is_relative_to(expected_input_dir) or not resolved_snap.is_file():
            raise PathAccessDeniedError(
                f"Snapshot path '{resolved_snap}' escapes canonical input directory."
            )

        expected_pages = job.expected_pages
        if expected_pages is None:
            pdf_summary = await asyncio.to_thread(
                inspect_pdf, resolved_snap, max_pages=self._cfg.security.max_pages_per_job
            )
            expected_pages = pdf_summary.page_count

        manifest_path = (
            Path(job.page_manifest_path)
            if job.page_manifest_path
            else (Path(job.result_dir) / "page_manifest.json" if job.result_dir else None)
        )
        auto_selected = pages is None
        if pages is None:
            selected_pages = await asyncio.to_thread(
                select_qa_pages_from_manifest,
                manifest_path,
                expected_pages=expected_pages,
                max_pages=self._cfg.qa_render.max_pages_per_call,
            )
        else:
            if not pages:
                raise ValueError("pages list must be non-empty when explicitly provided.")
            unique_pages = sorted(set(pages))
            if len(unique_pages) > self._cfg.qa_render.max_pages_per_call:
                raise ValueError(
                    f"Too many pages requested ({len(unique_pages)} > "
                    f"{self._cfg.qa_render.max_pages_per_call})."
                )
            for pg in unique_pages:
                if pg < 1 or pg > expected_pages:
                    raise ValueError(f"Page number {pg} out of bounds [1, {expected_pages}].")
            selected_pages = unique_pages

        qa_dir = self._cfg.storage.artifact_root / job.job_id / "qa_pages"
        loop = asyncio.get_running_loop()
        rendered_entries = await loop.run_in_executor(
            self._render_executor,
            lambda: render_pdf_pages_to_png(
                snapshot_path=resolved_snap,
                output_dir=qa_dir,
                pages=selected_pages,
                requested_dpi=requested_dpi,
                max_image_pixels=self._cfg.qa_render.max_image_pixels,
                max_png_bytes=self._cfg.qa_render.max_png_bytes,
                max_cached_qa_pages=self._cfg.qa_render.max_cached_qa_pages,
            ),
        )

        page_meta: dict[int, tuple[str, int | None]] = {}
        if manifest_path is not None and manifest_path.is_file():
            mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
            for pitem in mdata.get("pages", []):
                if isinstance(pitem, dict) and isinstance(pitem.get("global_page_index"), int):
                    page_meta[int(pitem["global_page_index"])] = (
                        str(pitem.get("status") or "untracked"),
                        pitem.get("char_count"),
                    )

        for entry in rendered_entries:
            status, chars = page_meta.get(int(entry["page_number"]), ("untracked", None))
            entry["manifest_status"] = status
            entry["char_count"] = chars

        return {
            "job_id": job_id,
            "canonical_job_id": job.job_id if _is_alias else None,
            "requested_dpi": requested_dpi,
            "auto_selected": auto_selected,
            "pages": rendered_entries,
        }

    async def cancel_job(self, *, auth_scope: str, job_id: str) -> dict[str, Any]:
        """Request fenced cancellation; coalesce concurrent requests and return DB truth."""
        job, newly_requested, is_alias = await self._db(
            self._store.request_job_cancel, job_id, auth_scope=auth_scope
        )
        if job is None:
            raise KeyError(f"Job '{job_id}' not found in current auth_scope.")
        if is_alias:
            return {
                "job_id": job_id,
                "canonical_job_id": job.canonical_job_id,
                "status": job.status.value,
                "aliased_cancel": True,
                "remote_tasks_canceled": 0,
            }
        if job.status in TERMINAL_JOB_STATUSES:
            return {
                "job_id": job_id,
                "status": job.status.value,
                "already_terminal": True,
                "remote_tasks_canceled": 0,
            }

        existing_cancel = self._cancel_tasks.get(job_id)
        if existing_cancel is not None:
            return await existing_cancel
        if not newly_requested:
            authoritative = await self._db(self._store.get_job_internal, job_id)
            return {
                "job_id": job_id,
                "status": (authoritative.status.value if authoritative else job.status.value),
                "remote_tasks_canceled": 0,
            }

        async def _execute_cancel() -> dict[str, Any]:
            task = self._job_tasks.get(job_id)
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            return await self._cancel_remote_and_finalize_chunks(job)

        cancel_task = asyncio.create_task(_execute_cancel())
        self._cancel_tasks[job_id] = cancel_task
        cancel_task.add_done_callback(
            lambda t, jid=job_id: self._cancel_tasks.pop(jid, None)
            if self._cancel_tasks.get(jid) is t
            else None
        )
        return await cancel_task

    def list_jobs(self, *, auth_scope: str, limit: int = 20) -> dict[str, Any]:
        """List recent jobs belonging to `auth_scope`."""
        capped = max(1, min(limit, 100))
        items = self._store.list_jobs(auth_scope=auth_scope, limit=capped)
        return {
            "jobs": [
                {
                    "job_id": j.job_id,
                    "status": j.status.value,
                    "canonical_job_id": j.canonical_job_id,
                    "engine_family": j.engine_family,
                    "source_path": j.source_path,
                    "expected_pages": j.expected_pages,
                    "structural_passed": j.structural_passed,
                    "delivery_passed": j.delivery_passed,
                    "created_at": j.created_at,
                    "updated_at": j.updated_at,
                }
                for j in items
            ]
        }
