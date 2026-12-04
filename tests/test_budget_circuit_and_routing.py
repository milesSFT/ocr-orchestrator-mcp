"""Tests for circuit breakers, local-first routing, unknown non-failover, and cloud budgets."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pypdf import PdfWriter

from ocr_orchestrator.config import (
    BudgetConfig,
    OrchestratorConfig,
    ProviderConfig,
    RetryConfig,
    SecurityConfig,
    StorageConfig,
)
from ocr_orchestrator.models import ChunkStatus
from ocr_orchestrator.pipeline.routing import CircuitBreaker
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockFaultScript, MockProvider


def _make_pdf(path: Path, pages: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    for i in range(pages):
        writer.add_blank_page(width=300 + i, height=400)
    with path.open("wb") as fh:
        writer.write(fh)


def _make_hybrid_config(
    tmp_path: Path,
    *,
    allow_cloud_default: bool = True,
    daily_pages: int = 10,
    daily_cost: float = 1.0,
    per_job_pages: int = 5,
    per_job_cost: float = 0.5,
) -> OrchestratorConfig:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    return OrchestratorConfig(
        security=SecurityConfig(
            allowed_import_roots=[imports],
            allow_cloud_default=allow_cloud_default,
        ),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        retry=RetryConfig(max_attempts=2, base_backoff_s=0.01, max_backoff_s=0.02),
        budget=BudgetConfig(
            daily_cloud_page_limit=daily_pages,
            daily_cloud_cost_usd_limit=daily_cost,
            per_job_cloud_page_limit=per_job_pages,
            per_job_cloud_cost_usd_limit=per_job_cost,
        ),
        providers={
            "local_mock": ProviderConfig(
                kind="mock",
                egress_class="local",
                circuit_failure_threshold=2,
                circuit_cooldown_s=60.0,
                poll_interval_s=0.01,
            ),
            "cloud_mock": ProviderConfig(
                kind="mock",
                egress_class="cloud",
                cost_per_page_usd=0.05,
                poll_interval_s=0.01,
            ),
        },
    )


async def _wait_for_terminal(scheduler: JobScheduler, auth_scope: str, job_id: str) -> dict:
    for _ in range(150):
        st = scheduler.get_job_status(auth_scope=auth_scope, job_id=job_id)
        if st["status"] in {"completed", "partial", "failed", "canceled"}:
            return st
        await asyncio.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal state in time")


def test_circuit_breaker_closed_open_half_open_transitions(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr("ocr_orchestrator.pipeline.routing.time.monotonic", lambda: now)

    cb = CircuitBreaker(failure_threshold=2, cooldown_s=10.0)
    assert cb.state == "closed"
    assert cb.allow_request() is True

    cb.record_failure()
    assert cb.state == "closed"
    cb.record_failure()
    assert cb.state == "open"
    assert cb.allow_request() is False

    now += 11.0
    assert cb.state == "half_open"
    assert cb.allow_request() is True
    cb.record_success()
    assert cb.state == "closed"


@pytest.mark.asyncio
async def test_local_first_routing_failover_and_unknown_never_fails_over(tmp_path: Path) -> None:
    cfg = _make_hybrid_config(tmp_path, allow_cloud_default=True)
    pdf1 = tmp_path / "imports" / "doc1.pdf"
    _make_pdf(pdf1, 1)

    local_mock = MockProvider(
        "local_mock",
        egress_class="local",
        script=MockFaultScript(
            behaviors={
                0: ["submission_timeout", "pre_send_connect_error", "pre_send_connect_error"]
            }
        ),
    )
    cloud_mock = MockProvider("cloud_mock", egress_class="cloud")
    sched = JobScheduler(
        cfg,
        providers={"local_mock": local_mock, "cloud_mock": cloud_mock},
        use_process_pool=False,
    )
    await sched.startup()
    try:
        # 1. Local hits submission_timeout -> MUST NOT fail over to cloud!
        sub_u = await sched.submit_job(
            auth_scope="local", raw_file_path=str(pdf1), engine="auto", allow_cloud=True
        )
        assert sub_u["engine"] == "local_mock"
        fin_u = await _wait_for_terminal(sched, "local", sub_u["job_id"])
        assert fin_u["status"] == "failed"
        assert fin_u["submission_unknown_count"] == 1
        assert cloud_mock.submit_calls == 0

        # 2. Local hits 2 retryable connect failures -> trips circuit breaker to `open`
        pdf2 = tmp_path / "imports" / "doc2.pdf"
        _make_pdf(pdf2, 1)
        pdf2.write_bytes(pdf2.read_bytes() + b"\n%doc2")
        sub_trip = await sched.submit_job(
            auth_scope="local", raw_file_path=str(pdf2), engine="auto", allow_cloud=True
        )
        assert sub_trip["engine"] == "local_mock"
        await _wait_for_terminal(sched, "local", sub_trip["job_id"])
        assert sched.get_circuit_breaker("local_mock").state == "open"

        # 3. Next auto submit when allow_cloud=True fails over to `cloud_mock` cleanly
        pdf3 = tmp_path / "imports" / "doc3.pdf"
        _make_pdf(pdf3, 2)
        sub_cloud = await sched.submit_job(
            auth_scope="local", raw_file_path=str(pdf3), engine="auto", allow_cloud=True
        )
        assert sub_cloud["engine"] == "cloud_mock"
        fin_cloud = await _wait_for_terminal(sched, "local", sub_cloud["job_id"])
        assert fin_cloud["status"] == "completed"
        assert cloud_mock.submit_calls == 1

        probe = await sched.probe_backends()
        assert probe["cloud_budget"]["used_pages"] == 2
        assert probe["cloud_budget"]["used_cost_usd"] == pytest.approx(0.10)
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_cloud_budget_limits_block_over_budget_jobs_with_zero_uploads(
    tmp_path: Path,
) -> None:
    cfg = _make_hybrid_config(
        tmp_path,
        allow_cloud_default=True,
        daily_pages=3,
        daily_cost=0.15,
        per_job_pages=2,
        per_job_cost=0.10,
    )
    cloud_mock = MockProvider("cloud_mock", egress_class="cloud")
    sched = JobScheduler(cfg, providers={"cloud_mock": cloud_mock}, use_process_pool=False)
    await sched.startup()
    try:
        # Exceeds per_job_cloud_page_limit=2 -> fails with 0 cloud submits
        over_job = tmp_path / "imports" / "three_pages.pdf"
        _make_pdf(over_job, 3)
        sub_over = await sched.submit_job(
            auth_scope="local", raw_file_path=str(over_job), engine="cloud_mock", allow_cloud=True
        )
        fin_over = await _wait_for_terminal(sched, "local", sub_over["job_id"])
        assert fin_over["status"] == "failed"
        assert "budget" in (fin_over["error_detail"] or "").lower()
        assert cloud_mock.submit_calls == 0

        # Valid 2-page cloud job uses 2/3 daily pages
        two_pages = tmp_path / "imports" / "two_pages.pdf"
        _make_pdf(two_pages, 2)
        sub_ok = await sched.submit_job(
            auth_scope="local", raw_file_path=str(two_pages), engine="cloud_mock", allow_cloud=True
        )
        fin_ok = await _wait_for_terminal(sched, "local", sub_ok["job_id"])
        assert fin_ok["status"] == "completed"
        assert cloud_mock.submit_calls == 1

        # Another 2-page job would make 4 > daily_cloud_page_limit=3 -> blocked with 0 submits
        more_pages = tmp_path / "imports" / "two_more.pdf"
        _make_pdf(more_pages, 2)
        more_pages.write_bytes(more_pages.read_bytes() + b"\n%diff")
        sub_daily = await sched.submit_job(
            auth_scope="local", raw_file_path=str(more_pages), engine="cloud_mock", allow_cloud=True
        )
        fin_daily = await _wait_for_terminal(sched, "local", sub_daily["job_id"])
        assert fin_daily["status"] == "failed"
        assert "Daily cloud page limit" in (fin_daily["error_detail"] or "")
        assert cloud_mock.submit_calls == 1
        assert all(
            c.status == ChunkStatus.PENDING for c in sched._store.get_chunks(sub_daily["job_id"])
        )
    finally:
        await sched.shutdown()


def test_circuit_breaker_half_open_single_probe_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr("ocr_orchestrator.pipeline.routing.time.monotonic", lambda: now)

    cb = CircuitBreaker(failure_threshold=1, cooldown_s=10.0)
    cb.record_failure()
    assert cb.state == "open"

    now += 11.0
    assert cb.state == "half_open"
    assert cb.allow_request() is True
    # Concurrent second request while probe is in-flight MUST be blocked
    assert cb.allow_request() is False

    # Releasing unused probe allows another single probe
    cb.release_probe()
    assert cb.allow_request() is True
    assert cb.allow_request() is False
    cb.record_success()
    assert cb.state == "closed"
    assert cb.allow_request() is True


@pytest.mark.asyncio
async def test_cloud_budget_released_on_cancel_and_submission_unknown_trips_breaker(
    tmp_path: Path,
) -> None:
    cfg = _make_hybrid_config(
        tmp_path,
        allow_cloud_default=True,
        daily_pages=4,
        daily_cost=1.00,
        per_job_pages=4,
        per_job_cost=1.00,
    )
    cfg.providers["cloud_mock"].concurrency_slots = 1
    cfg.providers["cloud_mock"].max_remote_inflight = 1
    local_mock = MockProvider(
        "local_mock",
        egress_class="local",
        script=MockFaultScript(behaviors={0: ["submission_timeout", "submission_timeout"]}),
    )
    cloud_mock = MockProvider(
        "cloud_mock",
        egress_class="cloud",
        script=MockFaultScript(
            behaviors={
                0: ["pre_send_connect_error", "pre_send_connect_error", "slow_running"],
                1: ["slow_running"],
            }
        ),
    )
    sched = JobScheduler(
        cfg,
        providers={"local_mock": local_mock, "cloud_mock": cloud_mock},
        use_process_pool=False,
    )
    await sched.startup()
    try:
        # 1. Pre-submit failure on 2-page cloud job releases all 2 reserved pages back to 0
        fail_pdf = tmp_path / "imports" / "pre_fail_cloud.pdf"
        _make_pdf(fail_pdf, 2)
        sub_fail = await sched.submit_job(
            auth_scope="local", raw_file_path=str(fail_pdf), engine="cloud_mock", allow_cloud=True
        )
        fin_fail = await _wait_for_terminal(sched, "local", sub_fail["job_id"])
        assert fin_fail["status"] == "failed"
        assert (await sched.probe_backends())["cloud_budget"]["used_pages"] == 0

        # 2. 4-page 2-chunk cloud job canceled after chunk 0 upload releases unsubmitted 2 pages
        c_pdf = tmp_path / "imports" / "cancel_cloud_2chunks.pdf"
        _make_pdf(c_pdf, 4)
        sub_c = await sched.submit_job(
            auth_scope="local",
            raw_file_path=str(c_pdf),
            engine="cloud_mock",
            chunk_pages=2,
            allow_cloud=True,
        )
        for _ in range(50):
            if cloud_mock.remote_accepted_count >= 1:
                break
            await asyncio.sleep(0.02)
        await sched.cancel_job(auth_scope="local", job_id=sub_c["job_id"])
        await _wait_for_terminal(sched, "local", sub_c["job_id"])

        # Only chunk 0 (2 pages) was actually submitted upstream; chunk 1 (2 pages) was released
        probe_after_cancel = await sched.probe_backends()
        assert probe_after_cancel["cloud_budget"]["used_pages"] == 2

        # 3. Remaining 2/4 daily pages allow another 2-page cloud job to succeed
        ok_pdf = tmp_path / "imports" / "ok_cloud.pdf"
        _make_pdf(ok_pdf, 2)
        ok_pdf.write_bytes(ok_pdf.read_bytes() + b"\n%second")
        sub_ok = await sched.submit_job(
            auth_scope="local", raw_file_path=str(ok_pdf), engine="cloud_mock", allow_cloud=True
        )
        fin_ok = await _wait_for_terminal(sched, "local", sub_ok["job_id"])
        assert fin_ok["status"] == "completed"

        # 4. Repeated submission_timeout on local_mock trips its breaker (threshold=2)
        #    while never auto-retrying or failing over the unknown chunks themselves.
        for idx in range(2):
            u_pdf = tmp_path / "imports" / f"unk_{idx}.pdf"
            _make_pdf(u_pdf, 1)
            u_pdf.write_bytes(u_pdf.read_bytes() + f"\n%u{idx}".encode("ascii"))
            sub_u = await sched.submit_job(
                auth_scope="local", raw_file_path=str(u_pdf), engine="auto", allow_cloud=True
            )
            assert sub_u["engine"] == "local_mock"
            fin_u = await _wait_for_terminal(sched, "local", sub_u["job_id"])
            assert fin_u["status"] == "failed"
            assert fin_u["submission_unknown_count"] == 1
        assert sched.get_circuit_breaker("local_mock").state == "open"
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_process_chunk_safe_pre_submit_error_releases_half_open_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 200.0
    monkeypatch.setattr("ocr_orchestrator.pipeline.routing.time.monotonic", lambda: now)

    cfg = _make_hybrid_config(tmp_path, allow_cloud_default=False)
    local_mock = MockProvider("local_mock", egress_class="local")
    sched = JobScheduler(cfg, providers={"local_mock": local_mock}, use_process_pool=False)
    await sched.startup()
    try:
        cb = sched.get_circuit_breaker("local_mock")
        cb.record_failure()
        cb.record_failure()
        assert cb.state == "open"
        now += 120.0
        assert cb.state == "half_open"
        assert cb.allow_request() is True
        assert cb.allow_request() is False

        job, _ = sched._store.create_accepted_job(
            auth_scope="local",
            source_path="/imports/missing.pdf",
            params_hash="p-miss",
            engine_family="local_mock",
            allow_cloud=False,
        )
        chunk = sched._store.register_chunks(job.job_id, [(1, 1)])[0]
        await sched._process_chunk_safe(
            job.job_id,
            chunk,
            tmp_path / "does_not_exist.pdf",
            local_mock,
            "auto",
            "pipeline",
        )
        assert cb.allow_request() is True
    finally:
        await sched.shutdown()
