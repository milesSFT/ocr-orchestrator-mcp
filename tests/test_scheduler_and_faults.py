"""Failure-evidence scheduler tests: unknown-safety, cancel barriers, restart, dedup, UTF-8."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

import pytest
from pypdf import PdfWriter

from ocr_orchestrator.config import (
    OrchestratorConfig,
    PathAccessDeniedError,
    ProviderConfig,
    RetryConfig,
    SecurityConfig,
    StorageConfig,
)
from ocr_orchestrator.models import ChunkStatus, JobStatus
from ocr_orchestrator.pipeline.artifacts import chunk_publish_dir, stage_chunk_artifact
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockFaultScript, MockProvider
from ocr_orchestrator.store import SqliteJobStore


def _make_pdf(path: Path, pages: int, *, width: int = 300, height: int = 400) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=width, height=height)
    with path.open("wb") as fh:
        writer.write(fh)


def _make_config(
    tmp_path: Path, *, max_attempts: int = 2, allow_cloud_default: bool = False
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
        retry=RetryConfig(max_attempts=max_attempts, base_backoff_s=0.01, max_backoff_s=0.03),
        providers={
            "mock": ProviderConfig(
                kind="mock",
                egress_class="local",
                concurrency_slots=2,
                poll_interval_s=0.01,
            )
        },
    )


async def _wait_for_terminal(scheduler: JobScheduler, auth_scope: str, job_id: str) -> dict:
    for _ in range(150):
        st = scheduler.get_job_status(auth_scope=auth_scope, job_id=job_id)
        if st["status"] in {"completed", "partial", "failed", "canceled"}:
            return st
        await asyncio.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach terminal state in time")


@pytest.mark.asyncio
async def test_scheduler_normal_multi_chunk_and_utf8_streaming_pagination(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    src = tmp_path / "imports" / "sample.pdf"
    shutil.copy2("data/samples/phase0_sample.pdf", src)

    mock = MockProvider("mock", script=MockFaultScript(behaviors={1: ["blank_page"]}))
    sched = JobScheduler(cfg, providers={"mock": mock}, use_process_pool=True)
    await sched.startup()
    try:
        probe = await sched.probe_backends()
        assert probe["default_engine"] == "mock"
        assert probe["backends"][0]["available_slots"] == 2

        insp = await sched.inspect_document(str(src))
        assert insp["page_count"] == 2

        sub = await sched.submit_job(auth_scope="scope-a", raw_file_path=str(src), chunk_pages=1)
        assert sub["status"] == "accepted"

        final = await _wait_for_terminal(sched, "scope-a", sub["job_id"])
        assert final["status"] == "completed"
        assert final["structural_passed"] is True
        assert final["delivery_passed"] is True
        assert final["total_chunks"] == 2

        # Write mixed ASCII + Chinese + emoji into result_md to prove boundary-safe streaming
        mixed_text = "Header 第1条 合同条款 🎉✅ 结尾End!\n"
        md_path = Path(final["result_md_path"])
        md_path.write_bytes(mixed_text.encode("utf-8"))

        with pytest.raises(ValueError, match="limit"):
            sched.read_result(auth_scope="scope-a", job_id=sub["job_id"], offset=0, limit=1)

        reassembled = []
        offset = 0
        while True:
            page = sched.read_result(
                auth_scope="scope-a", job_id=sub["job_id"], offset=offset, limit=7
            )
            assert "\ufffd" not in page["content"]
            assert len(page["content"].encode("utf-8")) <= 7
            reassembled.append(page["content"])
            if page["eof"]:
                break
            assert page["next_offset"] > offset
            offset = page["next_offset"]
        assert "".join(reassembled) == mixed_text

        with pytest.raises(KeyError):
            sched.read_result(auth_scope="scope-b", job_id=sub["job_id"])
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_scheduler_enforces_post_once_for_unknown_and_observation_failures(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, max_attempts=2)
    pdf = tmp_path / "imports" / "three_chunks.pdf"
    _make_pdf(pdf, 3)

    # Chunk 0: ambiguous_5xx -> MUST stop at 1 submit attempt -> SUBMISSION_UNKNOWN
    # Chunk 1: pre_send_connect_error -> retried up to max_attempts=2 -> FAILED_PERMANENT
    # Chunk 2: poll_observation_error -> MUST NOT POST a second time -> NEEDS_DECISION
    script = MockFaultScript(
        behaviors={
            0: ["ambiguous_5xx"],
            1: ["pre_send_connect_error", "pre_send_connect_error", "ok"],
            2: ["poll_observation_error"],
        }
    )
    mock = MockProvider("mock", script=script)
    store = SqliteJobStore(cfg.storage.db_path)
    sched = JobScheduler(cfg, store=store, providers={"mock": mock}, use_process_pool=False)
    await sched.startup()
    try:
        sub = await sched.submit_job(auth_scope="local", raw_file_path=str(pdf), chunk_pages=1)
        final = await _wait_for_terminal(sched, "local", sub["job_id"])
        assert final["status"] == "failed"
        assert final["submission_unknown_count"] == 1
        assert final["needs_decision_count"] == 1
        # 1 + 2 + 1 = 4 submit_calls total (NEVER retried chunk 0 or chunk 2!)
        assert mock.submit_calls == 4

        chunks = store.get_chunks(sub["job_id"])
        by_idx = {c.chunk_index: c for c in chunks}
        assert by_idx[0].status == ChunkStatus.SUBMISSION_UNKNOWN
        assert len(store.get_attempts(by_idx[0].chunk_id)) == 1
        assert by_idx[1].status == ChunkStatus.FAILED_PERMANENT
        assert len(store.get_attempts(by_idx[1].chunk_id)) == 2
        assert by_idx[2].status == ChunkStatus.NEEDS_DECISION
        assert by_idx[2].remote_task_id is not None
        assert len(store.get_attempts(by_idx[2].chunk_id)) == 1
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_cancel_barrier_blocks_late_poll_and_protects_terminal_jobs(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    pdf = tmp_path / "imports" / "barrier.pdf"
    _make_pdf(pdf, 2)

    entered = asyncio.Event()
    release = asyncio.Event()
    script = MockFaultScript(
        behaviors={0: ["submission_timeout"], 1: ["ok"]},
        on_poll_entered=entered,
        poll_release_event=release,
    )
    mock = MockProvider("mock", script=script)
    store = SqliteJobStore(cfg.storage.db_path)
    sched = JobScheduler(cfg, store=store, providers={"mock": mock}, use_process_pool=False)
    await sched.startup()
    try:
        sub = await sched.submit_job(auth_scope="local", raw_file_path=str(pdf), chunk_pages=1)
        await asyncio.wait_for(entered.wait(), timeout=3.0)
        for _ in range(50):
            cur = {c.chunk_index: c.status for c in store.get_chunks(sub["job_id"])}
            if (
                cur.get(0) == ChunkStatus.SUBMISSION_UNKNOWN
                and cur.get(1) == ChunkStatus.RUNNING_REMOTE
            ):
                break
            await asyncio.sleep(0.01)

        cancel_res = await sched.cancel_job(auth_scope="local", job_id=sub["job_id"])
        assert cancel_res["status"] == JobStatus.CANCELED.value
        release.set()
        await asyncio.sleep(0.05)

        chunks = {c.chunk_index: c for c in store.get_chunks(sub["job_id"])}
        assert chunks[0].status == ChunkStatus.SUBMISSION_UNKNOWN
        assert chunks[1].status == ChunkStatus.CANCELED
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_graceful_shutdown_and_job_unit_restart_recovery(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    pdf = tmp_path / "imports" / "restart.pdf"
    _make_pdf(pdf, 2)

    entered = asyncio.Event()
    never_release = asyncio.Event()
    mock1 = MockProvider(
        "mock",
        script=MockFaultScript(on_poll_entered=entered, poll_release_event=never_release),
    )
    store1 = SqliteJobStore(cfg.storage.db_path)
    sched1 = JobScheduler(cfg, store=store1, providers={"mock": mock1}, use_process_pool=False)
    await sched1.startup()
    sub = await sched1.submit_job(auth_scope="local", raw_file_path=str(pdf), chunk_pages=1)
    await asyncio.wait_for(entered.wait(), timeout=3.0)
    for _ in range(50):
        cur = store1.get_chunks(sub["job_id"])
        if len(cur) == 2 and all(
            c.status == ChunkStatus.RUNNING_REMOTE and c.remote_task_id for c in cur
        ):
            break
        await asyncio.sleep(0.01)

    await sched1.shutdown()
    job_mid = store1.get_job_internal(sub["job_id"])
    assert job_mid is not None
    assert job_mid.status == JobStatus.RUNNING

    mock2 = MockProvider("mock", script=MockFaultScript(poll_delay_s=0.01))
    mock2._tasks = {tid: (out, 0.0, beh) for tid, (out, _, beh) in mock1._tasks.items()}
    store2 = SqliteJobStore(cfg.storage.db_path)
    sched2 = JobScheduler(cfg, store=store2, providers={"mock": mock2}, use_process_pool=False)
    summary1 = await sched2.startup()
    summary2 = await sched2.startup()
    assert summary1 == summary2
    try:
        final = await _wait_for_terminal(sched2, "local", sub["job_id"])
        assert final["status"] == "completed"
        assert mock2.submit_calls == 0
    finally:
        await sched2.shutdown()


@pytest.mark.asyncio
async def test_submit_job_content_dedup_alias_and_missing_page_gate(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    doc = tmp_path / "imports" / "mutable.pdf"
    _make_pdf(doc, 1)

    mock = MockProvider("mock")
    sched = JobScheduler(cfg, providers={"mock": mock}, use_process_pool=False)
    await sched.startup()
    try:
        sub1 = await sched.submit_job(auth_scope="scope-x", raw_file_path=str(doc), chunk_pages=1)
        f1 = await _wait_for_terminal(sched, "scope-x", sub1["job_id"])
        assert f1["status"] == "completed"

        sub_dup = await sched.submit_job(
            auth_scope="scope-x", raw_file_path=str(doc), chunk_pages=1
        )
        f_dup = await _wait_for_terminal(sched, "scope-x", sub_dup["job_id"])
        assert f_dup["aliased"] is True
        assert f_dup["canonical_job_id"] == sub1["job_id"]
        assert f_dup["status"] == "completed"
        c_alias = await sched.cancel_job(auth_scope="scope-x", job_id=sub_dup["job_id"])
        assert c_alias["aliased_cancel"] is True
        st1 = sched.get_job_status(auth_scope="scope-x", job_id=sub1["job_id"])
        assert st1["status"] == "completed"

        # Modify ONLY PDF content at the SAME path with IDENTICAL params -> distinct job runs!
        _make_pdf(doc, 1, width=500, height=600)
        sub2 = await sched.submit_job(auth_scope="scope-x", raw_file_path=str(doc), chunk_pages=1)
        assert sub2["job_id"] != sub1["job_id"]
        f2 = await _wait_for_terminal(sched, "scope-x", sub2["job_id"])
        assert f2["aliased"] is False
        assert f2["expected_pages"] == 1
        assert f2["status"] == "completed"

        # Missing page in committed chunk MUST land in PARTIAL with structural_passed=False
        missing_pdf = tmp_path / "imports" / "missing.pdf"
        _make_pdf(missing_pdf, 3)
        mock._script.behaviors[0] = ["missing_page"]
        sub_miss = await sched.submit_job(
            auth_scope="scope-miss", raw_file_path=str(missing_pdf), chunk_pages=3
        )
        f_miss = await _wait_for_terminal(sched, "scope-miss", sub_miss["job_id"])
        assert f_miss["status"] == "partial"
        assert f_miss["structural_passed"] is False
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_egress_class_enforcement_rejects_unclassified_and_disallowed_cloud(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, allow_cloud_default=True)
    pdf = tmp_path / "imports" / "secret.pdf"
    _make_pdf(pdf, 1)

    unclassified = MockProvider("unclassified_prov", egress_class="unclassified")
    cloud_only = MockProvider("cloud_prov", egress_class="cloud")
    sched = JobScheduler(
        cfg,
        providers={"unclassified_prov": unclassified, "cloud_prov": cloud_only},
        use_process_pool=False,
    )
    await sched.startup()
    try:
        with pytest.raises(PathAccessDeniedError, match="unclassified"):
            await sched.submit_job(
                auth_scope="local", raw_file_path=str(pdf), engine="unclassified_prov"
            )
        with pytest.raises(PathAccessDeniedError, match="Cloud egress"):
            await sched.submit_job(
                auth_scope="local",
                raw_file_path=str(pdf),
                engine="cloud_prov",
                allow_cloud=False,
            )
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_staging_rename_after_cas_before_recovery_zero_remote_calls(tmp_path: Path) -> None:
    """Group 1: Crash after rename (`stage -> publish`) & before CAS recovers with 0 POSTs."""
    cfg = _make_config(tmp_path)
    pdf = tmp_path / "imports" / "crash_post_rename.pdf"
    _make_pdf(pdf, 1)

    store = SqliteJobStore(cfg.storage.db_path)
    store.init_schema()
    job, _ = store.create_accepted_job(
        auth_scope="local",
        source_path=str(pdf),
        params_hash="p-crash",
        engine_family="mock",
        allow_cloud=False,
        chunk_pages=1,
        provider_target="mock:mock",
    )
    store.finalize_job_snapshot(
        job_id=job.job_id,
        source_sha256="sha-crash",
        snapshot_path=str(pdf),
        expected_pages=1,
    )
    chunks = store.register_chunks(job.job_id, [(1, 1, str(pdf))])
    chunk = chunks[0]
    att = store.begin_attempt(chunk_id=chunk.chunk_id, provider_name="mock", request_digest="req")
    assert att is not None
    assert store.mark_remote_accepted(
        attempt_id=att.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att.generation,
        remote_task_id="remote-dead",
    )

    stage_dir, art_sha = stage_chunk_artifact(
        artifact_root=cfg.storage.artifact_root,
        job_id=job.job_id,
        chunk=chunk,
        attempt_id=att.attempt_id,
        generation=att.generation,
        markdown="Recovered OCR markdown text",
        page_json=[{"type": "text", "text": "Recovered OCR markdown text", "page_idx": 0}],
    )
    pub_dir = chunk_publish_dir(
        cfg.storage.artifact_root,
        job.job_id,
        chunk.chunk_index,
        att.generation,
        att.attempt_id,
    )
    assert store.record_staging_intent(
        attempt_id=att.attempt_id,
        chunk_id=chunk.chunk_id,
        generation=att.generation,
        staged_path=str(stage_dir),
        staged_sha256=art_sha,
        staged_publish_path=str(pub_dir),
    )
    pub_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage_dir, pub_dir)
    assert not stage_dir.exists()

    offline_mock = MockProvider(
        "mock", script=MockFaultScript(healthy=False, behaviors={0: ["poll_observation_error"]})
    )
    sched = JobScheduler(cfg, store=store, providers={"mock": offline_mock}, use_process_pool=False)
    await sched.startup()
    try:
        final = await _wait_for_terminal(sched, "local", job.job_id)
        assert final["status"] == "completed"
        assert final["structural_passed"] is True
        assert final["delivery_passed"] is True
        assert offline_mock.submit_calls == 0
        c_after = store.get_chunks(job.job_id)[0]
        assert c_after.status == ChunkStatus.COMMITTED
        assert c_after.artifact_sha256 == art_sha
        assert (
            Path(final["result_md_path"]).read_text(encoding="utf-8").strip()
            == "Recovered OCR markdown text"
        )
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_cancel_vs_finalize_arbitration_and_coalesced_cancels(tmp_path: Path) -> None:
    """Group 2: Prove bidirectional cancel vs finalize arbitration & single remote cancel."""
    cfg = _make_config(tmp_path)
    store = SqliteJobStore(cfg.storage.db_path)
    store.init_schema()

    j_cancel_wins, _ = store.create_or_attach_job(
        auth_scope="local",
        source_path="a.pdf",
        source_sha256="s1",
        params_hash="p1",
        engine_family="mock",
        allow_cloud=False,
    )
    store.finalize_job_snapshot(
        job_id=j_cancel_wins.job_id,
        source_sha256="s1",
        snapshot_path="a.pdf",
        expected_pages=1,
    )
    assert store.claim_verifying(j_cancel_wins.job_id) is True
    _, req_ok, _ = store.request_job_cancel(j_cancel_wins.job_id, auth_scope="local")
    assert req_ok is True
    assert (
        store.commit_job_finalized(
            j_cancel_wins.job_id,
            JobStatus.COMPLETED,
            result_dir="r",
            result_md_path="r/m.md",
            page_manifest_path="r/p.json",
            qa_summary_path="r/q.json",
            structural_passed=True,
            delivery_passed=True,
        )
        is False
    )
    auth_after_cancel = store.commit_job_canceled(
        j_cancel_wins.job_id, error_detail="Canceled won"
    )
    assert auth_after_cancel.status == JobStatus.CANCELED

    j_fin_wins, _ = store.create_or_attach_job(
        auth_scope="local",
        source_path="b.pdf",
        source_sha256="s2",
        params_hash="p2",
        engine_family="mock",
        allow_cloud=False,
    )
    store.finalize_job_snapshot(
        job_id=j_fin_wins.job_id,
        source_sha256="s2",
        snapshot_path="b.pdf",
        expected_pages=1,
    )
    assert store.claim_verifying(j_fin_wins.job_id) is True
    assert (
        store.commit_job_finalized(
            j_fin_wins.job_id,
            JobStatus.COMPLETED,
            result_dir="r",
            result_md_path="r/m.md",
            page_manifest_path="r/p.json",
            qa_summary_path="r/q.json",
            structural_passed=True,
            delivery_passed=True,
        )
        is True
    )
    assert (
        store.commit_job_canceled(j_fin_wins.job_id, error_detail="late").status
        == JobStatus.COMPLETED
    )

    entered = asyncio.Event()
    never_release = asyncio.Event()
    mock = MockProvider(
        "mock",
        script=MockFaultScript(on_poll_entered=entered, poll_release_event=never_release),
    )
    sched = JobScheduler(cfg, store=store, providers={"mock": mock}, use_process_pool=False)
    await sched.startup()
    try:
        pdf = tmp_path / "imports" / "concurrent_cancel.pdf"
        _make_pdf(pdf, 1)
        sub = await sched.submit_job(auth_scope="local", raw_file_path=str(pdf), chunk_pages=1)
        await asyncio.wait_for(entered.wait(), timeout=3.0)
        res1, res2 = await asyncio.gather(
            sched.cancel_job(auth_scope="local", job_id=sub["job_id"]),
            sched.cancel_job(auth_scope="local", job_id=sub["job_id"]),
        )
        assert res1["status"] == JobStatus.CANCELED.value
        assert res2["status"] == JobStatus.CANCELED.value
        assert len(mock.canceled_task_ids) == 1
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_recovery_egress_recheck_and_cancel_target_mismatch(tmp_path: Path) -> None:
    """Group 3: Tightened cloud policy blocks recovery POST; changed target blocks remote cancel."""
    denied_dir = tmp_path / "imports" / "restricted"
    denied_dir.mkdir(parents=True, exist_ok=True)
    doc = denied_dir / "doc.pdf"
    _make_pdf(doc, 1)

    cfg_allow = _make_config(tmp_path, allow_cloud_default=True)
    store = SqliteJobStore(cfg_allow.storage.db_path)
    store.init_schema()
    cloud_job, _ = store.create_accepted_job(
        auth_scope="local",
        source_path=str(doc),
        params_hash="p-cloud",
        engine_family="cloud_prov",
        allow_cloud=True,
        chunk_pages=1,
        provider_target="mock:cloud_prov",
    )
    store.finalize_job_snapshot(
        job_id=cloud_job.job_id,
        source_sha256="sha-c",
        snapshot_path=str(doc),
        expected_pages=1,
    )
    store.register_chunks(cloud_job.job_id, [(1, 1, str(doc))])

    cfg_tight = _make_config(tmp_path, allow_cloud_default=True)
    cfg_tight.security.cloud_denied_roots = [denied_dir]
    cloud_mock = MockProvider("cloud_prov", egress_class="cloud")
    sched_tight = JobScheduler(
        cfg_tight, store=store, providers={"cloud_prov": cloud_mock}, use_process_pool=False
    )
    await sched_tight.startup()
    try:
        final = await _wait_for_terminal(sched_tight, "local", cloud_job.job_id)
        assert final["status"] == "failed"
        assert cloud_mock.submit_calls == 0
    finally:
        await sched_tight.shutdown()

    cancel_job, _ = store.create_accepted_job(
        auth_scope="local",
        source_path=str(doc),
        params_hash="p-target",
        engine_family="mock",
        allow_cloud=False,
        chunk_pages=1,
        provider_target="http://old-tianshu.local:8000",
    )
    store.finalize_job_snapshot(
        job_id=cancel_job.job_id,
        source_sha256="sha-t",
        snapshot_path=str(doc),
        expected_pages=1,
    )
    c_target = store.register_chunks(cancel_job.job_id, [(1, 1, str(doc))])[0]
    att_t = store.begin_attempt(
        chunk_id=c_target.chunk_id, provider_name="mock", request_digest="d"
    )
    assert att_t is not None
    store.mark_remote_accepted(
        attempt_id=att_t.attempt_id,
        chunk_id=c_target.chunk_id,
        generation=att_t.generation,
        remote_task_id="foreign-id-1",
    )
    store.request_job_cancel(cancel_job.job_id, auth_scope="local")

    new_mock = MockProvider("mock")
    sched_cancel = JobScheduler(
        cfg_allow, store=store, providers={"mock": new_mock}, use_process_pool=False
    )
    await sched_cancel.startup()
    try:
        final_c = await _wait_for_terminal(sched_cancel, "local", cancel_job.job_id)
        assert final_c["status"] == "canceled"
        assert new_mock.canceled_task_ids == []
        c_row = store.get_chunks(cancel_job.job_id)[0]
        assert c_row.status == ChunkStatus.NEEDS_DECISION
        assert c_row.remote_cancel_state == "target_mismatch"
    finally:
        await sched_cancel.shutdown()


@pytest.mark.asyncio
async def test_inspect_cloud_flags_and_all_blank_pdf_completes(tmp_path: Path) -> None:
    """Group 4b: Inspect reports override flag accurately; legitimate all-blank PDF completes."""
    cfg = _make_config(tmp_path, allow_cloud_default=False)
    cfg.security.allow_job_cloud_override = True
    doc = tmp_path / "imports" / "blank_only.pdf"
    _make_pdf(doc, 1)

    mock = MockProvider("mock", script=MockFaultScript(behaviors={0: ["blank_page"]}))
    sched = JobScheduler(cfg, providers={"mock": mock}, use_process_pool=False)
    await sched.startup()
    try:
        insp = await sched.inspect_document(str(doc))
        assert insp["cloud_allowed_by_default"] is False
        assert insp["cloud_allowed_with_override"] is True

        sub = await sched.submit_job(auth_scope="local", raw_file_path=str(doc), chunk_pages=1)
        final = await _wait_for_terminal(sched, "local", sub["job_id"])
        assert final["status"] == "completed"
        assert final["structural_passed"] is True
        assert final["delivery_passed"] is True
    finally:
        await sched.shutdown()
