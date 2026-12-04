"""Contract, checkpoint, circuit-breaker & P0 invariant tests for `OpenAiVlmProvider`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from pypdf import PdfWriter

import ocr_orchestrator.providers.openai_vlm as openai_vlm_mod
from ocr_orchestrator.config import (
    OrchestratorConfig,
    ProviderConfig,
    RetryConfig,
    SecurityConfig,
    StorageConfig,
)
from ocr_orchestrator.models import PageStatus
from ocr_orchestrator.pipeline.artifacts import build_chunk_page_records
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.openai_vlm import OpenAiVlmProvider, _VlmTaskState


def _make_pdf(path: Path, pages: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    for i in range(pages):
        writer.add_blank_page(width=300 + i, height=400)
    with path.open("wb") as fh:
        writer.write(fh)


def test_openai_vlm_config_validation() -> None:
    with pytest.raises(ValidationError, match="https:// base_url"):
        ProviderConfig(
            kind="openai_vlm",
            egress_class="cloud",
            base_url="http://api.example.com/v1",
            model="gpt-4o",
            api_key_env="VLM_KEY",
        )
    with pytest.raises(ValidationError, match="credentials"):
        ProviderConfig(
            kind="openai_vlm",
            egress_class="local",
            base_url="http://user:pass@127.0.0.1:8001/v1",
            model="qwen-vl",
        )
    with pytest.raises(ValidationError, match="vlm_prompt"):
        ProviderConfig(
            kind="openai_vlm",
            egress_class="local",
            base_url="http://127.0.0.1:8000/v1",
            model="zai-org/GLM-OCR",
            vlm_prompt="   ",
        )


@pytest.mark.asyncio
async def test_openai_vlm_checkpoints_blank_unverified_and_hallucinated_images(
    tmp_path: Path,
) -> None:
    pdf = tmp_path / "chunk_0_1_3.pdf"
    _make_pdf(pdf, 3)
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen-vl"}]})
        if request.url.path == "/v1/chat/completions":
            call_count += 1
            if call_count == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "content": (
                                        "# Page 1\n\nText line\n\n![fake](images/fake_chart.png)"
                                    )
                                },
                            }
                        ]
                    },
                )
            if call_count == 2:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"finish_reason": "stop", "message": {"content": "[BLANK_PAGE]"}}
                        ]
                    },
                )
            # Page 3 truncated -> UNVERIFIED (not falsely blank or ok)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"content": [{"type": "text", "text": "cut off..."}]},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    cfg = ProviderConfig(
        kind="openai_vlm",
        egress_class="local",
        base_url="http://127.0.0.1:8001/v1",
        model="qwen-vl",
        vlm_page_concurrency=1,
    )
    cp_dir = tmp_path / "checkpoints"
    prov = OpenAiVlmProvider(
        "vlm_local", cfg, checkpoint_dir=cp_dir, transport=httpx.MockTransport(handler)
    )
    try:
        sub = await prov.submit_chunk(pdf)
        for _ in range(100):
            poll = await prov.poll_task(sub.remote_task_id)
            if poll.state != "running":
                break
            await asyncio.sleep(0.01)
        assert poll.state == "completed"
        assert poll.output is not None
        assert "![fake]" not in poll.output.markdown
        assert "[omitted-vlm-image: fake]" in poll.output.markdown

        # Verify PageRecord statuses strictly match P0 Invariant 4
        from ocr_orchestrator.models import ChunkRecord, ChunkStatus

        crec = ChunkRecord(
            chunk_id="c-1",
            job_id="j-1",
            chunk_index=0,
            page_start=1,
            page_end=3,
            status=ChunkStatus.RUNNING_REMOTE,
            current_generation=1,
            updated_at="2026-12-04T00:00:00Z",
        )
        records, _ = build_chunk_page_records(crec, poll.output.page_json)
        assert [r.status for r in records] == [
            PageStatus.OK,
            PageStatus.BLANK_PAGE,
            PageStatus.UNVERIFIED,
        ]

        # Re-submitting identical chunk skips HTTP calls for checkpointed pages 1 & 2,
        # re-calling only unverified page 3!
        before = call_count
        sub2 = await prov.submit_chunk(pdf)
        for _ in range(100):
            poll2 = await prov.poll_task(sub2.remote_task_id)
            if poll2.state != "running":
                break
            await asyncio.sleep(0.01)
        assert call_count - before == 1
    finally:
        await prov.aclose()


@pytest.mark.asyncio
async def test_openai_vlm_precheck_failure_trips_breaker_without_wasting_cloud_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_CLOUD_VLM_KEY", "sk-vlm-test")
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    src = imports / "doc.pdf"
    _make_pdf(src, 2)

    def down_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "upstream overloaded"})

    cfg = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports], allow_cloud_default=True),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        retry=RetryConfig(max_attempts=1, base_backoff_s=0.01, max_backoff_s=0.02),
        providers={
            "cloud_vlm": ProviderConfig(
                kind="openai_vlm",
                egress_class="cloud",
                base_url="https://api.vlm.example/v1",
                model="vlm-ocr",
                api_key_env="TEST_CLOUD_VLM_KEY",
                cost_per_page_usd=0.02,
                circuit_failure_threshold=1,
            )
        },
    )
    prov = OpenAiVlmProvider(
        "cloud_vlm",
        cfg.providers["cloud_vlm"],
        checkpoint_dir=tmp_path / "cp",
        transport=httpx.MockTransport(down_handler),
    )
    sched = JobScheduler(cfg, providers={"cloud_vlm": prov}, use_process_pool=False)
    await sched.startup()
    try:
        sub = await sched.submit_job(
            auth_scope="local", raw_file_path=str(src), engine="cloud_vlm", allow_cloud=True
        )
        for _ in range(100):
            st = sched.get_job_status(auth_scope="local", job_id=sub["job_id"])
            if st["status"] in ("failed", "partial", "completed"):
                break
            await asyncio.sleep(0.02)
        assert st["status"] == "failed"
        # Circuit breaker MUST open (unlike fake local submit success!) and cloud budget MUST be 0
        assert sched.get_circuit_breaker("cloud_vlm").state == "open"
        probe = await sched.probe_backends()
        assert probe["cloud_budget"]["used_pages"] == 0
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_openai_vlm_cloud_read_timeout_enters_observation_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_CLOUD_VLM_KEY", "sk-vlm-test")
    pdf = tmp_path / "one.pdf"
    _make_pdf(pdf, 1)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        raise httpx.ReadTimeout("timeout after sending image payload", request=request)

    cfg = ProviderConfig(
        kind="openai_vlm",
        egress_class="cloud",
        base_url="https://api.vlm.example/v1",
        model="vlm-ocr",
        api_key_env="TEST_CLOUD_VLM_KEY",
    )
    prov = OpenAiVlmProvider("cloud_vlm", cfg, transport=httpx.MockTransport(timeout_handler))
    try:
        sub = await prov.submit_chunk(pdf)
        for _ in range(100):
            poll = await prov.poll_task(sub.remote_task_id)
            if poll.state != "running":
                break
            await asyncio.sleep(0.01)
        assert poll.state == "observation_unavailable"
        # Restart / unknown task ID also safely maps to observation_unavailable
        restart_poll = await prov.poll_task("vlm-unknown-after-restart")
        assert restart_poll.state == "observation_unavailable"
    finally:
        await prov.aclose()


@pytest.mark.asyncio
async def test_openai_vlm_remediation_invariants_config_scope_connect_breaker_429_and_tasks_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_CLOUD_VLM_KEY", "sk-vlm-test")
    pdf = tmp_path / "two_pages.pdf"
    _make_pdf(pdf, 2)
    cp_dir = tmp_path / "cp"

    # 1. Config-scoped checkpoint invalidation across model/DPI change + content_filter UNVERIFIED
    calls = 0

    def switch_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "content_filter" if calls == 2 else "stop",
                        "message": {"content": "model text"},
                    }
                ]
            },
        )

    cfg1 = ProviderConfig(
        kind="openai_vlm",
        egress_class="local",
        base_url="http://127.0.0.1:8001/v1",
        model="model-a",
        vlm_render_dpi=150,
    )
    prov1 = OpenAiVlmProvider(
        "vlm_shared", cfg1, checkpoint_dir=cp_dir, transport=httpx.MockTransport(switch_handler)
    )
    try:
        sub1 = await prov1.submit_chunk(pdf)
        for _ in range(100):
            p1 = await prov1.poll_task(sub1.remote_task_id)
            if p1.state != "running":
                break
            await asyncio.sleep(0.01)
        assert p1.output is not None
        assert p1.output.page_json[1]["type"] == "vlm_unverified"
        first_calls = calls
        assert first_calls == 2
    finally:
        await prov1.aclose()

    # Different model under SAME provider name MUST NOT reuse stale model-a checkpoints!
    cfg2 = ProviderConfig(
        kind="openai_vlm",
        egress_class="local",
        base_url="http://127.0.0.1:8001/v1",
        model="model-b",
        vlm_render_dpi=200,
    )
    prov2 = OpenAiVlmProvider(
        "vlm_shared", cfg2, checkpoint_dir=cp_dir, transport=httpx.MockTransport(switch_handler)
    )
    try:
        sub2 = await prov2.submit_chunk(pdf)
        for _ in range(100):
            p2 = await prov2.poll_task(sub2.remote_task_id)
            if p2.state != "running":
                break
            await asyncio.sleep(0.01)
        assert calls > first_calls
    finally:
        await prov2.aclose()

    # 2. ConnectError on probe precheck -> retryable=True + opens CircuitBreaker
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    src = imports / "net_down.pdf"
    _make_pdf(src, 1)

    def net_down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    down_cfg = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "net.db",
            artifact_root=tmp_path / "art",
            staging_root=tmp_path / "stg",
        ),
        retry=RetryConfig(max_attempts=2, base_backoff_s=0.01, max_backoff_s=0.02),
        providers={
            "vlm_down": ProviderConfig(
                kind="openai_vlm",
                egress_class="local",
                base_url="http://127.0.0.1:8999/v1",
                model="qwen-vl",
                circuit_failure_threshold=2,
            )
        },
    )
    down_prov = OpenAiVlmProvider(
        "vlm_down", down_cfg.providers["vlm_down"], transport=httpx.MockTransport(net_down)
    )
    sched = JobScheduler(down_cfg, providers={"vlm_down": down_prov}, use_process_pool=False)
    await sched.startup()
    try:
        sub_d = await sched.submit_job(
            auth_scope="local", raw_file_path=str(src), engine="vlm_down"
        )
        for _ in range(100):
            st_d = sched.get_job_status(auth_scope="local", job_id=sub_d["job_id"])
            if st_d["status"] in ("failed", "partial", "completed"):
                break
            await asyncio.sleep(0.02)
        assert st_d["status"] == "failed"
        assert sched.get_circuit_breaker("vlm_down").state == "open"
    finally:
        await sched.shutdown()

    # 3. Cloud HTTP 429 retries uncheckpointed page cleanly (never frozen in NEEDS_DECISION)
    cloud_attempts = 0

    def rl_handler(request: httpx.Request) -> httpx.Response:
        nonlocal cloud_attempts
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        cloud_attempts += 1
        if cloud_attempts == 1:
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"content": "ok1"}}]},
            )
        if cloud_attempts == 2:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "ok2"}}]},
        )

    rl_cfg = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports], allow_cloud_default=True),
        storage=StorageConfig(
            db_path=tmp_path / "rl_data" / "rl.db",
            artifact_root=tmp_path / "rl_art",
            staging_root=tmp_path / "rl_stg",
        ),
        retry=RetryConfig(max_attempts=2, base_backoff_s=0.01, max_backoff_s=0.02),
        providers={
            "cloud_rl": ProviderConfig(
                kind="openai_vlm",
                egress_class="cloud",
                base_url="https://api.vlm.example/v1",
                model="vlm-ocr",
                api_key_env="TEST_CLOUD_VLM_KEY",
                vlm_page_concurrency=1,
            )
        },
    )
    rl_src = imports / "two_rl.pdf"
    _make_pdf(rl_src, 2)
    rl_prov = OpenAiVlmProvider(
        "cloud_rl",
        rl_cfg.providers["cloud_rl"],
        checkpoint_dir=tmp_path / "rl_cp",
        transport=httpx.MockTransport(rl_handler),
    )
    sched_rl = JobScheduler(rl_cfg, providers={"cloud_rl": rl_prov}, use_process_pool=False)
    await sched_rl.startup()
    try:
        sub_rl = await sched_rl.submit_job(
            auth_scope="local", raw_file_path=str(rl_src), engine="cloud_rl", allow_cloud=True
        )
        for _ in range(150):
            st_rl = sched_rl.get_job_status(auth_scope="local", job_id=sub_rl["job_id"])
            if st_rl["status"] in ("completed", "partial", "failed"):
                break
            await asyncio.sleep(0.02)
        assert st_rl["status"] == "completed"
        # Page 1 cached on attempt 1; attempt 2 only retried page 2 -> 3 total chat calls (not 4)
        assert cloud_attempts == 3
    finally:
        await sched_rl.shutdown()

    # 4. MAX_RETAINED_VLM_TASKS eviction preserves in-flight tasks and drops oldest completed tasks
    monkeypatch.setattr(openai_vlm_mod, "MAX_RETAINED_VLM_TASKS", 2)
    cap_pdf = tmp_path / "cap.pdf"
    _make_pdf(cap_pdf, 1)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]},
        )

    cap_prov = OpenAiVlmProvider(
        "vlm_cap",
        ProviderConfig(
            kind="openai_vlm",
            egress_class="local",
            base_url="http://127.0.0.1:8001/v1",
            model="qwen-vl",
        ),
        transport=httpx.MockTransport(ok_handler),
    )
    try:
        async def _submit_and_wait() -> str:
            sub = await cap_prov.submit_chunk(cap_pdf)
            for _ in range(100):
                st = await cap_prov.poll_task(sub.remote_task_id)
                if st.state != "running":
                    break
                await asyncio.sleep(0.01)
            assert st.state == "completed"
            return sub.remote_task_id

        tid1 = await _submit_and_wait()
        tid2 = await _submit_and_wait()
        assert len(cap_prov._tasks) == 2

        tid3 = await _submit_and_wait()
        assert len(cap_prov._tasks) == 2
        assert tid1 not in cap_prov._tasks
        assert tid2 in cap_prov._tasks
        assert tid3 in cap_prov._tasks
        assert (await cap_prov.poll_task(tid1)).state == "observation_unavailable"

        cap_prov._tasks["vlm-active"] = _VlmTaskState(task_id="vlm-active")
        tid4 = await _submit_and_wait()
        assert "vlm-active" in cap_prov._tasks
        assert tid4 in cap_prov._tasks
        assert tid2 not in cap_prov._tasks and tid3 not in cap_prov._tasks
        assert len(cap_prov._tasks) == 2
    finally:
        await cap_prov.aclose()


@pytest.mark.asyncio
async def test_deferred_breaker_releases_half_open_probe_when_mark_remote_accepted_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    src = imports / "probe_race.pdf"
    _make_pdf(src, 1)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]},
        )

    cfg = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "probe.db",
            artifact_root=tmp_path / "art",
            staging_root=tmp_path / "stg",
        ),
        retry=RetryConfig(max_attempts=1, base_backoff_s=0.01, max_backoff_s=0.02),
        providers={
            "vlm_probe": ProviderConfig(
                kind="openai_vlm",
                egress_class="local",
                base_url="http://127.0.0.1:8001/v1",
                model="qwen-vl",
                circuit_failure_threshold=1,
                circuit_cooldown_s=0.1,
            )
        },
    )
    prov = OpenAiVlmProvider(
        "vlm_probe", cfg.providers["vlm_probe"], transport=httpx.MockTransport(ok_handler)
    )
    sched = JobScheduler(cfg, providers={"vlm_probe": prov}, use_process_pool=False)
    await sched.startup()
    try:
        breaker = sched.get_circuit_breaker("vlm_probe")
        breaker.record_failure()
        assert breaker.state == "open"
        await asyncio.sleep(0.15)
        assert breaker.state == "half_open"

        monkeypatch.setattr(sched._store, "mark_remote_accepted", lambda **kwargs: False)
        await sched.submit_job(auth_scope="local", raw_file_path=str(src), engine="vlm_probe")
        await asyncio.gather(*list(sched._job_tasks.values()), return_exceptions=True)

        assert breaker.state == "half_open"
        assert breaker.allow_request() is True
    finally:
        await sched.shutdown()


@pytest.mark.asyncio
async def test_openai_vlm_custom_prompt_image_first_and_fingerprint_invalidation(
    tmp_path: Path,
) -> None:
    pdf = tmp_path / "glm_page.pdf"
    _make_pdf(pdf, 1)
    cp_dir = tmp_path / "glm_cp"
    captured_contents: list[list[dict[str, object]]] = []

    def glm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        payload = json.loads(request.content.decode("utf-8"))
        captured_contents.append(payload["messages"][0]["content"])
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "GLM text"}}]},
        )

    cfg1 = ProviderConfig(
        kind="openai_vlm",
        egress_class="local",
        base_url="http://127.0.0.1:8000/v1",
        model="zai-org/GLM-OCR",
        vlm_prompt="Text Recognition:",
        vlm_image_first=True,
    )
    prov1 = OpenAiVlmProvider(
        "glm_ocr", cfg1, checkpoint_dir=cp_dir, transport=httpx.MockTransport(glm_handler)
    )
    try:
        sub1 = await prov1.submit_chunk(pdf)
        for _ in range(100):
            p1 = await prov1.poll_task(sub1.remote_task_id)
            if p1.state != "running":
                break
            await asyncio.sleep(0.01)
        assert p1.state == "completed"
        assert len(captured_contents) == 1
        assert captured_contents[0][0]["type"] == "image_url"
        assert captured_contents[0][1] == {"type": "text", "text": "Text Recognition:"}
    finally:
        await prov1.aclose()

    # Different prompt under SAME provider name and checkpoint_dir MUST miss checkpoint cache
    cfg2 = ProviderConfig(
        kind="openai_vlm",
        egress_class="local",
        base_url="http://127.0.0.1:8000/v1",
        model="zai-org/GLM-OCR",
        vlm_prompt="Table Recognition:",
        vlm_image_first=True,
    )
    prov2 = OpenAiVlmProvider(
        "glm_ocr", cfg2, checkpoint_dir=cp_dir, transport=httpx.MockTransport(glm_handler)
    )
    try:
        sub2 = await prov2.submit_chunk(pdf)
        for _ in range(100):
            p2 = await prov2.poll_task(sub2.remote_task_id)
            if p2.state != "running":
                break
            await asyncio.sleep(0.01)
        assert p2.state == "completed"
        assert len(captured_contents) == 2
        assert captured_contents[1][1] == {"type": "text", "text": "Table Recognition:"}
    finally:
        await prov2.aclose()

    # JobScheduler params_hash distinguishes changing vlm_prompt / vlm_image_first on shared DB
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    doc = imports / "shared.pdf"
    _make_pdf(doc, 1)
    shared_storage = StorageConfig(
        db_path=tmp_path / "data" / "shared.db",
        artifact_root=tmp_path / "art",
        staging_root=tmp_path / "stg",
    )

    cfg_a = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=shared_storage,
        providers={"glm_ocr": cfg1},
    )
    sched_a = JobScheduler(
        cfg_a,
        providers={
            "glm_ocr": OpenAiVlmProvider(
                "glm_ocr", cfg1, transport=httpx.MockTransport(glm_handler)
            )
        },
        use_process_pool=False,
    )
    await sched_a.startup()
    try:
        job_a = await sched_a.submit_job(
            auth_scope="local", raw_file_path=str(doc), engine="glm_ocr"
        )
        await asyncio.gather(*list(sched_a._job_tasks.values()), return_exceptions=True)
    finally:
        await sched_a.shutdown()

    cfg_b = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=shared_storage,
        providers={"glm_ocr": cfg2},
    )
    sched_b = JobScheduler(
        cfg_b,
        providers={
            "glm_ocr": OpenAiVlmProvider(
                "glm_ocr", cfg2, transport=httpx.MockTransport(glm_handler)
            )
        },
        use_process_pool=False,
    )
    await sched_b.startup()
    try:
        job_b = await sched_b.submit_job(
            auth_scope="local", raw_file_path=str(doc), engine="glm_ocr"
        )
        await asyncio.gather(*list(sched_b._job_tasks.values()), return_exceptions=True)
        assert job_b["job_id"] != job_a["job_id"]
    finally:
        await sched_b.shutdown()
