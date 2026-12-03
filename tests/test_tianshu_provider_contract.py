"""Contract & safety boundary tests for MineruTianshuProvider against Phase 0 fixtures."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from ocr_orchestrator.config import ProviderConfig
from ocr_orchestrator.providers import (
    MineruTianshuProvider,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
)


@pytest.mark.asyncio
async def test_tianshu_provider_login_submit_poll_and_cancel_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_TIANSHU_PW", "s3cr3t")
    seen: list[tuple[str, str]] = []
    poll_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_calls
        seen.append((request.method, str(request.url.path)))

        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/api/v1/auth/login":
            return httpx.Response(
                200, json={"access_token": "jwt-1", "token_type": "bearer", "expires_in": 3600}
            )
        if request.url.path == "/api/v1/queue/stats":
            assert request.headers.get("Authorization") == "Bearer jwt-1"
            return httpx.Response(200, json={"success": True, "total": 1})
        if request.url.path == "/api/v1/tasks/submit":
            body_text = request.content.decode("latin1")
            assert 'name="method"' in body_text
            assert 'name="parse_method"' not in body_text
            return httpx.Response(
                200, json={"success": True, "task_id": "t-123", "status": "pending"}
            )
        if request.url.path == "/api/v1/tasks/t-123":
            poll_calls += 1
            assert request.url.query == b"format=both"
            if poll_calls == 1:
                return httpx.Response(200, json={"status": "processing"})
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "result_path": "/app/data/output/job1",
                    "data": {
                        "content": "# Header\n\n![img](/api/v1/files/output/job1/images/a.png)",
                        "json_content": [{"type": "text", "text": "Header", "page_idx": 0}],
                    },
                },
            )
        if request.url.path == "/api/v1/files/output/job1/images/a.png":
            return httpx.Response(200, content=b"PNGDATA", headers={"content-type": "image/png"})
        if request.url.path == "/api/v1/tasks/t-123/cancel":
            return httpx.Response(200, json={"success": True, "message": "Task cancelled"})
        return httpx.Response(404)

    cfg = ProviderConfig(
        kind="mineru_tianshu_rest",
        egress_class="local",
        base_url="http://tianshu.local:8000",
        username="admin",
        password_env="TEST_TIANSHU_PW",
    )
    prov = MineruTianshuProvider("mineru_tianshu", cfg, transport=httpx.MockTransport(handler))
    try:
        probe = await prov.probe()
        assert probe.available is True
        assert probe.authenticated is True
        assert probe.queue_depth == 1

        sub = await prov.submit_chunk(Path("data/samples/phase0_sample.pdf"))
        assert sub.remote_task_id == "t-123"

        p1 = await prov.poll_task("t-123")
        assert p1.state == "running"
        p2 = await prov.poll_task("t-123")
        assert p2.state == "completed"
        assert p2.output is not None
        assert "images/a.png" in p2.output.markdown
        assert p2.output.images == {"images/a.png": b"PNGDATA"}
        cres = await prov.cancel_task("t-123")
        assert cres.request_sent is True
        assert cres.upstream_confirmed is True
    finally:
        await prov.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,json_body,text_body",
    [
        (429, None, "rate limited"),
        (500, None, "internal error"),
        (502, None, "bad gateway"),
        (503, None, "service unavailable"),
        (504, None, "gateway timeout"),
        (200, None, "not-json"),
        (200, {"task_id": {"nested": 1}}, None),
        (200, {}, None),
    ],
)
async def test_tianshu_ambiguous_submit_responses_mark_unknown_with_single_post(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    json_body: dict | None,
    text_body: str | None,
) -> None:
    monkeypatch.setenv("TEST_TIANSHU_KEY", "k-1")
    post_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_count
        if request.url.path == "/api/v1/tasks/submit":
            post_count += 1
            if json_body is not None:
                return httpx.Response(status_code, json=json_body)
            return httpx.Response(status_code, text=text_body or "")
        return httpx.Response(404)

    cfg = ProviderConfig(
        kind="mineru_tianshu_rest",
        egress_class="local",
        base_url="http://tianshu.local:8000",
        api_key_env="TEST_TIANSHU_KEY",
    )
    prov = MineruTianshuProvider("mineru_tianshu", cfg, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(ProviderSubmissionUnknownError):
            await prov.submit_chunk(Path("data/samples/phase0_sample.pdf"))
        assert post_count == 1
    finally:
        await prov.aclose()


@pytest.mark.asyncio
async def test_tianshu_login_timeout_is_pre_send_definite_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_TIANSHU_PW", "s3cr3t")
    submit_posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal submit_posts
        if request.url.path == "/api/v1/auth/login":
            raise httpx.ReadTimeout("login timed out", request=request)
        if request.url.path == "/api/v1/tasks/submit":
            submit_posts += 1
        return httpx.Response(200)

    cfg = ProviderConfig(
        kind="mineru_tianshu_rest",
        egress_class="local",
        base_url="http://tianshu.local:8000",
        username="admin",
        password_env="TEST_TIANSHU_PW",
    )
    prov = MineruTianshuProvider("mineru_tianshu", cfg, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(ProviderDefiniteError) as exc_info:
            await prov.submit_chunk(Path("data/samples/phase0_sample.pdf"))
        assert exc_info.value.retryable is True
        assert submit_posts == 0
    finally:
        await prov.aclose()


@pytest.mark.asyncio
async def test_tianshu_poll_errors_map_to_observation_unavailable_and_probe_checks_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_TIANSHU_KEY", "k-1")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/api/v1/queue/stats":
            return httpx.Response(401, json={"detail": "bad api key"})
        if request.url.path == "/api/v1/tasks/t-503":
            return httpx.Response(503, text="busy")
        if request.url.path == "/api/v1/tasks/t-404":
            return httpx.Response(404, text="not found")
        return httpx.Response(500)

    cfg = ProviderConfig(
        kind="mineru_tianshu_rest",
        egress_class="local",
        base_url="http://tianshu.local:8000",
        api_key_env="TEST_TIANSHU_KEY",
    )
    prov = MineruTianshuProvider("mineru_tianshu", cfg, transport=httpx.MockTransport(handler))
    try:
        probe = await prov.probe()
        assert probe.network_alive is True
        assert probe.authenticated is False
        assert probe.available is False

        p503 = await prov.poll_task("t-503")
        assert p503.state == "observation_unavailable"
        p404 = await prov.poll_task("t-404")
        assert p404.state == "observation_unavailable"
    finally:
        await prov.aclose()


@pytest.mark.asyncio
async def test_tianshu_jwt_refresh_coalescing_and_image_ownership_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_TIANSHU_PW", "s3cr3t")
    login_calls = 0
    downloaded_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal login_calls
        if request.url.path == "/api/v1/auth/login":
            login_calls += 1
            return httpx.Response(
                200,
                json={"access_token": f"jwt-{login_calls}", "expires_in": 3600},
            )
        if request.url.path == "/api/v1/queue/stats":
            return httpx.Response(200, json={"total": 0})
        if request.url.path == "/api/v1/tasks/t-owned":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "result_path": "/app/data/output/owned-dir",
                    "data": {
                        "content": (
                            "Text mentioning /api/v1/files/output/other-task/prose.png\n"
                            "![victim](/api/v1/files/output/other-task/secret.png)\n"
                            "![html](/api/v1/files/output/owned-dir/images/bad.html)\n"
                            "![ok](/api/v1/files/output/owned-dir/images/good.png)"
                        ),
                        "json_content": [{"type": "text", "text": "ok", "page_idx": 0}],
                    },
                },
            )
        if request.url.path.startswith("/api/v1/files/output/"):
            downloaded_urls.append(str(request.url.path))
            if request.url.path.endswith("good.png"):
                return httpx.Response(200, content=b"OKPNG", headers={"content-type": "image/png"})
            if request.url.path.endswith("bad.html"):
                return httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"})
            return httpx.Response(200, content=b"SECRET", headers={"content-type": "image/png"})
        return httpx.Response(404)

    cfg = ProviderConfig(
        kind="mineru_tianshu_rest",
        egress_class="local",
        base_url="http://tianshu.local:8000",
        username="admin",
        password_env="TEST_TIANSHU_PW",
    )
    prov = MineruTianshuProvider("mineru_tianshu", cfg, transport=httpx.MockTransport(handler))
    try:
        # Concurrent cold-start auth coalesces into a single login POST
        await asyncio.gather(prov._get_auth_headers(), prov._get_auth_headers())
        assert login_calls == 1

        res = await prov.poll_task("t-owned")
        assert res.state == "completed"
        assert res.output is not None
        assert res.output.images == {"images/good.png": b"OKPNG"}
        # Only URLs inside `owned-dir` were ever requested; `other-task` had 0 GET requests
        assert "/api/v1/files/output/other-task/secret.png" not in downloaded_urls
        assert "/api/v1/files/output/other-task/prose.png" not in downloaded_urls
        assert any("other-task" in w for w in res.output.warnings)
    finally:
        await prov.aclose()


@pytest.mark.asyncio
async def test_tianshu_provider_distinguishes_connect_error_and_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_TIANSHU_KEY", "k-1")

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/tasks/submit":
            raise httpx.ReadTimeout("Lost response after sending body", request=request)
        return httpx.Response(200, json={"status": "healthy"})

    def connect_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    cfg = ProviderConfig(
        kind="mineru_tianshu_rest",
        egress_class="local",
        base_url="http://tianshu.local:8000",
        api_key_env="TEST_TIANSHU_KEY",
    )
    sample = Path("data/samples/phase0_sample.pdf")

    p_timeout = MineruTianshuProvider(
        "mineru_tianshu", cfg, transport=httpx.MockTransport(timeout_handler)
    )
    try:
        with pytest.raises(ProviderSubmissionUnknownError):
            await p_timeout.submit_chunk(sample)
    finally:
        await p_timeout.aclose()

    p_conn = MineruTianshuProvider(
        "mineru_tianshu", cfg, transport=httpx.MockTransport(connect_err_handler)
    )
    try:
        with pytest.raises(ProviderDefiniteError) as exc_info:
            await p_conn.submit_chunk(sample)
        assert exc_info.value.retryable is True
    finally:
        await p_conn.aclose()


@pytest.mark.asyncio
async def test_tianshu_contradictory_namespace_and_task_id_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_TIANSHU_KEY", "k-1")
    image_gets = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal image_gets
        if request.url.path == "/api/v1/tasks/t-conflict":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "result_path": "/app/data/output/dir-a",
                    "data": {
                        "pdf_path": "dir-b/sample.pdf",
                        "content": "![img](/api/v1/files/output/dir-a/images/a.png)",
                        "json_content": [{"type": "text", "text": "ok", "page_idx": 0}],
                    },
                },
            )
        if request.url.path == "/api/v1/tasks/t-expected":
            return httpx.Response(
                200,
                json={"task_id": "t-other", "status": "completed"},
            )
        if request.url.path.startswith("/api/v1/files/output/"):
            image_gets += 1
            return httpx.Response(200, content=b"PNG", headers={"content-type": "image/png"})
        return httpx.Response(404)

    cfg = ProviderConfig(
        kind="mineru_tianshu_rest",
        egress_class="local",
        base_url="http://tianshu.local:8000",
        api_key_env="TEST_TIANSHU_KEY",
    )
    prov = MineruTianshuProvider("mineru_tianshu", cfg, transport=httpx.MockTransport(handler))
    try:
        res_conflict = await prov.poll_task("t-conflict")
        assert res_conflict.state == "completed"
        assert res_conflict.output is not None
        assert image_gets == 0
        assert any("Contradictory" in w for w in res_conflict.output.warnings)

        res_mismatch = await prov.poll_task("t-expected")
        assert res_mismatch.state == "observation_unavailable"
        assert res_mismatch.error_message and "mismatch" in res_mismatch.error_message
    finally:
        await prov.aclose()
