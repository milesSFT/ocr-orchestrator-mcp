"""Contract replay tests for MineruTianshuProvider against Phase 0 fixtures."""

from __future__ import annotations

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
    seen: list[tuple[str, str, bytes]] = []
    poll_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_calls
        seen.append((request.method, str(request.url.path), request.content))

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
                    "data": {
                        "content": "# Header\n\n![img](/api/v1/files/output/job1/images/a.png)",
                        "json_content": [{"type": "text", "text": "Header", "page_idx": 0}],
                    },
                },
            )
        if request.url.path == "/api/v1/files/output/job1/images/a.png":
            return httpx.Response(200, content=b"PNGDATA")
        if request.url.path == "/api/v1/tasks/t-123/cancel":
            return httpx.Response(200, json={"success": True, "message": "Task cancelled"})
        return httpx.Response(404)

    cfg = ProviderConfig(
        kind="mineru_tianshu_rest",
        base_url="http://tianshu.local:8000",
        username="admin",
        password_env="TEST_TIANSHU_PW",
    )
    prov = MineruTianshuProvider("mineru_tianshu", cfg, transport=httpx.MockTransport(handler))
    try:
        probe = await prov.probe()
        assert probe.available is True
        assert probe.queue_depth == 1

        sub = await prov.submit_chunk(Path("data/samples/phase0_sample.pdf"))
        assert sub.remote_task_id == "t-123"

        p1 = await prov.poll_task("t-123")
        assert p1.state == "running"
        p2 = await prov.poll_task("t-123")
        assert p2.state == "completed"
        assert p2.output is not None
        assert "images/a.png" in p2.output.markdown
        assert p2.output.images == {"a.png": b"PNGDATA"}
        assert await prov.cancel_task("t-123") is True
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
