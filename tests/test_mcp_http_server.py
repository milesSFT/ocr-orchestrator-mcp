"""ASGI HTTP security and MCP Streamable HTTP integration tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import httpx
import pytest

from ocr_orchestrator.config import (
    OrchestratorConfig,
    ProviderConfig,
    SecurityConfig,
    ServerConfig,
    StorageConfig,
)
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockProvider
from ocr_orchestrator.server import create_asgi_app


def _make_http_config(tmp_path: Path) -> OrchestratorConfig:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    return OrchestratorConfig(
        server=ServerConfig(
            host="127.0.0.1",
            port=8766,
            mcp_path="/mcp",
            bearer_token_env="TEST_MCP_TOKEN",
            allowed_origins=["http://127.0.0.1", "http://localhost"],
        ),
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        providers={"mock": ProviderConfig(kind="mock", concurrency_slots=2, poll_interval_s=0.01)},
    )


@pytest.mark.asyncio
async def test_http_security_middleware_blocks_unauth_and_bad_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_MCP_TOKEN", "top-secret-token")
    cfg = _make_http_config(tmp_path)
    sched = JobScheduler(cfg, providers={"mock": MockProvider("mock")}, use_process_pool=False)
    app = create_asgi_app(cfg, scheduler=sched, dev_no_auth=False)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8766") as client:
        # /healthz is open
        hz = await client.get("/healthz")
        assert hz.status_code == 200
        assert hz.json()["status"] == "ok"

        # Missing Bearer token -> 401
        r_no_auth = await client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}
        )
        assert r_no_auth.status_code == 401

        # Wrong Bearer token -> 401
        r_bad_auth = await client.post(
            "/mcp",
            headers={"Authorization": "Bearer wrong"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        assert r_bad_auth.status_code == 401

        # Disallowed Origin -> 403
        r_bad_origin = await client.post(
            "/mcp",
            headers={
                "Authorization": "Bearer top-secret-token",
                "Origin": "https://evil.example.com",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        assert r_bad_origin.status_code == 403


@pytest.mark.asyncio
async def test_mcp_tool_registration_and_end_to_end_via_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_MCP_TOKEN", "top-secret-token")
    cfg = _make_http_config(tmp_path)
    src = tmp_path / "imports" / "phase0_sample.pdf"
    shutil.copy2("data/samples/phase0_sample.pdf", src)

    sched = JobScheduler(cfg, providers={"mock": MockProvider("mock")}, use_process_pool=False)
    from ocr_orchestrator.server import create_mcp_server

    mcp = create_mcp_server(cfg, sched)
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "ocr_probe_backends",
        "ocr_inspect_document",
        "ocr_submit_job",
        "ocr_job_status",
        "ocr_read_result",
        "ocr_cancel_job",
        "ocr_list_jobs",
    }
