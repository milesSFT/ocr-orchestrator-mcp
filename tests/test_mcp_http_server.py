"""Real wire stateless Streamable HTTP MCP, Skill resource, Schema 2020-12 & security tests."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import socket
from pathlib import Path

import httpx
import pytest
import uvicorn

from ocr_orchestrator.config import (
    OrchestratorConfig,
    ProviderConfig,
    QaRenderConfig,
    SecurityConfig,
    ServerConfig,
    StorageConfig,
)
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockProvider
from ocr_orchestrator.server import (
    POSTPROCESS_RULES_URI,
    QA_RUNBOOK_URI,
    SKILL_FILE_PATH,
    SKILL_RESOURCE_URI,
    create_asgi_app,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_http_config(
    tmp_path: Path,
    *,
    port: int = 8766,
    auth_tokens: dict[str, str] | None = None,
    max_body: int = 1_048_576,
) -> OrchestratorConfig:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    return OrchestratorConfig(
        server=ServerConfig(
            host="127.0.0.1",
            port=port,
            mcp_path="/mcp",
            bearer_token_env="TEST_MCP_TOKEN",
            auth_principal_id="single-user",
            auth_tokens=auth_tokens or {},
            allowed_hosts=["127.0.0.1", "localhost"],
            allowed_origins=[f"http://127.0.0.1:{port}", f"http://localhost:{port}"],
            max_request_body_bytes=max_body,
        ),
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        qa_render=QaRenderConfig(default_dpi=150),
        providers={"mock": ProviderConfig(kind="mock", concurrency_slots=2, poll_interval_s=0.01)},
    )


@pytest.mark.asyncio
async def test_http_security_middleware_blocks_host_origin_auth_duplicates_and_body_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_MCP_TOKEN", "top-secret-token")
    cfg = _make_http_config(tmp_path, port=8766, max_body=2048)
    sched = JobScheduler(cfg, providers={"mock": MockProvider("mock")}, use_process_pool=False)
    app = create_asgi_app(cfg, scheduler=sched, dev_no_auth=False)

    with pytest.raises(ValueError, match="non-loopback"):
        create_asgi_app(cfg, scheduler=sched, dev_no_auth=True, bind_host="0.0.0.0")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8766") as client:
        hz = await client.get("/healthz")
        assert hz.status_code == 200
        assert hz.json()["status"] == "ok"
        assert hz.json()["stateless_http"] is True

        hz_post = await client.post("/healthz")
        assert hz_post.status_code == 401

        r_bad_host = await client.get("/healthz", headers={"Host": "evil.example.com"})
        assert r_bad_host.status_code == 403

        r_wrong_port = await client.post(
            "/mcp",
            headers={
                "Authorization": "Bearer top-secret-token",
                "Origin": "http://127.0.0.1:9999",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        assert r_wrong_port.status_code == 403

        r_no_auth = await client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}
        )
        assert r_no_auth.status_code == 401

        r_dup = await client.post(
            "/mcp",
            headers=[
                ("Authorization", "Bearer top-secret-token"),
                ("Authorization", "Bearer other"),
            ],
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        assert r_dup.status_code == 400

        r_big = await client.post(
            "/mcp",
            headers={"Authorization": "Bearer top-secret-token"},
            content=b"x" * 4096,
        )
        assert r_big.status_code == 413


@pytest.mark.asyncio
async def test_real_wire_stateless_http_mcp_schemas_skill_and_principal_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TOK_ALICE", "alice-secret-token")
    monkeypatch.setenv("TOK_BOB", "bob-secret-token")

    port = _find_free_port()
    cfg = _make_http_config(
        tmp_path,
        port=port,
        auth_tokens={"alice": "TOK_ALICE", "bob": "TOK_BOB"},
    )
    src = tmp_path / "imports" / "phase0_sample.pdf"
    shutil.copy2("data/samples/phase0_sample.pdf", src)

    sched = JobScheduler(cfg, providers={"mock": MockProvider("mock")}, use_process_pool=False)
    app = create_asgi_app(cfg, scheduler=sched, dev_no_auth=False)

    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    serve_task = asyncio.create_task(server.serve())
    try:
        base_url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=base_url, timeout=10.0, trust_env=False) as client:
            for _ in range(50):
                try:
                    hz = await client.get("/healthz")
                    if hz.status_code == 200:
                        break
                except httpx.ConnectError:
                    await asyncio.sleep(0.05)

            def _headers(token: str) -> dict[str, str]:
                return {
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json, text/event-stream",
                    "Origin": f"http://127.0.0.1:{port}",
                }

            # 1. Stateless direct tools/list (no initialize handshake or Mcp-Session-Id required)
            tools_resp = await client.post(
                "/mcp",
                headers=_headers("alice-secret-token"),
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            assert tools_resp.status_code == 200
            assert "mcp-session-id" not in tools_resp.headers
            assert "application/json" in tools_resp.headers["content-type"]
            tools = tools_resp.json()["result"]["tools"]
            assert len(tools) == 8
            assert all("outputSchema" in t for t in tools)

            # 2. Skill over MCP resource matches canonical SKILL.md
            res_list = await client.post(
                "/mcp",
                headers=_headers("alice-secret-token"),
                json={"jsonrpc": "2.0", "id": 2, "method": "resources/list", "params": {}},
            )
            assert res_list.status_code == 200
            uris = [r["uri"] for r in res_list.json()["result"]["resources"]]
            assert SKILL_RESOURCE_URI in uris
            assert POSTPROCESS_RULES_URI in uris
            assert QA_RUNBOOK_URI in uris

            res_read = await client.post(
                "/mcp",
                headers=_headers("alice-secret-token"),
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "resources/read",
                    "params": {"uri": SKILL_RESOURCE_URI},
                },
            )
            assert res_read.status_code == 200
            skill_text = res_read.json()["result"]["contents"][0]["text"]
            assert skill_text == SKILL_FILE_PATH.read_text(encoding="utf-8")

            pp_read = await client.post(
                "/mcp",
                headers=_headers("alice-secret-token"),
                json={
                    "jsonrpc": "2.0",
                    "id": 30,
                    "method": "resources/read",
                    "params": {"uri": POSTPROCESS_RULES_URI},
                },
            )
            assert pp_read.status_code == 200
            assert "POSTPROCESS_RULES_VERSION" in pp_read.json()["result"]["contents"][0]["text"]

            # 3. Alice submits job over stateless HTTP and polls via job_id handle
            sub_resp = await client.post(
                "/mcp",
                headers=_headers("alice-secret-token"),
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "ocr_submit_job",
                        "arguments": {"file_path": str(src), "chunk_pages": 1},
                    },
                },
            )
            assert sub_resp.status_code == 200
            assert "mcp-session-id" not in sub_resp.headers
            sub_result = sub_resp.json()["result"]
            assert sub_result["structuredContent"]["engine"] == "mock"
            alice_job_id = sub_result["structuredContent"]["job_id"]

            st_struct: dict = {}
            for req_id in range(10, 60):
                st_resp = await client.post(
                    "/mcp",
                    headers=_headers("alice-secret-token"),
                    json={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "tools/call",
                        "params": {
                            "name": "ocr_job_status",
                            "arguments": {"job_id": alice_job_id},
                        },
                    },
                )
                st_struct = st_resp.json()["result"]["structuredContent"]
                if st_struct["status"] == "completed":
                    break
                await asyncio.sleep(0.02)
            assert st_struct["status"] == "completed"
            assert st_struct["structural_passed"] is True
            assert st_struct["delivery_passed"] is True
            assert st_struct["clean_md_path"] is not None

            # 3b. Read variant="clean" and render QA pages without dpi (honors default_dpi=150)
            read_clean = await client.post(
                "/mcp",
                headers=_headers("alice-secret-token"),
                json={
                    "jsonrpc": "2.0",
                    "id": 61,
                    "method": "tools/call",
                    "params": {
                        "name": "ocr_read_result",
                        "arguments": {"job_id": alice_job_id, "variant": "clean"},
                    },
                },
            )
            assert read_clean.status_code == 200
            assert read_clean.json()["result"]["structuredContent"]["served_variant"] == "clean"

            qa_resp = await client.post(
                "/mcp",
                headers=_headers("alice-secret-token"),
                json={
                    "jsonrpc": "2.0",
                    "id": 62,
                    "method": "tools/call",
                    "params": {
                        "name": "ocr_render_qa_pages",
                        "arguments": {"job_id": alice_job_id},
                    },
                },
            )
            assert qa_resp.status_code == 200
            qa_sc = qa_resp.json()["result"]["structuredContent"]
            assert qa_sc["requested_dpi"] == 150
            assert len(qa_sc["pages"]) >= 1
            assert Path(qa_sc["pages"][0]["png_path"]).is_file()

            # 4. Bob MUST receive MCP isError=True when querying Alice's job over stateless HTTP
            bob_resp = await client.post(
                "/mcp",
                headers=_headers("bob-secret-token"),
                json={
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {
                        "name": "ocr_job_status",
                        "arguments": {"job_id": alice_job_id},
                    },
                },
            )
            assert bob_resp.status_code == 200
            assert bob_resp.json()["result"]["isError"] is True
    finally:
        server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await serve_task
