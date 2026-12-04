"""Tests for optional OAuth 2.1 Resource Server (RFC 9728 metadata, HS256 JWT, introspection)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import shutil
import socket
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from ocr_orchestrator.auth_oauth import OAuth2TokenVerifier
from ocr_orchestrator.config import (
    OAuth2Config,
    OrchestratorConfig,
    ProviderConfig,
    SecurityConfig,
    ServerConfig,
    StorageConfig,
)
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockProvider
from ocr_orchestrator.server import create_asgi_app


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _sign_hs256(claims: dict, secret: str) -> str:
    header_b64 = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload_b64 = _b64url(json.dumps(claims).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url(sig)}"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_oauth2_protected_resource_metadata_jwt_validation_and_principal_continuity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "super-strong-hs256-test-secret-012345"
    monkeypatch.setenv("OAUTH_HS256_SECRET", secret)

    port = _find_free_port()
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    src = imports / "sample.pdf"
    shutil.copy2("data/samples/phase0_sample.pdf", src)

    cfg = OrchestratorConfig(
        server=ServerConfig(
            host="127.0.0.1",
            port=port,
            mcp_path="/mcp",
            allowed_hosts=["127.0.0.1", "localhost"],
            allowed_origins=[f"http://127.0.0.1:{port}", f"http://localhost:{port}"],
            oauth2=OAuth2Config(
                enabled=True,
                issuer="https://idp.example.local",
                audience="ocr-orchestrator-mcp",
                required_scopes=["ocr:use"],
                hmac_secret_env="OAUTH_HS256_SECRET",
            ),
        ),
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        providers={"mock": ProviderConfig(kind="mock", egress_class="local", poll_interval_s=0.01)},
    )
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
                    if (await client.get("/healthz")).status_code == 200:
                        break
                except httpx.HTTPError:
                    await asyncio.sleep(0.05)

            # 1. RFC 9728 metadata accessible via GET without Bearer auth
            meta = await client.get("/.well-known/oauth-protected-resource")
            assert meta.status_code == 200
            meta_json = meta.json()
            assert meta_json["authorization_servers"] == ["https://idp.example.local"]
            assert "ocr:use" in meta_json["scopes_supported"]

            # 2. Missing/invalid JWT returns 401 + WWW-Authenticate header
            no_auth = await client.post(
                "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
            )
            assert no_auth.status_code == 401
            assert "resource_metadata=" in no_auth.headers.get("www-authenticate", "")

            now = time.time()
            bad_aud = _sign_hs256(
                {
                    "sub": "alice",
                    "iss": "https://idp.example.local",
                    "aud": "wrong-aud",
                    "scope": "ocr:use",
                    "exp": now + 300,
                },
                secret,
            )
            r_bad_aud = await client.post(
                "/mcp",
                headers={"Authorization": f"Bearer {bad_aud}"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            assert r_bad_aud.status_code == 401

            missing_scope = _sign_hs256(
                {
                    "sub": "alice",
                    "iss": "https://idp.example.local",
                    "aud": "ocr-orchestrator-mcp",
                    "scope": "read:only",
                    "exp": now + 300,
                },
                secret,
            )
            r_bad_scope = await client.post(
                "/mcp",
                headers={"Authorization": f"Bearer {missing_scope}"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            assert r_bad_scope.status_code == 401

            # 3. Valid JWT Alice token #1 submits job; rotated Alice token #2 reads same job
            alice_tok1 = _sign_hs256(
                {
                    "sub": "alice",
                    "iss": "https://idp.example.local",
                    "aud": "ocr-orchestrator-mcp",
                    "scope": "ocr:use",
                    "jti": "tok-1",
                    "exp": now + 300,
                },
                secret,
            )
            alice_tok2 = _sign_hs256(
                {
                    "sub": "alice",
                    "iss": "https://idp.example.local",
                    "aud": "ocr-orchestrator-mcp",
                    "scope": "ocr:use",
                    "jti": "tok-2",
                    "exp": now + 600,
                },
                secret,
            )
            bob_tok = _sign_hs256(
                {
                    "sub": "bob",
                    "iss": "https://idp.example.local",
                    "aud": "ocr-orchestrator-mcp",
                    "scope": "ocr:use",
                    "exp": now + 300,
                },
                secret,
            )

            sub_resp = await client.post(
                "/mcp",
                headers={
                    "Authorization": f"Bearer {alice_tok1}",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "ocr_submit_job",
                        "arguments": {"file_path": str(src), "chunk_pages": 1},
                    },
                },
            )
            assert sub_resp.status_code == 200
            job_id = sub_resp.json()["result"]["structuredContent"]["job_id"]

            # Rotated Alice token resolves Alice's job seamlessly
            st_resp = await client.post(
                "/mcp",
                headers={
                    "Authorization": f"Bearer {alice_tok2}",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "ocr_job_status", "arguments": {"job_id": job_id}},
                },
            )
            assert st_resp.status_code == 200
            assert st_resp.json()["result"]["structuredContent"]["job_id"] == job_id

            # Bob cannot read Alice's job
            bob_resp = await client.post(
                "/mcp",
                headers={
                    "Authorization": f"Bearer {bob_tok}",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "ocr_job_status", "arguments": {"job_id": job_id}},
                },
            )
            assert bob_resp.status_code == 200
            assert bob_resp.json()["result"]["isError"] is True
    finally:
        server.should_exit = True
        with contextlib.suppress(asyncio.CancelledError):
            await serve_task


@pytest.mark.asyncio
async def test_oauth2_token_introspection_and_ttl_cache() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = request.content.decode("utf-8")
        if "token=inactive-tok" in body:
            return httpx.Response(200, json={"active": False})
        return httpx.Response(
            200,
            json={
                "active": True,
                "sub": "svc-client",
                "iss": "https://auth.local",
                "aud": "ocr-api",
                "scope": "ocr:use",
                "exp": time.time() + 120,
            },
        )

    verifier = OAuth2TokenVerifier(
        OAuth2Config(
            enabled=True,
            issuer="https://auth.local",
            audience="ocr-api",
            required_scopes=["ocr:use"],
            introspection_url="https://auth.local/introspect",
            introspection_cache_ttl_s=30.0,
        ),
        transport=httpx.MockTransport(handler),
    )
    assert await verifier.verify("good-opaque") == "oauth:svc-client"
    assert await verifier.verify("good-opaque") == "oauth:svc-client"
    assert calls == 1  # Second call hit TTL cache
    assert await verifier.verify("inactive-tok") is None
    await verifier.aclose()


def test_oauth2_config_rejects_non_loopback_http_and_empty_verifier() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="https://"):
        OAuth2Config(enabled=True, introspection_url="http://idp.remote.example/introspect")
    with pytest.raises(ValidationError, match="hmac_secret_env or introspection_url"):
        OAuth2Config(enabled=True)


@pytest.mark.asyncio
async def test_oauth2_adversarial_claims_hashed_bounded_cache_and_https_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "super-strong-hs256-test-secret-012345"
    monkeypatch.setenv("OAUTH_ADV_SECRET", secret)

    jwt_verifier = OAuth2TokenVerifier(
        OAuth2Config(
            enabled=True,
            issuer="https://idp.example.local",
            audience="ocr-api",
            resource_url="https://ocr.example.com/mcp",
            hmac_secret_env="OAUTH_ADV_SECRET",
        )
    )
    # NaN / non-numeric / bool / huge-int exp and malformed nbf return None (not crash 500)
    for bad_exp in (float("nan"), "9999999999", True, [], 10**400):
        tok = _sign_hs256(
            {"sub": "alice", "iss": "https://idp.example.local", "aud": "ocr-api", "exp": bad_exp},
            secret,
        )
        assert await jwt_verifier.verify(tok) is None

    bad_nbf_tok = _sign_hs256(
        {
            "sub": "alice",
            "iss": "https://idp.example.local",
            "aud": "ocr-api",
            "scope": "ocr:use",
            "exp": time.time() + 120,
            "nbf": "invalid",
        },
        secret,
    )
    assert await jwt_verifier.verify(bad_nbf_tok) is None
    assert (
        jwt_verifier.resource_metadata_url(request_scheme="https", host_header="127.0.0.1:8765")
        == "https://ocr.example.com/.well-known/oauth-protected-resource"
    )

    # RFC 7662 optional exp + hashed cache + max entries cap
    def introspect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"active": True, "sub": "svc-no-exp", "scope": "ocr:use"},
        )

    intro_verifier = OAuth2TokenVerifier(
        OAuth2Config(
            enabled=True,
            introspection_url="https://auth.local/introspect",
            introspection_cache_ttl_s=30.0,
            introspection_cache_max_entries=2,
        ),
        transport=httpx.MockTransport(introspect_handler),
    )
    try:
        for i in range(3):
            raw_tok = f"opaque-secret-{i}"
            assert await intro_verifier.verify(raw_tok) == "oauth:svc-no-exp"
            assert raw_tok not in intro_verifier._cache
        assert len(intro_verifier._cache) == 2
    finally:
        await intro_verifier.aclose()
