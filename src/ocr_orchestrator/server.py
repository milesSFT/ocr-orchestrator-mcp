"""Single-process resident Streamable HTTP MCP server for ocr-orchestrator-mcp."""

from __future__ import annotations

import argparse
import contextvars
import hashlib
import hmac
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Receive, Scope, Send

from ocr_orchestrator.config import OrchestratorConfig, PathAccessDeniedError, load_config
from ocr_orchestrator.pipeline.pdf_utils import PdfValidationError
from ocr_orchestrator.pipeline.scheduler import DEFAULT_READ_LIMIT_BYTES, JobScheduler
from ocr_orchestrator.providers import MineruTianshuProvider, MockProvider

_AUTH_SCOPE_VAR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ocr_auth_scope", default="local"
)


def _current_auth_scope() -> str:
    return _AUTH_SCOPE_VAR.get()


def _origin_allowed(origin: str, allowed_origins: list[str]) -> bool:
    parsed = urlparse(origin)
    if not parsed.scheme or not parsed.hostname:
        return False
    origin_base = f"{parsed.scheme}://{parsed.hostname}".lower()
    origin_full = f"{origin_base}:{parsed.port}" if parsed.port else origin_base

    for allowed in allowed_origins:
        norm = allowed.rstrip("/").lower()
        if origin_full == norm or origin_base == norm:
            return True
    return False


class SecurityMiddleware:
    """ASGI security boundary enforcing Bearer auth and Origin validation on `/mcp`."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        mcp_path: str,
        bearer_token_env: str,
        allowed_origins: list[str],
        dev_no_auth: bool = False,
    ) -> None:
        self._app = app
        self._mcp_path = mcp_path.rstrip("/") or "/mcp"
        self._token_env = bearer_token_env
        self._allowed_origins = allowed_origins
        self._dev_no_auth = dev_no_auth

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path = str(scope.get("path") or "").rstrip("/") or "/"
        if path == "/healthz":
            await self._app(scope, receive, send)
            return

        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope["headers"]}
        origin = headers.get("origin")
        if origin and not _origin_allowed(origin, self._allowed_origins):
            resp = JSONResponse({"error": "Origin not allowed"}, status_code=403)
            await resp(scope, receive, send)
            return

        auth_scope = self._authenticate(headers.get("authorization"))
        if auth_scope is None:
            resp = JSONResponse({"error": "Unauthorized"}, status_code=401)
            await resp(scope, receive, send)
            return

        token_ctx = _AUTH_SCOPE_VAR.set(auth_scope)
        try:
            await self._app(scope, receive, send)
        finally:
            _AUTH_SCOPE_VAR.reset(token_ctx)

    def _authenticate(self, auth_header: str | None) -> str | None:
        if self._dev_no_auth:
            return "dev-local"
        expected = os.environ.get(self._token_env, "").strip()
        if not expected or not auth_header:
            return None
        prefix = "Bearer "
        if not auth_header.startswith(prefix):
            return None
        presented = auth_header[len(prefix) :].strip()
        if not hmac.compare_digest(presented, expected):
            return None
        digest = hashlib.sha256(presented.encode("utf-8")).hexdigest()[:12]
        return f"bearer:{digest}"


def build_providers_from_config(config: OrchestratorConfig) -> dict[str, Any]:
    """Instantiate enabled OCR providers from validated configuration."""
    providers: dict[str, Any] = {}
    for name, pcfg in config.providers.items():
        if not pcfg.enabled:
            continue
        if pcfg.kind == "mineru_tianshu_rest":
            providers[name] = MineruTianshuProvider(name, pcfg)
        elif pcfg.kind == "mock":
            providers[name] = MockProvider(name, concurrency_slots=pcfg.concurrency_slots)
        else:
            raise ValueError(f"Unsupported provider kind in Phase 1: {pcfg.kind}")
    return providers


def create_mcp_server(config: OrchestratorConfig, scheduler: JobScheduler) -> FastMCP:
    """Create FastMCP instance and register all 7 Phase 1 orchestration tools."""
    mcp = FastMCP(
        "ocr-orchestrator-mcp",
        streamable_http_path=config.server.mcp_path,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @mcp.tool()
    async def ocr_probe_backends() -> str:
        """Probe configured OCR backends for live health, queue depth, and concurrency slots."""
        res = await scheduler.probe_backends()
        return json.dumps(res, indent=2, ensure_ascii=False)

    @mcp.tool()
    async def ocr_inspect_document(file_path: str) -> str:
        """Inspect a PDF inside allowed_import_roots for page count, producer, and tier."""
        try:
            res = await scheduler.inspect_document(file_path)
            return json.dumps(res, indent=2, ensure_ascii=False)
        except (PathAccessDeniedError, PdfValidationError, ValueError) as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    async def ocr_submit_job(
        file_path: str,
        engine: str = "auto",
        chunk_pages: int = 25,
        method: str = "auto",
        allow_cloud: bool = False,
    ) -> str:
        """Submit an asynchronous chunked OCR job and immediately return `job_id`."""
        try:
            res = await scheduler.submit_job(
                auth_scope=_current_auth_scope(),
                raw_file_path=file_path,
                engine=engine,
                chunk_pages=chunk_pages,
                method=method,
                allow_cloud=allow_cloud,
            )
            return json.dumps(res, indent=2, ensure_ascii=False)
        except (PathAccessDeniedError, PdfValidationError, ValueError) as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    async def ocr_job_status(job_id: str) -> str:
        """Query async job status, chunk state counts, and structural QA summary."""
        try:
            res = scheduler.get_job_status(auth_scope=_current_auth_scope(), job_id=job_id)
            return json.dumps(res, indent=2, ensure_ascii=False)
        except KeyError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    async def ocr_read_result(
        job_id: str,
        offset: int = 0,
        limit: int = DEFAULT_READ_LIMIT_BYTES,
    ) -> str:
        """Read a bounded UTF-8 slice of a job's Markdown output within `auth_scope`."""
        try:
            res = scheduler.read_result(
                auth_scope=_current_auth_scope(),
                job_id=job_id,
                offset=offset,
                limit=limit,
            )
            return json.dumps(res, indent=2, ensure_ascii=False)
        except (KeyError, FileNotFoundError, ValueError) as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    async def ocr_cancel_job(job_id: str) -> str:
        """Cancel an active job locally and request cancellation on remote tasks."""
        try:
            res = await scheduler.cancel_job(auth_scope=_current_auth_scope(), job_id=job_id)
            return json.dumps(res, indent=2, ensure_ascii=False)
        except KeyError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    async def ocr_list_jobs(limit: int = 20) -> str:
        """List recent OCR jobs belonging to the caller's `auth_scope`."""
        res = scheduler.list_jobs(auth_scope=_current_auth_scope(), limit=limit)
        return json.dumps(res, indent=2, ensure_ascii=False)

    return mcp


def create_asgi_app(
    config: OrchestratorConfig,
    *,
    scheduler: JobScheduler | None = None,
    dev_no_auth: bool = False,
) -> ASGIApp:
    """Build the full Starlette + FastMCP ASGI app wrapped with SecurityMiddleware."""
    active_scheduler = scheduler or JobScheduler(
        config, providers=build_providers_from_config(config)
    )
    mcp = create_mcp_server(config, active_scheduler)
    inner_mcp_app = mcp.streamable_http_app()

    async def _healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "ocr-orchestrator-mcp"})

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        await active_scheduler.startup()
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            await active_scheduler.shutdown()

    starlette_app = Starlette(
        routes=[
            Route("/healthz", _healthz, methods=["GET"]),
            Mount("/", app=inner_mcp_app),
        ],
        lifespan=_lifespan,
    )
    return SecurityMiddleware(
        starlette_app,
        mcp_path=config.server.mcp_path,
        bearer_token_env=config.server.bearer_token_env,
        allowed_origins=config.server.allowed_origins,
        dev_no_auth=dev_no_auth,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run resident Streamable HTTP OCR MCP server")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("providers.yaml"),
        help="Path to orchestrator YAML configuration",
    )
    parser.add_argument("--host", default=None, help="Override bind host")
    parser.add_argument("--port", type=int, default=None, help="Override bind port")
    parser.add_argument(
        "--dev-no-auth",
        action="store_true",
        help="Disable Bearer token check for local development only",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    host = args.host or cfg.server.host
    port = args.port or cfg.server.port

    if not args.dev_no_auth and not os.environ.get(cfg.server.bearer_token_env, "").strip():
        raise SystemExit(
            f"Refusing to start without {cfg.server.bearer_token_env} set "
            "(pass --dev-no-auth only for local dev)."
        )

    app = create_asgi_app(cfg, dev_no_auth=args.dev_no_auth)
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
