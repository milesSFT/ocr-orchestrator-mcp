"""Single-process stateless Streamable HTTP MCP server with Resource Skill & Schema 2020-12."""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import hmac
import ipaddress
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ocr_orchestrator.auth_oauth import OAuth2TokenVerifier
from ocr_orchestrator.config import OrchestratorConfig, load_config
from ocr_orchestrator.models import (
    CancelJobResponse,
    InspectDocumentResponse,
    JobStatusResponse,
    ListJobsResponse,
    ProbeBackendsResponse,
    ReadResultResponse,
    RenderQaPagesResponse,
    SubmitJobResponse,
)
from ocr_orchestrator.pipeline.scheduler import DEFAULT_READ_LIMIT_BYTES, JobScheduler
from ocr_orchestrator.providers import (
    MineruCloudProvider,
    MineruTianshuProvider,
    MockProvider,
    OpenAiVlmProvider,
)

_AUTH_SCOPE_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ocr_auth_scope", default=None
)
SINGLETON_HEADERS = frozenset({"host", "origin", "authorization", "content-length"})
SKILL_RESOURCE_URI = "skill://ocr-orchestrator/SKILL.md"
POSTPROCESS_RULES_URI = "skill://ocr-orchestrator/references/postprocess-rules.md"
QA_RUNBOOK_URI = "skill://ocr-orchestrator/references/qa-runbook.md"
SKILL_DIR = Path(__file__).resolve().parents[2] / "skills" / "ocr-orchestrator"
SKILL_FILE_PATH = SKILL_DIR / "SKILL.md"


class _BodyLimitExceededError(Exception):
    """Raised internally when streamed ASGI body bytes exceed `max_request_body_bytes`."""


def _current_auth_scope() -> str:
    scope = _AUTH_SCOPE_VAR.get()
    if not scope:
        raise PermissionError("Unauthenticated or missing auth_scope in tool execution context.")
    return scope


def _load_skill_markdown() -> str:
    if SKILL_FILE_PATH.is_file():
        return SKILL_FILE_PATH.read_text(encoding="utf-8")
    return (
        "# OCR Orchestrator Workflow\n"
        "1. Call ocr_probe_backends\n"
        "2. Call ocr_inspect_document\n"
        "3. Call ocr_submit_job -> track job_id\n"
        "4. Poll ocr_job_status with backoff\n"
        "5. Check QA gates / ocr_render_qa_pages\n"
        "6. Paginate via ocr_read_result(offset, limit, variant='clean'|'raw')\n"
    )


def _load_reference_markdown(rel_path: str, fallback: str) -> str:
    candidate = SKILL_DIR / rel_path
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return fallback


def _is_loopback_host(host: str) -> bool:
    norm = host.strip().lower().strip("[]")
    if norm == "localhost":
        return True
    try:
        return ipaddress.ip_address(norm).is_loopback
    except ValueError:
        return False


def _origin_tuple(raw: str) -> tuple[str, str, int] | None:
    try:
        parsed = urlparse(raw.strip())
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    return scheme, parsed.hostname.lower(), effective_port


def _origin_allowed(origin: str, allowed_origins: list[str]) -> bool:
    target = _origin_tuple(origin)
    if target is None:
        return False
    for allowed in allowed_origins:
        allowed_tuple = _origin_tuple(allowed)
        if allowed_tuple is not None and target == allowed_tuple:
            return True
    return False


def _extract_host_parts(host_header: str) -> tuple[str, str] | None:
    raw = host_header.strip().lower()
    if not raw or any(ch.isspace() for ch in raw) or "@" in raw or "/" in raw:
        return None
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return None
        hostname = raw[1:end]
        rest = raw[end + 1 :]
        if rest and not rest.startswith(":"):
            return None
        return hostname, raw
    if ":" in raw:
        host_part, port_part = raw.rsplit(":", 1)
        if not port_part.isdigit():
            return None
        return host_part, raw
    return raw, raw


def _host_allowed(host_header: str | None, allowed_hosts: list[str]) -> bool:
    if not host_header or not allowed_hosts:
        return False
    parts = _extract_host_parts(host_header)
    if parts is None:
        return False
    hostname, full_host = parts
    for allowed in allowed_hosts:
        norm = allowed.strip().lower()
        if not norm:
            continue
        if ":" in norm and not (norm.startswith("[") and norm.endswith("]")):
            if full_host == norm:
                return True
        else:
            stripped_allowed = norm.strip("[]")
            if hostname == stripped_allowed:
                return True
    return False


class SecurityMiddleware:
    """ASGI boundary enforcing Host, exact Origin, Bearer auth, and body byte limits."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        mcp_path: str,
        bearer_token_env: str,
        auth_principal_id: str = "default-bearer",
        auth_tokens: dict[str, str] | None = None,
        allowed_hosts: list[str] | None = None,
        allowed_origins: list[str] | None = None,
        max_request_body_bytes: int = 1_048_576,
        oauth_verifier: OAuth2TokenVerifier | None = None,
        dev_no_auth: bool = False,
    ) -> None:
        self._app = app
        self._mcp_path = mcp_path.rstrip("/") or "/mcp"
        self._token_env = bearer_token_env
        self._auth_principal_id = auth_principal_id
        self._auth_tokens = dict(auth_tokens or {})
        self._allowed_hosts = list(allowed_hosts or ["127.0.0.1", "localhost"])
        self._allowed_origins = list(allowed_origins or [])
        self._max_body_bytes = max_request_body_bytes
        self._oauth_verifier = oauth_verifier
        self._dev_no_auth = dev_no_auth

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        grouped_headers: dict[str, list[str]] = {}
        for k, v in scope.get("headers", ()):
            name = k.decode("latin1").lower()
            if name in SINGLETON_HEADERS:
                vals = grouped_headers.setdefault(name, [])
                vals.append(v.decode("latin1"))
                if len(vals) > 1:
                    await JSONResponse(
                        {"error": f"Duplicate '{name}' header rejected"}, status_code=400
                    )(scope, receive, send)
                    return

        host_header = (grouped_headers.get("host") or [None])[0]
        if not _host_allowed(host_header, self._allowed_hosts):
            await JSONResponse({"error": "Host header not allowed"}, status_code=403)(
                scope, receive, send
            )
            return

        path = str(scope.get("path") or "").rstrip("/") or "/"
        method = str(scope.get("method") or "").upper()
        if path == "/healthz" and method == "GET":
            await self._app(scope, receive, send)
            return
        if (
            self._oauth_verifier is not None
            and path == "/.well-known/oauth-protected-resource"
            and method == "GET"
        ):
            await self._app(scope, receive, send)
            return

        origin = (grouped_headers.get("origin") or [None])[0]
        if origin is not None and not _origin_allowed(origin, self._allowed_origins):
            await JSONResponse({"error": "Origin not allowed"}, status_code=403)(
                scope, receive, send
            )
            return

        auth_header = (grouped_headers.get("authorization") or [None])[0]
        auth_scope = await self._authenticate(auth_header)
        if auth_scope is None:
            unauth_headers: dict[str, str] = {}
            if self._oauth_verifier is not None:
                rm_url = self._oauth_verifier.resource_metadata_url(
                    request_scheme=str(scope.get("scheme") or "http"),
                    host_header=host_header,
                )
                unauth_headers["WWW-Authenticate"] = f'Bearer resource_metadata="{rm_url}"'
            await JSONResponse(
                {"error": "Unauthorized"}, status_code=401, headers=unauth_headers
            )(scope, receive, send)
            return

        cl_header = (grouped_headers.get("content-length") or [None])[0]
        if cl_header is not None:
            if not cl_header.strip().isdigit():
                await JSONResponse({"error": "Invalid Content-Length"}, status_code=400)(
                    scope, receive, send
                )
                return
            if int(cl_header.strip()) > self._max_body_bytes:
                await JSONResponse({"error": "Request body too large"}, status_code=413)(
                    scope, receive, send
                )
                return

        total_read = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal total_read
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                total_read += len(body)
                if total_read > self._max_body_bytes:
                    raise _BodyLimitExceededError()
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        token_ctx = _AUTH_SCOPE_VAR.set(auth_scope)
        try:
            await self._app(scope, limited_receive, tracked_send)
        except _BodyLimitExceededError:
            if not response_started:
                await JSONResponse({"error": "Request body too large"}, status_code=413)(
                    scope, receive, send
                )
        finally:
            _AUTH_SCOPE_VAR.reset(token_ctx)

    async def _authenticate(self, auth_header: str | None) -> str | None:
        if self._dev_no_auth:
            return "principal:dev-local"
        if not auth_header:
            return None
        prefix = "Bearer "
        if not auth_header.startswith(prefix):
            return None
        presented = auth_header[len(prefix) :].strip()
        if not presented:
            return None
        if self._oauth_verifier is not None:
            return await self._oauth_verifier.verify(presented)
        presented_bytes = presented.encode("utf-8")

        if self._auth_tokens:
            for principal_id, env_var in self._auth_tokens.items():
                expected = os.environ.get(env_var, "").strip()
                if expected and hmac.compare_digest(presented_bytes, expected.encode("utf-8")):
                    return f"principal:{principal_id}"
            return None

        expected = os.environ.get(self._token_env, "").strip()
        if expected and hmac.compare_digest(presented_bytes, expected.encode("utf-8")):
            return f"principal:{self._auth_principal_id}"
        return None


def build_providers_from_config(config: OrchestratorConfig) -> dict[str, Any]:
    """Instantiate enabled OCR providers from validated configuration."""
    providers: dict[str, Any] = {}
    for name, pcfg in config.providers.items():
        if not pcfg.enabled:
            continue
        if pcfg.kind == "mineru_tianshu_rest":
            providers[name] = MineruTianshuProvider(name, pcfg)
        elif pcfg.kind == "mineru_cloud_v4":
            providers[name] = MineruCloudProvider(name, pcfg)
        elif pcfg.kind == "openai_vlm":
            providers[name] = OpenAiVlmProvider(
                name,
                pcfg,
                checkpoint_dir=config.storage.staging_root / "vlm_pages" / name,
            )
        elif pcfg.kind == "mock":
            providers[name] = MockProvider(
                name,
                concurrency_slots=pcfg.concurrency_slots,
                egress_class=pcfg.egress_class,
            )
        else:
            raise ValueError(f"Unsupported provider kind: {pcfg.kind}")
    return providers


def create_mcp_server(config: OrchestratorConfig, scheduler: JobScheduler) -> FastMCP:
    """Create stateless JSON-response FastMCP instance with SKILL.md resource & schemas."""
    instructions = (
        "Async OCR control plane. Always inspect documents before submitting, poll job_id "
        "handles with exponential backoff, stop on submission_unknown, verify structural_passed "
        f"and delivery_passed gates, and read outputs in bounded chunks. Full runbook: "
        f"read resource `{SKILL_RESOURCE_URI}`."
    )
    mcp = FastMCP(
        "ocr-orchestrator-mcp",
        instructions=instructions,
        streamable_http_path=config.server.mcp_path,
        stateless_http=True,
        json_response=True,
        # Host & exact Origin validation are enforced in outer SecurityMiddleware.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @mcp.resource(SKILL_RESOURCE_URI, mime_type="text/markdown")
    def ocr_orchestrator_skill() -> str:
        """Serve the canonical SKILL.md runbook over MCP resources without drift."""
        return _load_skill_markdown()

    @mcp.resource(POSTPROCESS_RULES_URI, mime_type="text/markdown")
    def ocr_postprocess_rules_doc() -> str:
        """Serve progressive-disclosure post-processing rule documentation."""
        return _load_reference_markdown(
            "references/postprocess-rules.md",
            (
                "# Post-Processing Rules\n"
                "See repository `skills/ocr-orchestrator/references/postprocess-rules.md`.\n"
            ),
        )

    @mcp.resource(QA_RUNBOOK_URI, mime_type="text/markdown")
    def ocr_qa_runbook_doc() -> str:
        """Serve progressive-disclosure visual QA & OpenAI VLM runbook documentation."""
        return _load_reference_markdown(
            "references/qa-runbook.md",
            (
                "# QA & VLM Runbook\n"
                "See repository `skills/ocr-orchestrator/references/qa-runbook.md`.\n"
            ),
        )

    @mcp.tool(structured_output=True)
    async def ocr_probe_backends() -> ProbeBackendsResponse:
        """Probe configured OCR backends for live health, queue depth, and concurrency slots."""
        _current_auth_scope()
        res = await scheduler.probe_backends()
        return ProbeBackendsResponse.model_validate(res)

    @mcp.tool(structured_output=True)
    async def ocr_inspect_document(file_path: str) -> InspectDocumentResponse:
        """Inspect a PDF inside allowed_import_roots for page count, producer, and tier."""
        _current_auth_scope()
        res = await scheduler.inspect_document(file_path)
        return InspectDocumentResponse.model_validate(res)

    @mcp.tool(structured_output=True)
    async def ocr_submit_job(
        file_path: str,
        engine: str = "auto",
        chunk_pages: int = 25,
        method: str = "auto",
        allow_cloud: bool | None = None,
    ) -> SubmitJobResponse:
        """Submit an asynchronous chunked OCR job and immediately return a durable `job_id`."""
        res = await scheduler.submit_job(
            auth_scope=_current_auth_scope(),
            raw_file_path=file_path,
            engine=engine,
            chunk_pages=chunk_pages,
            method=method,
            allow_cloud=allow_cloud,
        )
        return SubmitJobResponse.model_validate(res)

    @mcp.tool(structured_output=True)
    async def ocr_job_status(job_id: str) -> JobStatusResponse:
        """Query async job status, chunk state counts, and structural/delivery QA summary."""
        auth_scope = _current_auth_scope()
        res = await asyncio.to_thread(
            scheduler.get_job_status, auth_scope=auth_scope, job_id=job_id
        )
        return JobStatusResponse.model_validate(res)

    @mcp.tool(structured_output=True)
    async def ocr_read_result(
        job_id: str,
        offset: int = 0,
        limit: int = DEFAULT_READ_LIMIT_BYTES,
        variant: Literal["raw", "clean"] = "raw",
    ) -> ReadResultResponse:
        """Read a bounded UTF-8 slice of a job's raw or clean Markdown within `auth_scope`."""
        auth_scope = _current_auth_scope()
        res = await asyncio.to_thread(
            scheduler.read_result,
            auth_scope=auth_scope,
            job_id=job_id,
            offset=offset,
            limit=limit,
            variant=variant,
        )
        return ReadResultResponse.model_validate(res)

    @mcp.tool(structured_output=True)
    async def ocr_render_qa_pages(
        job_id: str,
        pages: list[int] | None = None,
        dpi: int | None = None,
    ) -> RenderQaPagesResponse:
        """Render canonical snapshot pages to bounded PNG files for visual QA inspection."""
        res = await scheduler.render_qa_pages(
            auth_scope=_current_auth_scope(),
            job_id=job_id,
            pages=pages,
            dpi=dpi,
        )
        return RenderQaPagesResponse.model_validate(res)

    @mcp.tool(structured_output=True)
    async def ocr_cancel_job(job_id: str) -> CancelJobResponse:
        """Cancel an active job locally and request cancellation on remote tasks."""
        res = await scheduler.cancel_job(auth_scope=_current_auth_scope(), job_id=job_id)
        return CancelJobResponse.model_validate(res)

    @mcp.tool(structured_output=True)
    async def ocr_list_jobs(limit: int = 20) -> ListJobsResponse:
        """List recent OCR jobs belonging to the caller's `auth_scope`."""
        auth_scope = _current_auth_scope()
        res = await asyncio.to_thread(scheduler.list_jobs, auth_scope=auth_scope, limit=limit)
        return ListJobsResponse.model_validate(res)

    return mcp


def create_asgi_app(
    config: OrchestratorConfig,
    *,
    scheduler: JobScheduler | None = None,
    oauth_verifier: OAuth2TokenVerifier | None = None,
    dev_no_auth: bool = False,
    bind_host: str | None = None,
) -> ASGIApp:
    """Build the full Starlette + stateless FastMCP ASGI app wrapped with SecurityMiddleware."""
    config.validate_runtime_invariants()
    effective_host = bind_host or config.server.host
    if dev_no_auth and not _is_loopback_host(effective_host):
        raise ValueError(
            f"Refusing dev_no_auth=True on non-loopback bind host '{effective_host}'."
        )

    active_verifier = oauth_verifier or (
        OAuth2TokenVerifier(config.server.oauth2) if config.server.oauth2.enabled else None
    )
    active_scheduler = scheduler or JobScheduler(
        config, providers=build_providers_from_config(config)
    )
    mcp = create_mcp_server(config, active_scheduler)
    inner_mcp_app = mcp.streamable_http_app()

    async def _healthz(_request: Request) -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "service": "ocr-orchestrator-mcp", "stateless_http": True}
        )

    async def _oauth_metadata(request: Request) -> JSONResponse:
        assert active_verifier is not None
        default_res = str(request.base_url).rstrip("/") + config.server.mcp_path
        return JSONResponse(active_verifier.protected_resource_metadata(default_res))

    @asynccontextmanager
    async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
        await active_scheduler.startup()
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            try:
                await active_scheduler.shutdown()
            finally:
                if active_verifier is not None:
                    await active_verifier.aclose()

    routes: list[Route | Mount] = [Route("/healthz", _healthz, methods=["GET"])]
    if active_verifier is not None:
        routes.append(
            Route("/.well-known/oauth-protected-resource", _oauth_metadata, methods=["GET"])
        )
    routes.append(Mount("/", app=inner_mcp_app))

    starlette_app = Starlette(routes=routes, lifespan=_lifespan)
    return SecurityMiddleware(
        starlette_app,
        mcp_path=config.server.mcp_path,
        bearer_token_env=config.server.bearer_token_env,
        auth_principal_id=config.server.auth_principal_id,
        auth_tokens=config.server.auth_tokens,
        allowed_hosts=config.server.allowed_hosts,
        allowed_origins=config.server.allowed_origins,
        max_request_body_bytes=config.server.max_request_body_bytes,
        oauth_verifier=active_verifier,
        dev_no_auth=dev_no_auth,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run stateless Streamable HTTP OCR MCP server"
    )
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
        help="Disable Bearer token check for local loopback development only",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    host = args.host or cfg.server.host
    port = args.port or cfg.server.port

    if args.dev_no_auth and not _is_loopback_host(host):
        raise SystemExit(
            f"Refusing --dev-no-auth on non-loopback host '{host}' (loopback only)."
        )

    if not args.dev_no_auth and cfg.server.oauth2.enabled:
        if not cfg.server.oauth2.introspection_url:
            hmac_env = cfg.server.oauth2.hmac_secret_env or ""
            if not hmac_env or not os.environ.get(hmac_env, "").strip():
                raise SystemExit(
                    "Refusing to start with oauth2.enabled=True without introspection_url "
                    f"or populated hmac_secret_env '{hmac_env}'."
                )
    elif not args.dev_no_auth and not cfg.server.auth_tokens:
        if not os.environ.get(cfg.server.bearer_token_env, "").strip():
            raise SystemExit(
                f"Refusing to start without {cfg.server.bearer_token_env} set "
                "(pass --dev-no-auth only on loopback hosts)."
            )

    app = create_asgi_app(cfg, dev_no_auth=args.dev_no_auth, bind_host=host)
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
