"""REST provider for magicyuan876/mineru-tianshu verified against Phase 0 contract."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from ocr_orchestrator.config import ProviderConfig
from ocr_orchestrator.providers.base import (
    ChunkOutput,
    PollResult,
    ProbeResult,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
    SubmitResult,
)

OUTPUT_IMAGE_URL_RE = re.compile(r"(/api/v1/files/output/[^\s)\"']+)")


class MineruTianshuProvider:
    """HTTP client targeting mineru-tianshu `/api/v1/*` endpoints."""

    def __init__(
        self,
        provider_name: str,
        config: ProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not config.base_url:
            raise ValueError(f"Provider '{provider_name}' requires base_url.")
        self._name = provider_name
        self._cfg = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0),
            trust_env=config.trust_env,
            transport=transport,
        )
        self._jwt_token: str | None = None
        self._jwt_expires_at: float = 0.0

    @property
    def name(self) -> str:
        return self._name

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _get_auth_headers(self, *, force_refresh: bool = False) -> dict[str, str]:
        if self._cfg.api_key_env:
            key = os.environ.get(self._cfg.api_key_env, "").strip()
            if not key:
                raise ProviderDefiniteError(
                    f"Missing API key env var '{self._cfg.api_key_env}'.",
                    retryable=False,
                )
            return {"X-API-Key": key}

        if self._cfg.username and self._cfg.password_env:
            now = time.monotonic()
            if not force_refresh and self._jwt_token and now < self._jwt_expires_at - 30:
                return {"Authorization": f"Bearer {self._jwt_token}"}

            password = os.environ.get(self._cfg.password_env, "").strip()
            if not password:
                raise ProviderDefiniteError(
                    f"Missing password env var '{self._cfg.password_env}'.",
                    retryable=False,
                )
            resp = await self._client.post(
                "/api/v1/auth/login",
                json={"username": self._cfg.username, "password": password},
            )
            if resp.status_code != 200:
                raise ProviderDefiniteError(
                    f"Tianshu login failed with HTTP {resp.status_code}.",
                    retryable=False,
                )
            data = resp.json()
            token = str(data.get("access_token") or "")
            if not token:
                raise ProviderDefiniteError("Tianshu login returned empty token.", retryable=False)
            expires_in = float(data.get("expires_in") or 3600)
            self._jwt_token = token
            self._jwt_expires_at = now + expires_in
            return {"Authorization": f"Bearer {token}"}

        return {}

    async def _authed_request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        headers = await self._get_auth_headers(force_refresh=False)
        merged_headers = {**headers, **kwargs.pop("headers", {})}
        resp = await self._client.request(method, url, headers=merged_headers, **kwargs)
        if resp.status_code == 401 and self._cfg.username and self._cfg.password_env:
            refreshed = await self._get_auth_headers(force_refresh=True)
            resp = await self._client.request(method, url, headers=refreshed, **kwargs)
        return resp

    async def probe(self) -> ProbeResult:
        started = time.monotonic()
        try:
            health = await self._client.get("/api/v1/health")
            latency_ms = round((time.monotonic() - started) * 1000, 2)
            if health.status_code != 200 or health.json().get("status") != "healthy":
                return ProbeResult(
                    provider_name=self._name,
                    available=False,
                    latency_ms=latency_ms,
                    concurrency_slots=self._cfg.concurrency_slots,
                    detail=f"Unhealthy status HTTP {health.status_code}",
                )

            queue_depth: int | None = None
            detail = "healthy"
            try:
                q_resp = await self._authed_request("GET", "/api/v1/queue/stats")
                if q_resp.status_code == 200:
                    q_body = q_resp.json()
                    raw_total = q_body.get("total")
                    if isinstance(raw_total, int):
                        queue_depth = raw_total
                else:
                    detail = f"healthy (queue_stats HTTP {q_resp.status_code})"
            except (httpx.HTTPError, ProviderDefiniteError) as exc:
                detail = f"healthy (queue_stats unavailable: {exc})"

            return ProbeResult(
                provider_name=self._name,
                available=True,
                latency_ms=latency_ms,
                queue_depth=queue_depth,
                concurrency_slots=self._cfg.concurrency_slots,
                detail=detail,
            )
        except (httpx.HTTPError, ValueError) as exc:
            latency_ms = round((time.monotonic() - started) * 1000, 2)
            return ProbeResult(
                provider_name=self._name,
                available=False,
                latency_ms=latency_ms,
                concurrency_slots=self._cfg.concurrency_slots,
                detail=str(exc),
            )

    async def submit_chunk(
        self,
        chunk_pdf_path: Path,
        *,
        backend: str | None = None,
        method: str | None = None,
    ) -> SubmitResult:
        form_data = {
            "backend": backend or self._cfg.default_backend,
            "method": method or self._cfg.default_method,
            "dump_content_list": "true",
            "dump_markdown": "true",
        }
        payload_bytes = chunk_pdf_path.read_bytes()
        try:
            headers = await self._get_auth_headers(force_refresh=False)
            resp = await self._client.post(
                "/api/v1/tasks/submit",
                headers=headers,
                files={"file": (chunk_pdf_path.name, payload_bytes, "application/pdf")},
                data=form_data,
            )
            if resp.status_code == 401 and self._cfg.username and self._cfg.password_env:
                headers = await self._get_auth_headers(force_refresh=True)
                resp = await self._client.post(
                    "/api/v1/tasks/submit",
                    headers=headers,
                    files={"file": (chunk_pdf_path.name, payload_bytes, "application/pdf")},
                    data=form_data,
                )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderDefiniteError(f"Connection failed: {exc}", retryable=True) from exc
        except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.RemoteProtocolError) as exc:
            raise ProviderSubmissionUnknownError(
                f"Submit response lost after sending payload: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderSubmissionUnknownError(f"Ambiguous HTTP error on submit: {exc}") from exc

        if resp.status_code in (429, 500, 502, 503, 504):
            raise ProviderDefiniteError(
                f"Tianshu transient HTTP {resp.status_code}: {resp.text[:200]}",
                retryable=True,
            )
        if resp.status_code >= 400:
            raise ProviderDefiniteError(
                f"Tianshu rejected submit HTTP {resp.status_code}: {resp.text[:200]}",
                retryable=False,
            )

        body = resp.json()
        task_id = str(body.get("task_id") or "")
        if not task_id:
            raise ProviderSubmissionUnknownError(
                "Tianshu returned HTTP 200 without task_id."
            )
        return SubmitResult(remote_task_id=task_id, raw_status=str(body.get("status") or "pending"))

    async def _download_referenced_images(self, markdown: str) -> tuple[str, dict[str, bytes]]:
        images: dict[str, bytes] = {}
        rewritten = markdown
        matches = list(dict.fromkeys(OUTPUT_IMAGE_URL_RE.findall(markdown)))
        for url_path in matches:
            resp = await self._authed_request("GET", url_path)
            if resp.status_code == 200:
                fname = Path(url_path.split("?", 1)[0]).name
                if fname:
                    images[fname] = resp.content
                    rewritten = rewritten.replace(url_path, f"images/{fname}")
        return rewritten, images

    async def poll_task(self, remote_task_id: str) -> PollResult:
        try:
            resp = await self._authed_request("GET", f"/api/v1/tasks/{remote_task_id}?format=both")
        except httpx.HTTPError as exc:
            raise ProviderDefiniteError(f"Poll transport error: {exc}", retryable=True) from exc

        if resp.status_code == 404:
            return PollResult(state="failed", error_message=f"Remote task {remote_task_id} 404")
        if resp.status_code >= 500 or resp.status_code == 429:
            raise ProviderDefiniteError(
                f"Poll transient HTTP {resp.status_code}", retryable=True
            )
        if resp.status_code >= 400:
            return PollResult(
                state="failed",
                error_message=f"Poll HTTP {resp.status_code}: {resp.text[:200]}",
            )

        body = resp.json()
        raw_status = str(body.get("status") or "").lower()
        if raw_status in {"pending", "queued", "processing", "running"}:
            return PollResult(state="running")
        if raw_status in {"cancelled", "canceled"}:
            return PollResult(state="canceled", error_message=body.get("error_message"))
        if raw_status in {"failed", "error"}:
            return PollResult(
                state="failed",
                error_message=str(body.get("error_message") or "Remote task failed"),
            )
        if raw_status not in {"completed", "success", "done"}:
            return PollResult(state="running")

        data = body.get("data") if isinstance(body.get("data"), dict) else {}
        markdown = str(data.get("content") or "")
        raw_json = data.get("json_content")
        page_json = raw_json if isinstance(raw_json, list) else None
        rewritten_md, images = await self._download_referenced_images(markdown)
        return PollResult(
            state="completed",
            output=ChunkOutput(markdown=rewritten_md, page_json=page_json, images=images),
        )

    async def cancel_task(self, remote_task_id: str) -> bool:
        try:
            resp = await self._authed_request("POST", f"/api/v1/tasks/{remote_task_id}/cancel")
            return resp.status_code == 200
        except (httpx.HTTPError, ProviderDefiniteError):
            return False
