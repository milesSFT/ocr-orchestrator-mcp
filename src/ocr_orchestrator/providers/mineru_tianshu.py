"""REST provider for magicyuan876/mineru-tianshu verified against Phase 0 contract."""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from ocr_orchestrator.config import ProviderConfig
from ocr_orchestrator.providers.base import (
    CancelResult,
    ChunkOutput,
    PollResult,
    ProbeResult,
    ProviderDefiniteError,
    ProviderSubmissionUnknownError,
    SubmitResult,
)

MARKDOWN_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
OUTPUT_PREFIX = "/api/v1/files/output/"
DEFINITE_REJECT_STATUSES = frozenset({400, 401, 403, 404, 405, 413, 415, 422})
ACCEPTED_SUBMIT_STATUSES = frozenset({200, 201, 202})
MAX_POLL_BODY_BYTES = 50 * 1024 * 1024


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
        self._base_url = config.base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=60.0, pool=10.0),
            trust_env=config.trust_env,
            transport=transport,
        )
        self._auth_lock = asyncio.Lock()
        self._jwt_token: str | None = None
        self._jwt_expires_at: float = 0.0
        self._jwt_version: int = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def egress_class(self) -> str:
        return self._cfg.egress_class

    @property
    def target_identity(self) -> str:
        return self._base_url

    async def aclose(self) -> None:
        await self._client.aclose()

    def _is_jwt_mode(self) -> bool:
        return bool(not self._cfg.api_key_env and self._cfg.username and self._cfg.password_env)

    async def _get_auth_headers(
        self, *, failed_version: int | None = None
    ) -> tuple[dict[str, str], int | None]:
        if self._cfg.api_key_env:
            key = os.environ.get(self._cfg.api_key_env, "").strip()
            if not key:
                raise ProviderDefiniteError(
                    f"Missing API key env var '{self._cfg.api_key_env}'.",
                    retryable=False,
                )
            return {"X-API-Key": key}, None

        if not (self._cfg.username and self._cfg.password_env):
            return {}, None

        async with self._auth_lock:
            now = time.monotonic()
            token_fresh = bool(self._jwt_token and now < self._jwt_expires_at - 30)
            if token_fresh and (failed_version is None or self._jwt_version != failed_version):
                return {"Authorization": f"Bearer {self._jwt_token}"}, self._jwt_version

            password = os.environ.get(self._cfg.password_env, "").strip()
            if not password:
                raise ProviderDefiniteError(
                    f"Missing password env var '{self._cfg.password_env}'.",
                    retryable=False,
                )
            try:
                resp = await self._client.post(
                    "/api/v1/auth/login",
                    json={"username": self._cfg.username, "password": password},
                )
            except httpx.HTTPError as exc:
                raise ProviderDefiniteError(
                    f"Tianshu login transport error before OCR submit: {exc}",
                    retryable=True,
                ) from exc

            if resp.status_code == 429 or resp.status_code >= 500:
                raise ProviderDefiniteError(
                    f"Tianshu login transient HTTP {resp.status_code}.",
                    retryable=True,
                )
            if resp.status_code != 200:
                raise ProviderDefiniteError(
                    f"Tianshu login failed with HTTP {resp.status_code}.",
                    retryable=False,
                )
            try:
                data = resp.json()
            except ValueError as exc:
                raise ProviderDefiniteError(
                    "Tianshu login returned invalid JSON.", retryable=False
                ) from exc
            if not isinstance(data, dict):
                raise ProviderDefiniteError(
                    "Tianshu login returned non-object payload.", retryable=False
                )
            raw_token = data.get("access_token")
            if not isinstance(raw_token, str) or not raw_token.strip():
                raise ProviderDefiniteError("Tianshu login returned empty token.", retryable=False)

            expires_in = float(data.get("expires_in") or 3600)
            self._jwt_token = raw_token.strip()
            self._jwt_expires_at = time.monotonic() + expires_in
            self._jwt_version += 1
            return {"Authorization": f"Bearer {self._jwt_token}"}, self._jwt_version

    async def _authed_request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        extra_headers = dict(kwargs.pop("headers", {}) or {})
        headers, token_ver = await self._get_auth_headers()
        resp = await self._client.request(
            method, url, headers={**headers, **extra_headers}, **kwargs
        )
        if resp.status_code == 401 and self._is_jwt_mode():
            refreshed, _ = await self._get_auth_headers(failed_version=token_ver)
            resp = await self._client.request(
                method, url, headers={**refreshed, **extra_headers}, **kwargs
            )
        return resp

    async def probe(self) -> ProbeResult:
        started = time.monotonic()
        try:
            health = await self._client.get("/api/v1/health")
            latency_ms = round((time.monotonic() - started) * 1000, 2)
            health_body = health.json() if health.status_code == 200 else {}
            if health.status_code != 200 or not isinstance(health_body, dict) or (
                health_body.get("status") != "healthy"
            ):
                return ProbeResult(
                    provider_name=self._name,
                    available=False,
                    latency_ms=latency_ms,
                    concurrency_slots=self._cfg.concurrency_slots,
                    network_alive=False,
                    authenticated=False,
                    accepting_tasks=False,
                    egress_class=self._cfg.egress_class,
                    detail=f"Unhealthy status HTTP {health.status_code}",
                )

            queue_depth: int | None = None
            authenticated = False
            detail = "healthy"
            try:
                q_resp = await self._authed_request("GET", "/api/v1/queue/stats")
                if q_resp.status_code == 200:
                    authenticated = True
                    q_body = q_resp.json()
                    raw_total = q_body.get("total") if isinstance(q_body, dict) else None
                    if isinstance(raw_total, int) and not isinstance(raw_total, bool):
                        queue_depth = raw_total
                else:
                    detail = f"auth_failed (queue_stats HTTP {q_resp.status_code})"
            except (httpx.HTTPError, ProviderDefiniteError, ValueError) as exc:
                detail = f"auth_unavailable ({exc})"

            accepting = authenticated
            return ProbeResult(
                provider_name=self._name,
                available=accepting,
                latency_ms=latency_ms,
                queue_depth=queue_depth,
                concurrency_slots=self._cfg.concurrency_slots,
                network_alive=True,
                authenticated=authenticated,
                accepting_tasks=accepting,
                egress_class=self._cfg.egress_class,
                detail=detail,
            )
        except (httpx.HTTPError, ValueError) as exc:
            latency_ms = round((time.monotonic() - started) * 1000, 2)
            return ProbeResult(
                provider_name=self._name,
                available=False,
                latency_ms=latency_ms,
                concurrency_slots=self._cfg.concurrency_slots,
                network_alive=False,
                authenticated=False,
                accepting_tasks=False,
                egress_class=self._cfg.egress_class,
                detail=str(exc),
            )

    async def submit_chunk(
        self,
        chunk_pdf_path: Path,
        *,
        backend: str | None = None,
        method: str | None = None,
    ) -> SubmitResult:
        """Submit PDF chunk with strict pre-send vs post-send error domains."""
        form_data = {
            "backend": backend or self._cfg.default_backend,
            "method": method or self._cfg.default_method,
            "dump_content_list": "true",
            "dump_markdown": "true",
        }
        # Phase 1: pre-send auth & local file preparation (never treated as submission_unknown)
        try:
            headers, token_ver = await self._get_auth_headers()
        except ProviderDefiniteError:
            raise
        if not chunk_pdf_path.is_file():
            raise ProviderDefiniteError(
                f"Chunk file missing before submit: {chunk_pdf_path}", retryable=False
            )

        # Phase 2: send OCR POST (streaming from file handle)
        with chunk_pdf_path.open("rb") as fh:
            resp = await self._send_submit_post(
                chunk_pdf_path.name, fh, form_data, headers, token_ver
            )

        # Phase 3: interpret POST response (strictly explicit 200/201/202 success)
        if resp.status_code in DEFINITE_REJECT_STATUSES:
            raise ProviderDefiniteError(
                f"Tianshu rejected submit HTTP {resp.status_code}: {resp.text[:200]}",
                retryable=False,
            )
        if resp.status_code not in ACCEPTED_SUBMIT_STATUSES:
            raise ProviderSubmissionUnknownError(
                f"Ambiguous HTTP {resp.status_code} on submit without idempotency key: "
                f"{resp.text[:200]}"
            )

        try:
            body = resp.json()
        except ValueError as exc:
            raise ProviderSubmissionUnknownError(
                f"Tianshu returned non-JSON HTTP {resp.status_code} after submit: {exc}"
            ) from exc

        if not isinstance(body, dict):
            raise ProviderSubmissionUnknownError(
                f"Tianshu returned non-object JSON after submit: {type(body).__name__}"
            )

        raw_task_id = body.get("task_id")
        if not isinstance(raw_task_id, str) or not raw_task_id.strip():
            raise ProviderSubmissionUnknownError(
                "Tianshu returned HTTP 2xx without valid string task_id."
            )

        raw_status = body.get("status")
        status_str = raw_status if isinstance(raw_status, str) and raw_status else "pending"
        return SubmitResult(remote_task_id=raw_task_id.strip(), raw_status=status_str)

    async def _send_submit_post(
        self,
        filename: str,
        fh: Any,
        form_data: dict[str, str],
        headers: dict[str, str],
        token_ver: int | None,
    ) -> httpx.Response:
        try:
            resp = await self._client.post(
                "/api/v1/tasks/submit",
                headers=headers,
                files={"file": (filename, fh, "application/pdf")},
                data=form_data,
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderDefiniteError(
                f"Connection failed before send: {exc}", retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderSubmissionUnknownError(
                f"Submit transport error after sending payload: {exc}"
            ) from exc

        if resp.status_code == 401 and self._is_jwt_mode():
            refreshed, _ = await self._get_auth_headers(failed_version=token_ver)
            fh.seek(0)
            try:
                resp = await self._client.post(
                    "/api/v1/tasks/submit",
                    headers=refreshed,
                    files={"file": (filename, fh, "application/pdf")},
                    data=form_data,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                raise ProviderDefiniteError(
                    f"Connection failed on JWT-refreshed submit: {exc}", retryable=True
                ) from exc
            except httpx.HTTPError as exc:
                raise ProviderSubmissionUnknownError(
                    f"Submit transport error after JWT refresh: {exc}"
                ) from exc
        return resp

    def _trusted_task_prefixes(
        self, remote_task_id: str, body: dict[str, Any], data: dict[str, Any]
    ) -> tuple[set[str], str | None]:
        """Require consistent single authoritative task directory namespace."""
        derived: dict[str, str] = {}
        result_path = body.get("result_path")
        if isinstance(result_path, str) and result_path.strip():
            leaf = PurePosixPath(result_path.replace("\\", "/").rstrip("/")).name
            if leaf and leaf not in {".", "..", "output"}:
                derived["result_path"] = leaf
        for key in ("pdf_path", "markdown_file", "json_file"):
            val = data.get(key)
            if isinstance(val, str) and "/" in val.replace("\\", "/"):
                head = PurePosixPath(val.replace("\\", "/").lstrip("/")).parts[0]
                if head and head not in {".", ".."}:
                    derived[key] = head

        unique_dirs = set(derived.values())
        if len(unique_dirs) > 1:
            return set(), f"Contradictory task output directories in metadata: {derived}"
        if len(unique_dirs) == 1:
            return unique_dirs, None
        return {remote_task_id}, None

    def _extract_image_targets(
        self, markdown: str, page_json: list[dict[str, Any]] | None
    ) -> list[str]:
        seen: dict[str, None] = {}
        for match in MARKDOWN_IMAGE_RE.finditer(markdown):
            raw_target = match.group(2).strip()
            if " " in raw_target and (raw_target.endswith('"') or raw_target.endswith("'")):
                raw_target = raw_target.split(None, 1)[0]
            if raw_target:
                seen.setdefault(raw_target, None)
        if isinstance(page_json, list):
            for item in page_json:
                if not isinstance(item, dict):
                    continue
                img_path = item.get("img_path")
                if isinstance(img_path, str) and img_path.strip():
                    seen.setdefault(img_path.strip(), None)
        return list(seen.keys())

    def _normalize_owned_output_relpath(
        self, raw_target: str, trusted_prefixes: set[str]
    ) -> tuple[str, str] | None:
        """Return `(rel_under_output, rel_within_task)` only when owned by this task."""
        cleaned = raw_target.strip().strip("<>")
        if not cleaned or "?" in cleaned or "#" in cleaned or "\\" in cleaned:
            return None
        parsed = urlparse(cleaned)
        if parsed.scheme or parsed.netloc:
            return None
        path_only = parsed.path

        if path_only.startswith(OUTPUT_PREFIX):
            rel = path_only[len(OUTPUT_PREFIX) :].lstrip("/")
        elif path_only.startswith(OUTPUT_PREFIX.lstrip("/")):
            rel = path_only[len(OUTPUT_PREFIX.lstrip("/")) :].lstrip("/")
        else:
            return None

        parts = PurePosixPath(rel).parts
        if len(parts) < 2 or any(part in ("", ".", "..") for part in parts):
            return None
        if parts[0] not in trusted_prefixes:
            return None
        rel_within_task = "/".join(parts[1:])
        return rel, rel_within_task

    async def _stream_image_bytes(self, rel_under_output: str) -> bytes:
        url = f"{OUTPUT_PREFIX}{quote(rel_under_output, safe='/')}"
        headers, token_ver = await self._get_auth_headers()
        for attempt in range(2):
            async with self._client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 401 and attempt == 0 and self._is_jwt_mode():
                    headers, token_ver = await self._get_auth_headers(failed_version=token_ver)
                    continue
                if resp.status_code != 200:
                    raise ProviderDefiniteError(
                        f"Image download HTTP {resp.status_code} for {rel_under_output}",
                        retryable=False,
                    )
                ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if ctype and not ctype.startswith("image/"):
                    raise ProviderDefiniteError(
                        f"Rejected non-image content-type '{ctype}' for {rel_under_output}",
                        retryable=False,
                    )
                content_len = resp.headers.get("content-length")
                if content_len and content_len.isdigit():
                    if int(content_len) > self._cfg.max_image_bytes:
                        raise ProviderDefiniteError(
                            f"Image exceeds max_image_bytes ({content_len})", retryable=False
                        )
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    buf.extend(chunk)
                    if len(buf) > self._cfg.max_image_bytes:
                        raise ProviderDefiniteError(
                            f"Image stream exceeded max_image_bytes ({self._cfg.max_image_bytes})",
                            retryable=False,
                        )
                return bytes(buf)
        raise ProviderDefiniteError(
            "Image download unauthorized after JWT refresh", retryable=False
        )

    async def _download_task_images(
        self,
        *,
        remote_task_id: str,
        body: dict[str, Any],
        data: dict[str, Any],
        markdown: str,
        page_json: list[dict[str, Any]] | None,
    ) -> tuple[str, dict[str, bytes], list[str]]:
        trusted_prefixes, ns_err = self._trusted_task_prefixes(remote_task_id, body, data)
        targets = self._extract_image_targets(markdown, page_json)
        images: dict[str, bytes] = {}
        warnings: list[str] = []
        rewrites: dict[str, str] = {}
        total_bytes = 0
        attempted_downloads = 0

        if ns_err is not None:
            warnings.append(ns_err)
            return markdown, images, warnings

        for target in targets:
            normalized = self._normalize_owned_output_relpath(target, trusted_prefixes)
            if normalized is None:
                if OUTPUT_PREFIX in target or target.startswith(("http://", "https://", "/")):
                    warnings.append(f"Skipped unauthorized image reference: {target}")
                continue
            if attempted_downloads >= self._cfg.max_images_per_chunk:
                warnings.append(f"Image attempt limit reached ({self._cfg.max_images_per_chunk}).")
                break
            attempted_downloads += 1
            rel_output, rel_within_task = normalized
            try:
                payload = await self._stream_image_bytes(rel_output)
            except (httpx.HTTPError, ProviderDefiniteError) as exc:
                warnings.append(f"Skipped image '{rel_within_task}': {exc}")
                continue
            if total_bytes + len(payload) > self._cfg.max_total_image_bytes:
                warnings.append("Chunk image byte budget exceeded; remaining images skipped.")
                break
            total_bytes += len(payload)
            images[rel_within_task] = payload
            rewrites[target] = rel_within_task

        if not rewrites:
            return markdown, images, warnings

        def _replace_md(match: re.Match[str]) -> str:
            alt, target = match.group(1), match.group(2)
            key = target.strip().split(None, 1)[0] if " " in target.strip() else target.strip()
            if key in rewrites:
                return f"![{alt}]({rewrites[key]})"
            return match.group(0)

        return MARKDOWN_IMAGE_RE.sub(_replace_md, markdown), images, warnings

    async def poll_task(self, remote_task_id: str) -> PollResult:
        if (
            not remote_task_id
            or "/" in remote_task_id
            or "\\" in remote_task_id
            or ".." in remote_task_id
        ):
            return PollResult(
                state="observation_unavailable",
                error_message=f"Unsafe remote_task_id '{remote_task_id}'",
            )
        try:
            resp = await self._authed_request(
                "GET", f"/api/v1/tasks/{quote(remote_task_id, safe='')}?format=both"
            )
        except (httpx.HTTPError, ProviderDefiniteError) as exc:
            return PollResult(
                state="observation_unavailable",
                error_message=f"Poll transport/auth error: {exc}",
            )

        if resp.status_code >= 400:
            return PollResult(
                state="observation_unavailable",
                error_message=f"Poll HTTP {resp.status_code}: {resp.text[:200]}",
            )
        if len(resp.content) > MAX_POLL_BODY_BYTES:
            return PollResult(
                state="observation_unavailable",
                error_message=f"Poll body size {len(resp.content)} exceeds {MAX_POLL_BODY_BYTES}",
            )

        try:
            body = resp.json()
        except ValueError as exc:
            return PollResult(
                state="observation_unavailable",
                error_message=f"Poll returned invalid JSON: {exc}",
            )
        if not isinstance(body, dict):
            return PollResult(
                state="observation_unavailable",
                error_message=f"Poll returned non-object JSON: {type(body).__name__}",
            )
        resp_tid = body.get("task_id")
        if resp_tid is not None and str(resp_tid) != remote_task_id:
            return PollResult(
                state="observation_unavailable",
                error_message=f"Poll task_id mismatch: expected {remote_task_id}, got {resp_tid}",
            )

        raw_status = str(body.get("status") or "").lower()
        if raw_status in {"pending", "queued", "processing", "running"}:
            return PollResult(state="running")
        if raw_status in {"cancelled", "canceled"}:
            return PollResult(
                state="remote_canceled",
                error_message=str(body.get("error_message") or "Remote task canceled"),
            )
        if raw_status in {"failed", "error"}:
            return PollResult(
                state="remote_failed",
                error_message=str(body.get("error_message") or "Remote task failed"),
            )
        if raw_status not in {"completed", "success", "done"}:
            return PollResult(
                state="observation_unavailable",
                error_message=f"Unrecognized remote status '{raw_status}'",
            )

        data = body.get("data") if isinstance(body.get("data"), dict) else {}
        markdown = str(data.get("content") or "")
        raw_json = data.get("json_content")
        page_json = raw_json if isinstance(raw_json, list) else None
        rewritten_md, images, img_warnings = await self._download_task_images(
            remote_task_id=remote_task_id,
            body=body,
            data=data,
            markdown=markdown,
            page_json=page_json,
        )
        return PollResult(
            state="completed",
            output=ChunkOutput(
                markdown=rewritten_md,
                page_json=page_json,
                images=images,
                warnings=img_warnings,
            ),
        )

    async def cancel_task(self, remote_task_id: str) -> CancelResult:
        try:
            resp = await self._authed_request("POST", f"/api/v1/tasks/{remote_task_id}/cancel")
        except (httpx.HTTPError, ProviderDefiniteError) as exc:
            return CancelResult(
                request_sent=False,
                upstream_confirmed=False,
                detail=f"Cancel transport/auth error: {exc}",
            )

        if resp.status_code != 200:
            return CancelResult(
                request_sent=True,
                upstream_confirmed=False,
                detail=f"Cancel HTTP {resp.status_code}: {resp.text[:200]}",
            )
        try:
            body = resp.json()
        except ValueError:
            return CancelResult(
                request_sent=True,
                upstream_confirmed=False,
                detail="Cancel response was not valid JSON",
            )
        confirmed = isinstance(body, dict) and body.get("success") is True
        return CancelResult(
            request_sent=True,
            upstream_confirmed=confirmed,
            remote_terminal=confirmed,
            detail=str(body.get("message") or "") if isinstance(body, dict) else None,
        )
