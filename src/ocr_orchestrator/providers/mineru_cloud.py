"""REST provider for official MinerU Cloud API v4 (`https://mineru.net/api/v4`)."""

from __future__ import annotations

import fnmatch
import io
import json
import os
import posixpath
import tempfile
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import IO, Any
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

DEFAULT_CLOUD_V4_BASE_URL = "https://mineru.net/api/v4"
MAX_POLL_BODY_BYTES = 20 * 1024 * 1024
ZIP_STREAM_CHUNK_BYTES = 65536
ZIP_SPOOL_MAX_BYTES = 16 * 1024 * 1024
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})


class _OversizedEntryError(Exception):
    def __init__(self, bytes_read: int) -> None:
        super().__init__(f"Entry exceeded per-entry cap after {bytes_read} bytes")
        self.bytes_read = bytes_read


def _read_zip_entry_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_entry_bytes: int | None,
    remaining_budget: int,
) -> tuple[bytes, int]:
    """Stream one ZIP member in fixed chunks, enforcing real uncompressed byte budgets."""
    buf = bytearray()
    total_read = 0
    with zf.open(info, "r") as member:
        while True:
            chunk = member.read(ZIP_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > remaining_budget:
                raise ProviderDefiniteError(
                    "Result ZIP exceeds max_zip_uncompressed_bytes.", retryable=False
                )
            if max_entry_bytes is not None and total_read > max_entry_bytes:
                raise _OversizedEntryError(total_read)
            buf.extend(chunk)
    return bytes(buf), total_read


def _host_matches_allowlist(hostname: str, patterns: list[str]) -> bool:
    norm = hostname.strip().lower()
    if not norm or not patterns:
        return False
    return any(fnmatch.fnmatch(norm, pat.strip().lower()) for pat in patterns if pat.strip())


class MineruCloudProvider:
    """HTTP client targeting MinerU Official Cloud v4 pre-signed batch endpoints."""

    def __init__(
        self,
        provider_name: str,
        config: ProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if config.egress_class != "cloud":
            raise ValueError(
                f"MineruCloudProvider '{provider_name}' requires egress_class='cloud'."
            )
        self._name = provider_name
        self._cfg = config
        self._base_url = (config.base_url or DEFAULT_CLOUD_V4_BASE_URL).rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=120.0, pool=10.0),
            trust_env=config.trust_env,
            follow_redirects=False,
            transport=transport,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def egress_class(self) -> str:
        return "cloud"

    @property
    def target_identity(self) -> str:
        return self._base_url

    async def aclose(self) -> None:
        await self._client.aclose()

    def _get_api_key(self) -> str:
        env_var = self._cfg.api_key_env or "MINERU_API_KEY"
        token = os.environ.get(env_var, "").strip()
        if not token:
            raise ProviderDefiniteError(
                f"Missing MinerU Cloud API key env var '{env_var}'.",
                retryable=False,
            )
        return token

    async def probe(self) -> ProbeResult:
        started = time.monotonic()
        try:
            key = self._get_api_key()
        except ProviderDefiniteError as exc:
            return ProbeResult(
                provider_name=self._name,
                available=False,
                latency_ms=round((time.monotonic() - started) * 1000, 2),
                concurrency_slots=self._cfg.concurrency_slots,
                network_alive=False,
                authenticated=False,
                accepting_tasks=False,
                egress_class="cloud",
                detail=str(exc),
            )

        try:
            resp = await self._client.get(
                "/extract-results/batch/probe-health-check",
                headers={"Authorization": f"Bearer {key}", "Accept": "*/*"},
            )
            latency_ms = round((time.monotonic() - started) * 1000, 2)
            if resp.status_code in (401, 403):
                return ProbeResult(
                    provider_name=self._name,
                    available=False,
                    latency_ms=latency_ms,
                    concurrency_slots=self._cfg.concurrency_slots,
                    network_alive=True,
                    authenticated=False,
                    accepting_tasks=False,
                    egress_class="cloud",
                    detail=f"auth_failed (HTTP {resp.status_code})",
                )
            if resp.status_code == 429:
                return ProbeResult(
                    provider_name=self._name,
                    available=False,
                    latency_ms=latency_ms,
                    concurrency_slots=self._cfg.concurrency_slots,
                    network_alive=True,
                    authenticated=True,
                    accepting_tasks=False,
                    egress_class="cloud",
                    detail="rate_limited (HTTP 429)",
                )
            if 300 <= resp.status_code < 400:
                return ProbeResult(
                    provider_name=self._name,
                    available=False,
                    latency_ms=latency_ms,
                    concurrency_slots=self._cfg.concurrency_slots,
                    network_alive=True,
                    authenticated=False,
                    accepting_tasks=False,
                    egress_class="cloud",
                    detail=f"unexpected redirect HTTP {resp.status_code}",
                )
            if resp.status_code >= 500:
                return ProbeResult(
                    provider_name=self._name,
                    available=False,
                    latency_ms=latency_ms,
                    concurrency_slots=self._cfg.concurrency_slots,
                    network_alive=False,
                    authenticated=False,
                    accepting_tasks=False,
                    egress_class="cloud",
                    detail=f"upstream HTTP {resp.status_code}",
                )
            if 200 <= resp.status_code < 300 or resp.status_code in (400, 404):
                return ProbeResult(
                    provider_name=self._name,
                    available=True,
                    latency_ms=latency_ms,
                    concurrency_slots=self._cfg.concurrency_slots,
                    network_alive=True,
                    authenticated=True,
                    accepting_tasks=True,
                    egress_class="cloud",
                    detail="healthy",
                )
            return ProbeResult(
                provider_name=self._name,
                available=False,
                latency_ms=latency_ms,
                concurrency_slots=self._cfg.concurrency_slots,
                network_alive=True,
                authenticated=False,
                accepting_tasks=False,
                egress_class="cloud",
                detail=f"unexpected HTTP {resp.status_code}",
            )
        except httpx.HTTPError as exc:
            return ProbeResult(
                provider_name=self._name,
                available=False,
                latency_ms=round((time.monotonic() - started) * 1000, 2),
                concurrency_slots=self._cfg.concurrency_slots,
                network_alive=False,
                authenticated=False,
                accepting_tasks=False,
                egress_class="cloud",
                detail=str(exc),
            )

    def _validate_cdn_url(self, raw_url: str, allowed_hosts: list[str], kind: str) -> str:
        cleaned = raw_url.strip()
        if not cleaned or any(ord(c) < 32 or ord(c) == 127 for c in cleaned):
            raise ProviderDefiniteError(
                f"Rejected malformed or control-char {kind} URL.", retryable=False
            )
        try:
            parsed = urlparse(cleaned)
            _ = parsed.port
            hx_url = httpx.URL(cleaned)
        except (ValueError, httpx.InvalidURL) as exc:
            raise ProviderDefiniteError(f"Invalid {kind} URL: {exc}", retryable=False) from exc

        if parsed.scheme.lower() != "https" or not parsed.hostname:
            raise ProviderDefiniteError(
                f"Rejected non-HTTPS {kind} URL from MinerU Cloud response.", retryable=False
            )
        if parsed.username is not None or parsed.password is not None or hx_url.userinfo:
            raise ProviderDefiniteError(
                f"Rejected {kind} URL with embedded credentials.", retryable=False
            )
        if not _host_matches_allowlist(parsed.hostname, allowed_hosts):
            raise ProviderDefiniteError(
                f"Rejected untrusted {kind} host '{parsed.hostname}'.", retryable=False
            )
        return cleaned

    async def submit_chunk(
        self,
        chunk_pdf_path: Path,
        *,
        backend: str | None = None,
        method: str | None = None,
    ) -> SubmitResult:
        """Create batch pre-signed upload URL and upload raw binary without `Content-Type`."""
        key = self._get_api_key()
        if not chunk_pdf_path.is_file():
            raise ProviderDefiniteError(
                f"Chunk file missing before cloud submit: {chunk_pdf_path}", retryable=False
            )

        payload = {
            "files": [
                {
                    "name": chunk_pdf_path.name,
                    "is_ocr": method == "ocr",
                    "data_id": uuid.uuid4().hex[:12],
                    "enable_formula": True,
                    "enable_table": True,
                    "language": self._cfg.language,
                }
            ],
            "model_version": backend or self._cfg.model_version,
        }
        try:
            reg_resp = await self._client.post(
                "/file-urls/batch",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise ProviderDefiniteError(
                f"MinerU Cloud batch URL registration transport error: {exc}", retryable=True
            ) from exc

        if reg_resp.status_code in (400, 401, 403, 404, 422):
            raise ProviderDefiniteError(
                f"MinerU Cloud rejected /file-urls/batch HTTP {reg_resp.status_code}: "
                f"{reg_resp.text[:200]}",
                retryable=False,
            )
        if reg_resp.status_code >= 500 or reg_resp.status_code == 429:
            raise ProviderDefiniteError(
                f"MinerU Cloud transient /file-urls/batch HTTP {reg_resp.status_code}",
                retryable=True,
            )

        try:
            reg_body = reg_resp.json()
        except ValueError as exc:
            raise ProviderDefiniteError(
                f"Invalid JSON from /file-urls/batch: {exc}", retryable=True
            ) from exc

        if not isinstance(reg_body, dict) or reg_body.get("code") != 0:
            raise ProviderDefiniteError(
                f"MinerU Cloud /file-urls/batch failed: {reg_body}", retryable=False
            )
        data = reg_body.get("data") if isinstance(reg_body.get("data"), dict) else {}
        batch_id = data.get("batch_id")
        file_urls = data.get("file_urls")
        if (
            not isinstance(batch_id, str)
            or not batch_id.strip()
            or not isinstance(file_urls, list)
            or not file_urls
            or not isinstance(file_urls[0], str)
        ):
            raise ProviderDefiniteError(
                "MinerU Cloud /file-urls/batch missing batch_id or file_urls[0].",
                retryable=False,
            )

        upload_url = self._validate_cdn_url(
            file_urls[0], self._cfg.allowed_upload_hosts, "OSS upload"
        )
        raw_bytes = chunk_pdf_path.read_bytes()
        # Critical MinerU v4 contract: PUT binary with NO Content-Type header (avoids OSS 403).
        try:
            put_req = self._client.build_request("PUT", upload_url, content=raw_bytes)
        except (httpx.InvalidURL, ValueError) as exc:
            raise ProviderDefiniteError(
                f"Invalid OSS upload URL: {exc}", retryable=False
            ) from exc
        put_req.headers.pop("content-type", None)

        try:
            put_resp = await self._client.send(put_req)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderDefiniteError(
                f"OSS upload connection failed before send: {exc}", retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderSubmissionUnknownError(
                f"OSS PUT outcome unknown after sending bytes for batch_id={batch_id.strip()}: "
                f"{exc}"
            ) from exc

        if put_resp.status_code in (400, 401, 403):
            raise ProviderDefiniteError(
                f"OSS rejected PUT HTTP {put_resp.status_code}: {put_resp.text[:200]}",
                retryable=False,
            )
        if put_resp.status_code not in (200, 201, 204):
            raise ProviderSubmissionUnknownError(
                f"Ambiguous OSS PUT HTTP {put_resp.status_code} for batch {batch_id}"
            )

        return SubmitResult(remote_task_id=batch_id.strip(), raw_status="waiting-file")

    async def _download_and_extract_zip(self, zip_url: str) -> ChunkOutput:
        validated_url = self._validate_cdn_url(
            zip_url, self._cfg.allowed_download_hosts, "CDN ZIP"
        )
        total_zip_bytes = 0
        with tempfile.SpooledTemporaryFile(max_size=ZIP_SPOOL_MAX_BYTES) as spooled:
            async with self._client.stream("GET", validated_url) as resp:
                if resp.status_code != 200:
                    raise ProviderDefiniteError(
                        f"Result ZIP download HTTP {resp.status_code}", retryable=False
                    )
                content_len = resp.headers.get("content-length")
                if content_len and content_len.isdigit():
                    if int(content_len) > self._cfg.max_zip_bytes:
                        raise ProviderDefiniteError(
                            f"Result ZIP exceeds max_zip_bytes ({content_len})", retryable=False
                        )
                async for chunk in resp.aiter_bytes():
                    total_zip_bytes += len(chunk)
                    if total_zip_bytes > self._cfg.max_zip_bytes:
                        raise ProviderDefiniteError(
                            f"Result ZIP exceeded max_zip_bytes ({self._cfg.max_zip_bytes})",
                            retryable=False,
                        )
                    spooled.write(chunk)
            spooled.seek(0)
            return self._extract_safe_zip(spooled)

    def _extract_safe_zip(self, zip_source: bytes | IO[bytes]) -> ChunkOutput:
        markdown: str = ""
        page_json: list[dict[str, Any]] | None = None
        images: dict[str, bytes] = {}
        warnings: list[str] = []
        remaining_uncompressed = self._cfg.max_zip_uncompressed_bytes
        total_image_bytes = 0

        stream: IO[bytes] = io.BytesIO(zip_source) if isinstance(zip_source, bytes) else zip_source
        try:
            zf = zipfile.ZipFile(stream)
        except zipfile.BadZipFile as exc:
            raise ProviderDefiniteError(
                f"Invalid MinerU Cloud result ZIP: {exc}", retryable=False
            ) from exc

        md_entries: list[tuple[str, zipfile.ZipInfo]] = []
        clist_entries: list[tuple[str, zipfile.ZipInfo]] = []
        img_entries: list[tuple[str, zipfile.ZipInfo]] = []

        with zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                is_symlink = ((info.external_attr >> 16) & 0o170000) == 0o120000
                if is_symlink:
                    raise ProviderDefiniteError(
                        "Rejected symlink entry inside result ZIP.", retryable=False
                    )
                raw_name = info.filename.replace("\\", "/")
                norm = posixpath.normpath(raw_name)
                if (
                    raw_name.startswith("/")
                    or ":" in raw_name
                    or norm.startswith("..")
                    or ".." in PurePosixPath(norm).parts
                ):
                    raise ProviderDefiniteError(
                        f"Rejected traversal path '{info.filename}' inside result ZIP.",
                        retryable=False,
                    )
                lower = norm.lower()
                if lower.endswith(".md"):
                    md_entries.append((norm, info))
                elif lower.endswith("content_list.json"):
                    clist_entries.append((norm, info))
                elif PurePosixPath(lower).suffix in IMAGE_EXTENSIONS:
                    img_entries.append((norm, info))

            md_entries.sort(
                key=lambda item: (
                    0 if PurePosixPath(item[0].lower()).name == "full.md" else 1,
                    item[0],
                )
            )
            if md_entries:
                md_bytes, md_read = _read_zip_entry_bounded(
                    zf,
                    md_entries[0][1],
                    max_entry_bytes=None,
                    remaining_budget=remaining_uncompressed,
                )
                remaining_uncompressed -= md_read
                markdown = md_bytes.decode("utf-8", errors="replace")

            clist_entries.sort(
                key=lambda item: (
                    0 if item[0].lower().endswith("_content_list.json") else 1,
                    item[0],
                )
            )
            for _norm, cinfo in clist_entries:
                cl_bytes, cl_read = _read_zip_entry_bounded(
                    zf,
                    cinfo,
                    max_entry_bytes=None,
                    remaining_budget=remaining_uncompressed,
                )
                remaining_uncompressed -= cl_read
                try:
                    parsed = json.loads(cl_bytes.decode("utf-8"))
                except ValueError:
                    continue
                if isinstance(parsed, list):
                    page_json = [item for item in parsed if isinstance(item, dict)]
                    break

            img_entries.sort(key=lambda item: item[0])
            for norm, img_info in img_entries:
                if len(images) >= self._cfg.max_images_per_chunk:
                    warnings.append(
                        "Image attempt limit reached: cloud ZIP image count limit reached; "
                        "extra images skipped."
                    )
                    break
                try:
                    img_data, img_read = _read_zip_entry_bounded(
                        zf,
                        img_info,
                        max_entry_bytes=self._cfg.max_image_bytes,
                        remaining_budget=remaining_uncompressed,
                    )
                except _OversizedEntryError as exc:
                    remaining_uncompressed -= exc.bytes_read
                    warnings.append(f"Skipped image '{norm}': exceeds max_image_bytes.")
                    continue
                remaining_uncompressed -= img_read
                if total_image_bytes + len(img_data) > self._cfg.max_total_image_bytes:
                    warnings.append(
                        f"Skipped image '{norm}': cloud ZIP total image byte budget exceeded."
                    )
                    continue
                total_image_bytes += len(img_data)
                images[norm] = img_data

        return ChunkOutput(
            markdown=markdown,
            page_json=page_json,
            images=images,
            warnings=warnings,
        )

    async def poll_task(self, remote_task_id: str) -> PollResult:
        if (
            not remote_task_id
            or "/" in remote_task_id
            or "\\" in remote_task_id
            or ".." in remote_task_id
        ):
            return PollResult(
                state="observation_unavailable",
                error_message=f"Unsafe cloud batch_id '{remote_task_id}'",
            )
        try:
            key = self._get_api_key()
            poll_buf = bytearray()
            async with self._client.stream(
                "GET",
                f"/extract-results/batch/{quote(remote_task_id, safe='')}",
                headers={"Authorization": f"Bearer {key}", "Accept": "*/*"},
            ) as resp:
                status_code = resp.status_code
                content_len = resp.headers.get("content-length")
                if content_len and content_len.isdigit() and int(content_len) > MAX_POLL_BODY_BYTES:
                    return PollResult(
                        state="observation_unavailable",
                        error_message=f"MinerU Cloud poll body exceeds {MAX_POLL_BODY_BYTES} bytes",
                    )
                if status_code >= 400:
                    return PollResult(
                        state="observation_unavailable",
                        error_message=f"MinerU Cloud poll HTTP {status_code}",
                    )
                async for chunk in resp.aiter_bytes():
                    poll_buf.extend(chunk)
                    if len(poll_buf) > MAX_POLL_BODY_BYTES:
                        return PollResult(
                            state="observation_unavailable",
                            error_message=(
                                f"MinerU Cloud poll body exceeds {MAX_POLL_BODY_BYTES} bytes"
                            ),
                        )
        except (httpx.HTTPError, httpx.InvalidURL, ProviderDefiniteError) as exc:
            return PollResult(
                state="observation_unavailable",
                error_message=f"MinerU Cloud poll error: {exc}",
            )

        try:
            body = json.loads(bytes(poll_buf).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return PollResult(
                state="observation_unavailable",
                error_message=f"MinerU Cloud poll invalid JSON: {exc}",
            )

        if not isinstance(body, dict) or body.get("code") != 0:
            return PollResult(
                state="observation_unavailable",
                error_message=f"MinerU Cloud poll returned error body: {body}",
            )
        data = body.get("data") if isinstance(body.get("data"), dict) else {}
        results = data.get("extract_result")
        if not isinstance(results, list) or not results or not isinstance(results[0], dict):
            return PollResult(
                state="observation_unavailable",
                error_message="MinerU Cloud poll missing extract_result[0]",
            )

        item = results[0]
        state = str(item.get("state") or "").lower()
        if state in {"waiting-file", "pending", "processing", "running"}:
            return PollResult(state="running")
        if state == "failed":
            return PollResult(
                state="remote_failed",
                error_message=str(item.get("err_msg") or "MinerU Cloud extraction failed"),
            )
        if state != "done":
            return PollResult(
                state="observation_unavailable",
                error_message=f"Unrecognized MinerU Cloud state '{state}'",
            )

        zip_url = item.get("full_zip_url")
        if not isinstance(zip_url, str) or not zip_url.strip():
            return PollResult(
                state="observation_unavailable",
                error_message="MinerU Cloud state='done' missing full_zip_url",
            )
        try:
            output = await self._download_and_extract_zip(zip_url)
        except (httpx.HTTPError, httpx.InvalidURL, ProviderDefiniteError, ValueError) as exc:
            return PollResult(
                state="observation_unavailable",
                error_message=f"MinerU Cloud ZIP download/extract error: {exc}",
            )
        return PollResult(state="completed", output=output)

    async def cancel_task(self, remote_task_id: str) -> CancelResult:
        del remote_task_id
        return CancelResult(
            request_sent=False,
            upstream_confirmed=False,
            remote_terminal=False,
            detail="MinerU Cloud v4 batch API does not support remote task cancellation",
        )
