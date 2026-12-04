"""OpenAI-compatible Vision Language Model (VLM) OCR provider with page checkpoints."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ocr_orchestrator.config import ProviderConfig
from ocr_orchestrator.pipeline.pdf_utils import inspect_pdf, sha256_file_stream
from ocr_orchestrator.pipeline.qa_render import render_pdf_pages_memory_png
from ocr_orchestrator.providers.base import (
    CancelResult,
    ChunkOutput,
    PollResult,
    ProbeResult,
    ProviderDefiniteError,
    SubmitResult,
)

_BLANK_MARKER = "[BLANK_PAGE]"
MAX_RETAINED_VLM_TASKS = 512
_IMAGE_SYNTAX_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_DEFAULT_VLM_PROMPT = (
    "Transcribe this PDF document page accurately into clean GitHub-Flavored Markdown. "
    "Preserve headings, lists, LaTeX formulas, code blocks, and Markdown tables. "
    "If the page is visually blank or has no legible content, output exactly [BLANK_PAGE]. "
    "Do NOT invent local image file paths or Markdown image links (![](...))."
)


def _extract_message_text(message_obj: dict[str, Any]) -> str:
    content = message_obj.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(
                item.get("text"), str
            ):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _neutralize_hallucinated_images(text: str, warnings: list[str], page_idx: int) -> str:
    def _repl(match: re.Match[str]) -> str:
        alt = match.group(1) or "image"
        warnings.append(
            f"Neutralized unsupported VLM image link '{match.group(2)}' on page_idx={page_idx}."
        )
        return f"[omitted-vlm-image: {alt}]"

    return _IMAGE_SYNTAX_RE.sub(_repl, text)


@dataclass
class _VlmTaskState:
    task_id: str
    task: asyncio.Task[None] | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    inflight_cloud_requests: int = 0
    terminal_state: str | None = None
    error_message: str | None = None
    output: ChunkOutput | None = None


class OpenAiVlmProvider:
    """Async black-box VLM OCR adapter targeting OpenAI `/chat/completions`."""

    defer_breaker_success_to_poll: bool = True

    def __init__(
        self,
        provider_name: str,
        config: ProviderConfig,
        *,
        checkpoint_dir: Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if config.egress_class not in ("local", "cloud"):
            raise ValueError(
                f"OpenAiVlmProvider '{provider_name}' requires egress_class 'local' or 'cloud'."
            )
        if not config.base_url or not config.model:
            raise ValueError(
                f"OpenAiVlmProvider '{provider_name}' requires non-empty base_url and model."
            )
        parsed = urlparse(config.base_url.strip())
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("OpenAiVlmProvider forbids embedded URL credentials.")
        if config.egress_class == "cloud" and parsed.scheme.lower() != "https":
            raise ValueError("Cloud OpenAiVlmProvider requires https:// base_url.")

        self._name = provider_name
        self._cfg = config
        self._base_url = config.base_url.strip().rstrip("/")
        self._model = config.model.strip()
        self._prompt = (
            config.vlm_prompt.strip()
            if config.vlm_prompt and config.vlm_prompt.strip()
            else _DEFAULT_VLM_PROMPT
        )
        self._image_first = bool(config.vlm_image_first)
        fp_payload = json.dumps(
            {
                "base_url": self._base_url,
                "model": self._model,
                "dpi": config.vlm_render_dpi,
                "max_tokens": config.vlm_max_tokens,
                "max_pixels": config.vlm_max_image_pixels,
                "prompt": self._prompt,
                "image_first": self._image_first,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        self._config_fingerprint = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()[:16]
        self._checkpoint_dir = checkpoint_dir
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(connect=10.0, read=config.deadline_s, write=30.0, pool=10.0),
            trust_env=config.trust_env,
            follow_redirects=False,
            transport=transport,
        )
        self._tasks: dict[str, _VlmTaskState] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def egress_class(self) -> str:
        return self._cfg.egress_class

    @property
    def target_identity(self) -> str:
        return f"{self._base_url}#{self._model}"

    def _get_api_key(self) -> str | None:
        if not self._cfg.api_key_env:
            if self._cfg.egress_class == "cloud":
                raise ProviderDefiniteError("Cloud VLM missing api_key_env.", retryable=False)
            return None
        val = os.environ.get(self._cfg.api_key_env, "").strip()
        if not val:
            raise ProviderDefiniteError(
                f"Missing VLM API key env var '{self._cfg.api_key_env}'.",
                retryable=False,
            )
        return val

    def _headers(self, api_key: str | None) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        return hdrs

    async def aclose(self) -> None:
        pending: list[asyncio.Task[None]] = []
        for state in self._tasks.values():
            state.cancel_event.set()
            if state.task is not None and not state.task.done():
                state.task.cancel()
                pending.append(state.task)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self._client.aclose()

    async def probe(self) -> ProbeResult:
        started = time.monotonic()
        try:
            api_key = self._get_api_key()
        except ProviderDefiniteError as exc:
            return ProbeResult(
                provider_name=self._name,
                available=False,
                latency_ms=round((time.monotonic() - started) * 1000, 2),
                concurrency_slots=self._cfg.concurrency_slots,
                network_alive=False,
                authenticated=False,
                accepting_tasks=False,
                egress_class=self._cfg.egress_class,
                detail=str(exc),
            )

        try:
            resp = await self._client.get(
                "/models",
                headers={k: v for k, v in self._headers(api_key).items() if k != "Content-Type"},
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
                    egress_class=self._cfg.egress_class,
                    detail=f"auth_failed (HTTP {resp.status_code})",
                )
            if resp.status_code == 200:
                return ProbeResult(
                    provider_name=self._name,
                    available=True,
                    latency_ms=latency_ms,
                    concurrency_slots=self._cfg.concurrency_slots,
                    network_alive=True,
                    authenticated=True,
                    accepting_tasks=True,
                    egress_class=self._cfg.egress_class,
                    detail="healthy",
                )
            return ProbeResult(
                provider_name=self._name,
                available=False,
                latency_ms=latency_ms,
                concurrency_slots=self._cfg.concurrency_slots,
                network_alive=resp.status_code < 500,
                authenticated=resp.status_code not in (401, 403),
                accepting_tasks=False,
                egress_class=self._cfg.egress_class,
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
                egress_class=self._cfg.egress_class,
                detail=str(exc),
            )

    def _checkpoint_path(self, req_digest: str, page_idx: int) -> Path | None:
        if self._checkpoint_dir is None:
            return None
        return self._checkpoint_dir / f"{req_digest}_p{page_idx:04d}.json"

    def _load_page_checkpoint(self, cache_key: str, page_idx: int) -> dict[str, Any] | None:
        cp = self._checkpoint_path(cache_key, page_idx)
        if cp is None or not cp.is_file():
            return None
        try:
            data = json.loads(cp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            isinstance(data, dict)
            and data.get("page_idx") == page_idx
            and data.get("config_fingerprint") == self._config_fingerprint
        ):
            return data
        return None

    def _save_page_checkpoint(
        self, cache_key: str, page_idx: int, payload: dict[str, Any]
    ) -> None:
        cp = self._checkpoint_path(cache_key, page_idx)
        if cp is None:
            return
        cp.parent.mkdir(parents=True, exist_ok=True)
        enriched = {**payload, "config_fingerprint": self._config_fingerprint}
        tmp = cp.with_suffix(f".tmp_{uuid.uuid4().hex[:8]}")
        tmp.write_text(json.dumps(enriched, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cp)

    async def _call_vlm_page(
        self,
        *,
        state: _VlmTaskState,
        api_key: str | None,
        page_idx: int,
        png_bytes: bytes,
    ) -> dict[str, Any]:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        text_part = {"type": "text", "text": self._prompt}
        image_part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        content_parts = [image_part, text_part] if self._image_first else [text_part, image_part]
        body = {
            "model": self._model,
            "temperature": 0.0,
            "max_tokens": self._cfg.vlm_max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": content_parts,
                }
            ],
        }
        buf = bytearray()
        is_cloud = self._cfg.egress_class == "cloud"
        if is_cloud:
            state.inflight_cloud_requests += 1
        try:
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers=self._headers(api_key),
                json=body,
            ) as resp:
                status = resp.status_code
                cl = resp.headers.get("content-length")
                if cl and cl.isdigit() and int(cl) > self._cfg.max_vlm_response_bytes:
                    raise ProviderDefiniteError("VLM response exceeds byte limit", retryable=False)
                async for chunk in resp.aiter_bytes():
                    buf.extend(chunk)
                    if len(buf) > self._cfg.max_vlm_response_bytes:
                        raise ProviderDefiniteError(
                            "VLM response exceeds byte limit", retryable=False
                        )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ProviderDefiniteError(f"VLM connect error: {exc}", retryable=True) from exc
        except httpx.HTTPError as exc:
            if is_cloud:
                state.terminal_state = "observation_unavailable"
                state.error_message = (
                    f"Ambiguous cloud VLM HTTP error on page_idx={page_idx}: {exc}"
                )
            raise ProviderDefiniteError(f"VLM HTTP error: {exc}", retryable=not is_cloud) from exc
        finally:
            if is_cloud:
                state.inflight_cloud_requests = max(0, state.inflight_cloud_requests - 1)

        if status in (401, 403):
            raise ProviderDefiniteError(f"VLM auth rejected HTTP {status}", retryable=False)
        if status in (429, 503):
            raise ProviderDefiniteError(f"VLM transient HTTP {status}", retryable=True)
        if status in (500, 502, 504):
            if is_cloud:
                state.terminal_state = "observation_unavailable"
                state.error_message = f"Ambiguous cloud VLM HTTP {status}"
            raise ProviderDefiniteError(f"VLM upstream HTTP {status}", retryable=not is_cloud)
        if status >= 400:
            raise ProviderDefiniteError(f"VLM rejected HTTP {status}", retryable=False)

        try:
            parsed = json.loads(bytes(buf).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return {
                "page_idx": page_idx,
                "status": "unverified",
                "reason": f"Malformed JSON from VLM: {exc}",
                "markdown": "",
            }

        choices = parsed.get("choices") if isinstance(parsed, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return {
                "page_idx": page_idx,
                "status": "unverified",
                "reason": "Missing choices[0] in VLM response",
                "markdown": "",
            }
        choice = choices[0]
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        finish_reason = str(choice.get("finish_reason") or "").lower()
        refusal = msg.get("refusal")
        text = _extract_message_text(msg).strip()

        if refusal or finish_reason in ("length", "content_filter") or not text:
            reason = str(refusal or f"VLM incomplete/empty finish_reason={finish_reason!r}")
            return {
                "page_idx": page_idx,
                "status": "unverified",
                "reason": reason,
                "markdown": "",
            }
        if text == _BLANK_MARKER:
            return {"page_idx": page_idx, "status": "blank", "markdown": ""}
        return {"page_idx": page_idx, "status": "ok", "markdown": text}

    async def _run_chunk_task(
        self,
        *,
        state: _VlmTaskState,
        chunk_pdf_path: Path,
        req_digest: str,
        api_key: str | None,
    ) -> None:
        try:
            rendered = await asyncio.to_thread(
                render_pdf_pages_memory_png,
                chunk_pdf_path,
                dpi=self._cfg.vlm_render_dpi,
                max_image_pixels=self._cfg.vlm_max_image_pixels,
            )
            page_sem = asyncio.Semaphore(self._cfg.vlm_page_concurrency)
            page_results: dict[int, dict[str, Any]] = {}

            async def _process_one(page_idx: int, png_bytes: bytes) -> None:
                if state.cancel_event.is_set() or state.terminal_state is not None:
                    return
                cached = self._load_page_checkpoint(req_digest, page_idx)
                if cached is not None:
                    page_results[page_idx] = cached
                    return
                async with page_sem:
                    if state.cancel_event.is_set() or state.terminal_state is not None:
                        return
                    res = await self._call_vlm_page(
                        state=state,
                        api_key=api_key,
                        page_idx=page_idx,
                        png_bytes=png_bytes,
                    )
                    if res.get("status") in ("ok", "blank"):
                        self._save_page_checkpoint(req_digest, page_idx, res)
                    page_results[page_idx] = res

            page_tasks = [
                asyncio.create_task(_process_one(idx, png)) for idx, png, _, _, _ in rendered
            ]
            try:
                await asyncio.gather(*page_tasks)
            finally:
                unfinished = [t for t in page_tasks if not t.done()]
                for t in unfinished:
                    t.cancel()
                if unfinished:
                    with contextlib.suppress(Exception):
                        await asyncio.gather(*unfinished, return_exceptions=True)
            if state.cancel_event.is_set() or state.terminal_state is not None:
                return

            warnings: list[str] = []
            page_json: list[dict[str, Any]] = []
            md_parts: list[str] = []
            for idx, _, _, _, _ in rendered:
                item = page_results.get(idx)
                if item is None:
                    page_json.append(
                        {"type": "vlm_unverified", "reason": "Missing page output", "page_idx": idx}
                    )
                    continue
                if item["status"] == "blank":
                    page_json.append({"type": "text", "text": "", "page_idx": idx})
                    continue
                if item["status"] == "unverified":
                    warnings.append(f"VLM page_idx={idx} unverified: {item.get('reason')}")
                    page_json.append(
                        {
                            "type": "vlm_unverified",
                            "reason": str(item.get("reason") or "unverified"),
                            "page_idx": idx,
                        }
                    )
                    continue
                clean_md = _neutralize_hallucinated_images(
                    str(item["markdown"]), warnings, page_idx=idx
                )
                page_json.append({"type": "text", "text": clean_md, "page_idx": idx})
                if clean_md.strip():
                    md_parts.append(clean_md.strip())

            state.output = ChunkOutput(
                markdown=("\n\n".join(md_parts) + "\n") if md_parts else "",
                page_json=page_json,
                images={},
                warnings=warnings,
            )
            state.terminal_state = "completed"
        except asyncio.CancelledError:
            raise
        except ProviderDefiniteError as exc:
            if state.terminal_state is None:
                state.terminal_state = "remote_failed"
                state.error_message = str(exc)
        except Exception as exc:
            if state.terminal_state is None:
                state.terminal_state = "remote_failed"
                state.error_message = f"Unexpected VLM error: {exc}"

    async def submit_chunk(
        self,
        chunk_pdf_path: Path,
        *,
        backend: str | None = None,
        method: str | None = None,
    ) -> SubmitResult:
        del backend, method
        api_key = self._get_api_key()
        if not chunk_pdf_path.is_file():
            raise ProviderDefiniteError(
                f"Chunk PDF missing before VLM submit: {chunk_pdf_path}", retryable=False
            )
        await asyncio.to_thread(inspect_pdf, chunk_pdf_path, max_pages=1000)

        # Fail fast via non-billing /models precheck BEFORE creating a remote_task_id/budget row.
        precheck = await self.probe()
        if not precheck.network_alive:
            raise ProviderDefiniteError(
                f"VLM reachability precheck failed: {precheck.detail}", retryable=True
            )
        if not precheck.authenticated:
            raise ProviderDefiniteError(
                f"VLM auth precheck failed: {precheck.detail}", retryable=False
            )
        if not precheck.available:
            raise ProviderDefiniteError(
                f"VLM unavailable before submit: {precheck.detail}", retryable=True
            )

        file_digest = await asyncio.to_thread(sha256_file_stream, chunk_pdf_path)
        cache_key = hashlib.sha256(
            f"{file_digest}:{self._config_fingerprint}".encode()
        ).hexdigest()
        self._prune_completed_tasks()
        task_id = f"vlm-{uuid.uuid4().hex[:12]}"
        state = _VlmTaskState(task_id=task_id)
        self._tasks[task_id] = state
        state.task = asyncio.create_task(
            self._run_chunk_task(
                state=state,
                chunk_pdf_path=chunk_pdf_path,
                req_digest=cache_key,
                api_key=api_key,
            )
        )
        return SubmitResult(remote_task_id=task_id, raw_status="running")

    def _prune_completed_tasks(self) -> None:
        if len(self._tasks) < MAX_RETAINED_VLM_TASKS:
            return
        done_ids = [tid for tid, st in self._tasks.items() if st.terminal_state is not None]
        for tid in done_ids:
            if len(self._tasks) < MAX_RETAINED_VLM_TASKS:
                break
            self._tasks.pop(tid, None)

    async def poll_task(self, remote_task_id: str) -> PollResult:
        state = self._tasks.get(remote_task_id)
        if state is None:
            return PollResult(
                state="observation_unavailable",
                error_message=(
                    f"In-memory VLM task '{remote_task_id}' absent (process restarted or unknown)."
                ),
            )
        if state.terminal_state == "completed":
            return PollResult(state="completed", output=state.output)
        if state.terminal_state == "observation_unavailable":
            return PollResult(state="observation_unavailable", error_message=state.error_message)
        if state.terminal_state == "remote_failed":
            return PollResult(state="remote_failed", error_message=state.error_message)
        return PollResult(state="running")

    async def cancel_task(self, remote_task_id: str) -> CancelResult:
        state = self._tasks.get(remote_task_id)
        if state is None:
            return CancelResult(
                request_sent=False,
                upstream_confirmed=False,
                remote_terminal=False,
                detail=f"Unknown VLM task '{remote_task_id}'",
            )
        state.cancel_event.set()
        if state.task is not None and not state.task.done():
            state.task.cancel()
        unconfirmed_cloud = self._cfg.egress_class == "cloud" and state.inflight_cloud_requests > 0
        return CancelResult(
            request_sent=True,
            upstream_confirmed=not unconfirmed_cloud,
            remote_terminal=not unconfirmed_cloud,
            detail="Canceled local VLM task cleanly"
            if not unconfirmed_cloud
            else "Canceled local VLM loop while cloud HTTP request was mid-flight",
        )
