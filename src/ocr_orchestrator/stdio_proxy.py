"""Thin stdio JSON-RPC forwarding proxy to the resident stateless `/mcp` HTTP service."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import sys
from typing import Any, TextIO
from urllib.parse import urlparse

import httpx

DEFAULT_MAX_LINE_BYTES = 1_048_576


def _default_origin_for_url(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _ensure_utf8_streams(stdin: TextIO | None, stdout: TextIO | None) -> tuple[TextIO, TextIO]:
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    if stdin is None:
        if hasattr(in_stream, "reconfigure"):
            with contextlib.suppress(OSError, AttributeError, ValueError):
                in_stream.reconfigure(encoding="utf-8", errors="replace")
        elif hasattr(in_stream, "buffer"):
            in_stream = io.TextIOWrapper(in_stream.buffer, encoding="utf-8", errors="replace")
    if stdout is None:
        if hasattr(out_stream, "reconfigure"):
            with contextlib.suppress(OSError, AttributeError, ValueError):
                out_stream.reconfigure(encoding="utf-8", errors="strict")
        elif hasattr(out_stream, "buffer"):
            out_stream = io.TextIOWrapper(out_stream.buffer, encoding="utf-8", errors="strict")
    return in_stream, out_stream


def _readline_bounded(stream: TextIO, max_chars: int) -> tuple[str | None, bool]:
    line = stream.readline(max_chars + 1)
    if line == "":
        return None, False
    if len(line) > max_chars and not line.endswith("\n"):
        while True:
            tail = stream.readline(max_chars + 1)
            if not tail or tail.endswith("\n"):
                break
        return line, True
    return line, False


def _jsonrpc_error_line(req_id: Any, code: int, message: str) -> str:
    return json.dumps(
        {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}},
        ensure_ascii=False,
    )


async def forward_jsonrpc_line(
    client: httpx.AsyncClient,
    endpoint_url: str,
    raw_line: str,
    *,
    headers: dict[str, str],
) -> str | None:
    """Forward one trimmed JSON-RPC line to HTTP `/mcp` and return raw JSON response line."""
    line = raw_line.strip()
    if not line:
        return None
    json.loads(line)  # Fail fast on malformed local JSON before sending
    resp = await client.post(
        endpoint_url,
        content=line.encode("utf-8"),
        headers={
            **headers,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
    )
    if resp.status_code == 202 or not resp.content.strip():
        return None
    if resp.status_code >= 400:
        raise RuntimeError(f"MCP HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.text.strip()


async def run_stdio_bridge(
    *,
    endpoint_url: str,
    token: str | None = None,
    origin: str | None = None,
    timeout_s: float = 30.0,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Read newline-delimited JSON-RPC from `stdin` and write responses to `stdout`."""
    in_stream, out_stream = _ensure_utf8_streams(stdin, stdout)
    headers: dict[str, str] = {"Origin": origin or _default_origin_for_url(endpoint_url)}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s), trust_env=False, transport=transport
    ) as client:
        while True:
            line, oversized = await asyncio.to_thread(_readline_bounded, in_stream, max_line_bytes)
            if line is None:
                break
            if oversized or len(line.encode("utf-8")) > max_line_bytes:
                out_stream.write(
                    _jsonrpc_error_line(None, -32600, "Request line exceeds max_line_bytes") + "\n"
                )
                out_stream.flush()
                continue
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                out_stream.write(_jsonrpc_error_line(None, -32700, f"Parse error: {exc}") + "\n")
                out_stream.flush()
                continue

            has_id = isinstance(parsed, dict) and "id" in parsed
            req_id = parsed.get("id") if has_id else None
            try:
                reply = await forward_jsonrpc_line(client, endpoint_url, stripped, headers=headers)
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                if has_id:
                    out_stream.write(_jsonrpc_error_line(req_id, -32000, str(exc)) + "\n")
                    out_stream.flush()
                continue
            if reply is not None:
                out_stream.write(reply + "\n")
                out_stream.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Thin stateless stdio proxy for ocr-orchestrator-mcp"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8765/mcp")
    parser.add_argument("--token-env", default="OCR_ORCHESTRATOR_TOKEN")
    parser.add_argument("--origin", default=None)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    token = os.environ.get(args.token_env, "").strip() or None
    return asyncio.run(
        run_stdio_bridge(
            endpoint_url=args.url,
            token=token,
            origin=args.origin,
            timeout_s=args.timeout_s,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
