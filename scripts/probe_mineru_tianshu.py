#!/usr/bin/env python3
"""Phase 0 contract probe for a live mineru-tianshu REST instance."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_POLL_INTERVAL_S = 2.0
TASK_PATH_CANDIDATES = ("submit", "cancel", "download", "result", "content_list", "middle")
TERMINAL_TASK_STATES = {"completed", "success", "done", "failed", "error", "canceled", "cancelled"}


def summarize_openapi(openapi: dict[str, Any]) -> dict[str, Any]:
    """Extract relevant task routes and cancel/download capabilities from OpenAPI JSON."""
    paths = openapi.get("paths") or {}
    matched_routes: dict[str, list[str]] = {}
    for route, methods in sorted(paths.items()):
        lower = route.lower()
        if "task" in lower or "health" in lower or "queue" in lower or "parse" in lower:
            matched_routes[route] = sorted(m.upper() for m in (methods or {}).keys())

    has_cancel = any("cancel" in r.lower() or "DELETE" in ms for r, ms in matched_routes.items())
    has_download = any("download" in r.lower() or "result" in r.lower() for r in matched_routes)
    return {
        "title": (openapi.get("info") or {}).get("title"),
        "version": (openapi.get("info") or {}).get("version"),
        "matched_routes": matched_routes,
        "supports_cancel_hint": has_cancel,
        "supports_download_route_hint": has_download,
    }


def summarize_task_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Summarize returned task payload shape without embedding raw large bodies."""
    top_keys = sorted(payload.keys())
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    data_keys = sorted(data.keys()) if isinstance(data, dict) else []
    joined = " ".join(top_keys + data_keys).lower()
    return {
        "top_keys": top_keys,
        "data_keys": data_keys,
        "has_inline_markdown": any(k in joined for k in ("markdown", "md_content", "content")),
        "has_images_ref": "image" in joined,
        "has_page_json_hint": any(k in joined for k in ("middle", "content_list", "page")),
    }


def _safe_get_json(client: httpx.Client, path: str) -> dict[str, Any]:
    resp = client.get(path)
    is_json = "json" in resp.headers.get("content-type", "").lower()
    return {
        "status_code": resp.status_code,
        "body": resp.json() if is_json else resp.text[:500],
    }


def _extract_task_id(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    for key in ("task_id", "id", "job_id"):
        if payload.get(key):
            return str(payload[key])
    nested = payload.get("data")
    if isinstance(nested, dict):
        return _extract_task_id(nested)
    return None


def _extract_task_status(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ("status", "state"):
        if payload.get(key):
            return str(payload[key]).lower()
    nested = payload.get("data")
    if isinstance(nested, dict):
        return _extract_task_status(nested)
    return ""


def probe_instance(
    *,
    base_url: str,
    sample_pdf: Path | None,
    timeout_s: float,
) -> dict[str, Any]:
    """Probe health, queue stats, OpenAPI schema, and optional submit/poll cycle."""
    report: dict[str, Any] = {"base_url": base_url.rstrip("/")}
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s) as client:
        report["health"] = _safe_get_json(client, "/api/v1/health")
        report["queue_stats"] = _safe_get_json(client, "/api/v1/queue/stats")
        openapi_res = _safe_get_json(client, "/openapi.json")
        if openapi_res["status_code"] == 200 and isinstance(openapi_res["body"], dict):
            report["openapi_summary"] = summarize_openapi(openapi_res["body"])
        else:
            report["openapi_summary"] = {"error": openapi_res}

        if sample_pdf is None:
            return report

        with sample_pdf.open("rb") as fh:
            submit_resp = client.post(
                "/api/v1/tasks/submit",
                files={"file": (sample_pdf.name, fh, "application/pdf")},
            )
        submit_json = (
            submit_resp.json()
            if "json" in submit_resp.headers.get("content-type", "").lower()
            else {"raw": submit_resp.text[:500]}
        )
        report["submit"] = {"status_code": submit_resp.status_code, "body": submit_json}
        task_id = _extract_task_id(submit_json)
        if not task_id:
            return report

        deadline = time.monotonic() + timeout_s
        last_payload: dict[str, Any] = {}
        while time.monotonic() < deadline:
            poll = _safe_get_json(client, f"/api/v1/tasks/{task_id}")
            if isinstance(poll["body"], dict):
                last_payload = poll["body"]
                if _extract_task_status(last_payload) in TERMINAL_TASK_STATES:
                    break
            time.sleep(DEFAULT_POLL_INTERVAL_S)

        report["final_task_summary"] = summarize_task_payload(last_payload)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 0 REST contract probe for mineru-tianshu")
    parser.add_argument("--base-url", required=True, help="Base URL, e.g. http://127.0.0.1:8000")
    parser.add_argument(
        "--sample-pdf", type=Path, default=None, help="Optional sample PDF to submit"
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument(
        "--timeout-s", type=float, default=120.0, help="HTTP and poll timeout in seconds"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sample_pdf is not None and not args.sample_pdf.is_file():
        print(f"Sample PDF not found: {args.sample_pdf}", file=sys.stderr)
        return 2

    try:
        report = probe_instance(
            base_url=args.base_url,
            sample_pdf=args.sample_pdf,
            timeout_s=args.timeout_s,
        )
    except httpx.HTTPError as exc:
        print(f"Failed to probe mineru-tianshu at {args.base_url}: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
