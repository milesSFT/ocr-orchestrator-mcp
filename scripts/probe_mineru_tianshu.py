#!/usr/bin/env python3
"""Phase 0 contract probe for a live mineru-tianshu REST instance."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_POLL_INTERVAL_S = 2.0
TERMINAL_TASK_STATES = {"completed", "success", "done", "failed", "error", "canceled", "cancelled"}


def summarize_openapi(openapi: dict[str, Any]) -> dict[str, Any]:
    """Extract relevant task, file, auth, and queue routes from OpenAPI JSON."""
    paths = openapi.get("paths") or {}
    matched_routes: dict[str, list[str]] = {}
    keywords = ("task", "health", "queue", "parse", "file", "auth")
    for route, methods in sorted(paths.items()):
        lower = route.lower()
        if any(kw in lower for kw in keywords):
            matched_routes[route] = sorted(m.upper() for m in (methods or {}).keys())

    has_cancel = any("cancel" in r.lower() or "DELETE" in ms for r, ms in matched_routes.items())
    has_download = any(
        "download" in r.lower() or "/files/" in r.lower() or "result" in r.lower()
        for r in matched_routes
    )
    return {
        "title": (openapi.get("info") or {}).get("title"),
        "version": (openapi.get("info") or {}).get("version"),
        "matched_routes": matched_routes,
        "supports_cancel_hint": has_cancel,
        "supports_download_route_hint": has_download,
    }


def inspect_page_json(json_content: Any) -> dict[str, Any]:
    """Inspect `data.json_content` to verify `page_idx` structure and blank-page handling."""
    if json_content is None:
        return {"present": False}

    items: list[Any]
    if isinstance(json_content, list):
        items = json_content
    elif isinstance(json_content, dict):
        nested = json_content.get("content_list") or json_content.get("pages")
        items = nested if isinstance(nested, list) else [json_content]
    else:
        return {"present": True, "type": type(json_content).__name__}

    page_indices: set[int] = set()
    sample_keys: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        if len(sample_keys) < 15:
            sample_keys.update(str(k) for k in item.keys())
        for key in ("page_idx", "page_id", "page"):
            val = item.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                page_indices.add(val)
                break

    return {
        "present": True,
        "element_count": len(items),
        "distinct_page_indices": sorted(page_indices),
        "sample_element_keys": sorted(sample_keys),
    }


def summarize_task_payload(
    payload: dict[str, Any], *, include_preview: bool = False
) -> dict[str, Any]:
    """Summarize returned task payload shape without embedding raw document text by default."""
    top_keys = sorted(payload.keys())
    data = payload.get("data") if isinstance(payload.get("data"), dict) else None
    data_keys = sorted(data.keys()) if isinstance(data, dict) else []
    target = data if data is not None else payload
    content = target.get("content") if isinstance(target.get("content"), str) else None
    json_content = target.get("json_content")

    summary: dict[str, Any] = {
        "top_keys": top_keys,
        "data_keys": data_keys,
        "status": payload.get("status"),
        "backend": payload.get("backend"),
        "result_path_present": bool(payload.get("result_path")),
        "markdown_file": target.get("markdown_file"),
        "content_length": len(content) if content is not None else 0,
        "has_images": target.get("has_images"),
        "pdf_path": target.get("pdf_path"),
        "json_available": target.get("json_available"),
        "json_file": target.get("json_file"),
        "page_json_inspection": inspect_page_json(json_content),
    }
    if include_preview:
        summary["content_preview"] = content[:240] if content else None
    return summary


def _safe_get_json(
    client: httpx.Client, path: str, *, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    resp = client.get(path, headers=headers)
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


def _resolve_auth_headers(
    client: httpx.Client,
    *,
    username: str | None,
    password_env: str | None,
    bearer_token_env: str | None,
    api_key_env: str | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Obtain auth headers from env vars or login endpoint without leaking secret values."""
    if bearer_token_env:
        token = os.environ.get(bearer_token_env, "").strip()
        if not token:
            raise ValueError(f"Environment variable '{bearer_token_env}' is empty or unset.")
        return {"Authorization": f"Bearer {token}"}, {"mode": "bearer_env", "authenticated": True}

    if api_key_env:
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise ValueError(f"Environment variable '{api_key_env}' is empty or unset.")
        return {"X-API-Key": api_key}, {"mode": "api_key_env", "authenticated": True}

    if username and password_env:
        password = os.environ.get(password_env, "").strip()
        if not password:
            raise ValueError(f"Environment variable '{password_env}' is empty or unset.")
        resp = client.post(
            "/api/v1/auth/login",
            json={"username": username, "password": password},
        )
        if resp.status_code != 200:
            return {}, {
                "mode": "login",
                "authenticated": False,
                "status_code": resp.status_code,
                "detail": resp.text[:300],
            }
        body = resp.json()
        access_token = str(body.get("access_token") or "")
        if not access_token:
            return {}, {"mode": "login", "authenticated": False, "detail": "missing access_token"}
        return {"Authorization": f"Bearer {access_token}"}, {
            "mode": "login",
            "authenticated": True,
            "token_type": body.get("token_type", "bearer"),
            "expires_in": body.get("expires_in"),
        }

    return {}, {"mode": "none", "authenticated": False}


def _fetch_openapi(client: httpx.Client) -> dict[str, Any]:
    for candidate in ("/api/v1/openapi.json", "/openapi.json"):
        res = _safe_get_json(client, candidate)
        if res["status_code"] == 200 and isinstance(res["body"], dict):
            summary = summarize_openapi(res["body"])
            summary["endpoint"] = candidate
            return summary
    return {"error": "OpenAPI schema unavailable at /api/v1/openapi.json or /openapi.json"}


def _submit_and_poll(
    client: httpx.Client,
    *,
    headers: dict[str, str],
    sample_pdf: Path,
    backend: str,
    parse_method: str,
    timeout_s: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    with sample_pdf.open("rb") as fh:
        submit_resp = client.post(
            "/api/v1/tasks/submit",
            headers=headers,
            files={"file": (sample_pdf.name, fh, "application/pdf")},
            data={"backend": backend, "method": parse_method},
        )
    is_json = "json" in submit_resp.headers.get("content-type", "").lower()
    submit_body = submit_resp.json() if is_json else {"raw": submit_resp.text[:500]}
    submit_info = {
        "status_code": submit_resp.status_code,
        "keys": sorted(submit_body.keys()) if isinstance(submit_body, dict) else [],
        "task_id": _extract_task_id(submit_body),
    }
    task_id = submit_info["task_id"]
    if not task_id:
        submit_info["body_preview"] = submit_body
        return submit_info, {}

    deadline = time.monotonic() + timeout_s
    last_payload: dict[str, Any] = {}
    while time.monotonic() < deadline:
        poll = _safe_get_json(client, f"/api/v1/tasks/{task_id}?format=both", headers=headers)
        if isinstance(poll["body"], dict):
            last_payload = poll["body"]
            if _extract_task_status(last_payload) in TERMINAL_TASK_STATES:
                break
        time.sleep(DEFAULT_POLL_INTERVAL_S)
    return submit_info, last_payload


def _probe_output_file_download(
    client: httpx.Client,
    *,
    headers: dict[str, str],
    pdf_path: str,
) -> dict[str, Any]:
    unauth = client.get(f"/api/v1/files/output/{quote(pdf_path, safe='/')}")
    auth = client.get(f"/api/v1/files/output/{quote(pdf_path, safe='/')}", headers=headers)
    return {
        "output_file_check": {
            "unauth_status": unauth.status_code,
            "auth_status": auth.status_code,
            "content_type": auth.headers.get("content-type"),
            "bytes": len(auth.content),
        }
    }


def _probe_cancel(
    client: httpx.Client,
    *,
    headers: dict[str, str],
    sample_pdf: Path,
    backend: str,
    parse_method: str,
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    with sample_pdf.open("rb") as fh:
        sub = client.post(
            "/api/v1/tasks/submit",
            headers=headers,
            files={"file": (sample_pdf.name, fh, "application/pdf")},
            data={"backend": backend, "method": parse_method},
        )
    sub_body = sub.json() if "json" in sub.headers.get("content-type", "").lower() else {}
    cancel_task_id = _extract_task_id(sub_body)
    if cancel_task_id:
        cancel_resp = client.post(f"/api/v1/tasks/{cancel_task_id}/cancel", headers=headers)
        extra["cancel_check"] = {
            "submit_status": sub.status_code,
            "cancel_status": cancel_resp.status_code,
            "cancel_body": (
                cancel_resp.json()
                if "json" in cancel_resp.headers.get("content-type", "").lower()
                else cancel_resp.text[:300]
            ),
        }
    return extra


def probe_instance(
    *,
    base_url: str,
    sample_pdf: Path | None,
    timeout_s: float,
    username: str | None = None,
    password_env: str | None = None,
    bearer_token_env: str | None = None,
    api_key_env: str | None = None,
    backend: str = "pipeline",
    parse_method: str = "auto",
    image_digest: str | None = None,
    repo_commit: str | None = None,
    probe_cancel: bool = False,
) -> dict[str, Any]:
    """Probe health, auth, queue stats, OpenAPI schema, and optional submit/poll cycle."""
    report: dict[str, Any] = {
        "base_url": base_url.rstrip("/"),
        "provenance": {
            "image_digest": image_digest,
            "repo_commit": repo_commit,
        },
    }
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, trust_env=False) as client:
        report["health"] = _safe_get_json(client, "/api/v1/health")
        report["openapi_summary"] = _fetch_openapi(client)

        headers, auth_summary = _resolve_auth_headers(
            client,
            username=username,
            password_env=password_env,
            bearer_token_env=bearer_token_env,
            api_key_env=api_key_env,
        )
        report["auth"] = auth_summary

        q_res = _safe_get_json(client, "/api/v1/queue/stats", headers=headers)
        report["queue_stats"] = {
            "status_code": q_res["status_code"],
            "keys": sorted(q_res["body"].keys()) if isinstance(q_res["body"], dict) else [],
            "body": q_res["body"],
        }

        if sample_pdf is None:
            return report

        submit_info, last_payload = _submit_and_poll(
            client,
            headers=headers,
            sample_pdf=sample_pdf,
            backend=backend,
            parse_method=parse_method,
            timeout_s=timeout_s,
        )
        report["submit"] = submit_info
        if not submit_info.get("task_id"):
            return report

        summary = summarize_task_payload(last_payload)
        report["final_task_summary"] = summary

        if summary.get("pdf_path"):
            report.update(
                _probe_output_file_download(
                    client,
                    headers=headers,
                    pdf_path=summary["pdf_path"],
                )
            )
        if probe_cancel:
            report.update(
                _probe_cancel(
                    client,
                    headers=headers,
                    sample_pdf=sample_pdf,
                    backend=backend,
                    parse_method=parse_method,
                )
            )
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
    parser.add_argument("--username", default=None, help="Login username for /api/v1/auth/login")
    parser.add_argument(
        "--password-env", default=None, help="Env var holding login password (never stored)"
    )
    parser.add_argument(
        "--bearer-token-env", default=None, help="Env var holding an existing Bearer JWT"
    )
    parser.add_argument("--api-key-env", default=None, help="Env var holding an X-API-Key")
    parser.add_argument("--backend", default="pipeline", help="OCR backend form parameter")
    parser.add_argument("--parse-method", default="auto", help="Parse method form parameter")
    parser.add_argument("--image-digest", default=None, help="Pinned Docker image digest")
    parser.add_argument("--repo-commit", default=None, help="Upstream git commit SHA")
    parser.add_argument(
        "--probe-cancel",
        action="store_true",
        help="Submit a second sample task and test POST /api/v1/tasks/{id}/cancel",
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
            username=args.username,
            password_env=args.password_env,
            bearer_token_env=args.bearer_token_env,
            api_key_env=args.api_key_env,
            backend=args.backend,
            parse_method=args.parse_method,
            image_digest=args.image_digest,
            repo_commit=args.repo_commit,
            probe_cancel=args.probe_cancel,
        )
    except (httpx.HTTPError, ValueError) as exc:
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
