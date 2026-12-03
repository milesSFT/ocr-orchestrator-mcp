"""Offline tests for the Phase 0 mineru-tianshu contract probe CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from scripts.probe_mineru_tianshu import (
    inspect_page_json,
    probe_instance,
    summarize_openapi,
    summarize_task_payload,
)


def test_probe_cli_help() -> None:
    script = Path("scripts/probe_mineru_tianshu.py")
    res = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "--base-url" in res.stdout
    assert "--password-env" in res.stdout
    assert "--probe-cancel" in res.stdout


def test_summarize_openapi_and_task_payload() -> None:
    openapi = {
        "info": {"title": "MinerU Tianshu", "version": "2.2.1"},
        "paths": {
            "/api/v1/auth/login": {"post": {}},
            "/api/v1/health": {"get": {}},
            "/api/v1/tasks/submit": {"post": {}},
            "/api/v1/tasks/{task_id}": {"get": {}, "delete": {}},
            "/api/v1/tasks/{task_id}/cancel": {"post": {}},
            "/api/v1/files/output/{file_path}": {"get": {}},
        },
    }
    summary = summarize_openapi(openapi)
    assert summary["title"] == "MinerU Tianshu"
    assert summary["supports_cancel_hint"] is True
    assert summary["supports_download_route_hint"] is True
    assert "/api/v1/auth/login" in summary["matched_routes"]

    payload = {
        "status": "completed",
        "backend": "pipeline",
        "result_path": "/app/data/output/abc",
        "data": {
            "markdown_file": "result.md",
            "content": "# Clause 1.1\n\nSecret content",
            "has_images": False,
            "pdf_path": "abc/sample_layout.pdf",
            "json_available": True,
            "json_file": "sample_content_list.json",
            "json_content": [
                {"type": "text", "text": "Clause 1.1", "page_idx": 0},
                {"type": "text", "text": "Next block", "page_idx": 0},
            ],
        },
    }
    task_summary = summarize_task_payload(payload)
    assert task_summary["markdown_file"] == "result.md"
    assert task_summary["content_length"] > 0
    assert "content_preview" not in task_summary
    assert task_summary["pdf_path"] == "abc/sample_layout.pdf"
    assert task_summary["page_json_inspection"]["distinct_page_indices"] == [0]
    assert task_summary["page_json_inspection"]["element_count"] == 2


def test_inspect_page_json_handles_absent_or_dict_payloads() -> None:
    assert inspect_page_json(None) == {"present": False}
    nested = inspect_page_json({"content_list": [{"page_idx": 0}, {"page_idx": 2}]})
    assert nested["distinct_page_indices"] == [0, 2]


def test_probe_instance_without_probe_cancel_does_only_one_submit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submit_posts = 0
    cancel_posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal submit_posts, cancel_posts
        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/api/v1/openapi.json":
            return httpx.Response(200, json={"info": {"title": "T", "version": "1"}, "paths": {}})
        if request.url.path == "/api/v1/queue/stats":
            return httpx.Response(200, json={"total": 0})
        if request.url.path == "/api/v1/tasks/submit":
            submit_posts += 1
            return httpx.Response(200, json={"task_id": "t-once", "status": "pending"})
        if request.url.path == "/api/v1/tasks/t-once":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "data": {
                        "content": "hello",
                        "pdf_path": "t-once/sample_layout.pdf",
                        "json_content": [{"type": "text", "text": "hello", "page_idx": 0}],
                    },
                },
            )
        if request.url.path == "/api/v1/files/output/t-once/sample_layout.pdf":
            return httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})
        if request.url.path.endswith("/cancel"):
            cancel_posts += 1
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404)

    monkeypatch.setenv("PROBE_KEY", "test-key")
    original_client = httpx.Client

    def patched_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return original_client(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("scripts.probe_mineru_tianshu.httpx.Client", patched_client)
    report = probe_instance(
        base_url="http://127.0.0.1:8000",
        sample_pdf=Path("data/samples/phase0_sample.pdf"),
        timeout_s=10.0,
        api_key_env="PROBE_KEY",
        probe_cancel=False,
    )
    assert submit_posts == 1
    assert cancel_posts == 0
    assert "output_file_check" in report
    assert "cancel_check" not in report
