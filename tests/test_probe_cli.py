"""Offline tests for the Phase 0 mineru-tianshu contract probe CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts.probe_mineru_tianshu import summarize_openapi, summarize_task_payload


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
    assert "--sample-pdf" in res.stdout


def test_summarize_openapi_and_task_payload() -> None:
    openapi = {
        "info": {"title": "MinerU Tianshu", "version": "3.4.5"},
        "paths": {
            "/api/v1/health": {"get": {}},
            "/api/v1/tasks/submit": {"post": {}},
            "/api/v1/tasks/{task_id}": {"get": {}, "delete": {}},
            "/api/v1/tasks/{task_id}/download": {"get": {}},
        },
    }
    summary = summarize_openapi(openapi)
    assert summary["title"] == "MinerU Tianshu"
    assert summary["supports_cancel_hint"] is True
    assert summary["supports_download_route_hint"] is True
    assert "/api/v1/tasks/submit" in summary["matched_routes"]

    payload = {
        "status": "completed",
        "data": {
            "markdown": "# Heading",
            "images": ["images/fig1.png"],
            "content_list": [{"page_idx": 0, "text": "hello"}],
        },
    }
    task_summary = summarize_task_payload(payload)
    assert task_summary["has_inline_markdown"] is True
    assert task_summary["has_images_ref"] is True
    assert task_summary["has_page_json_hint"] is True
