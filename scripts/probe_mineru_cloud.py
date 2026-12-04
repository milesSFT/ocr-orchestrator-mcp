#!/usr/bin/env python3
"""Phase 2 contract probe for MinerU Official Cloud API v4."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from ocr_orchestrator.config import ProviderConfig
from ocr_orchestrator.providers.mineru_cloud import MineruCloudProvider


async def probe_cloud_instance(
    *,
    base_url: str,
    api_key_env: str,
    sample_pdf: Path | None,
    model_version: str = "pipeline",
    language: str = "ch",
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Probe MinerU Cloud v4 reachability/auth and optional 3-step batch extraction."""
    cfg = ProviderConfig(
        kind="mineru_cloud_v4",
        egress_class="cloud",
        base_url=base_url,
        api_key_env=api_key_env,
        model_version=model_version,
        language=language,
        deadline_s=timeout_s,
    )
    provider = MineruCloudProvider("mineru_cloud", cfg)
    try:
        probe_res = await provider.probe()
        report: dict[str, Any] = {
            "base_url": provider.target_identity,
            "probe": {
                "available": probe_res.available,
                "network_alive": probe_res.network_alive,
                "authenticated": probe_res.authenticated,
                "latency_ms": probe_res.latency_ms,
                "detail": probe_res.detail,
            },
        }
        if sample_pdf is None or not probe_res.available:
            return report

        sub = await provider.submit_chunk(sample_pdf, backend=model_version)
        report["submit"] = {"batch_id": sub.remote_task_id, "raw_status": sub.raw_status}
        steps = max(1, int(timeout_s // 2))
        for _ in range(steps):
            poll_res = await provider.poll_task(sub.remote_task_id)
            if poll_res.state != "running":
                report["final"] = {
                    "state": poll_res.state,
                    "error_message": poll_res.error_message,
                    "markdown_bytes": (
                        len(poll_res.output.markdown.encode("utf-8")) if poll_res.output else 0
                    ),
                    "page_json_count": (
                        len(poll_res.output.page_json)
                        if poll_res.output and poll_res.output.page_json
                        else 0
                    ),
                    "image_count": len(poll_res.output.images) if poll_res.output else 0,
                }
                break
            await asyncio.sleep(2.0)
        return report
    finally:
        await provider.aclose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MinerU Cloud v4 contract probe")
    parser.add_argument("--base-url", default="https://mineru.net/api/v4")
    parser.add_argument("--api-key-env", default="MINERU_API_KEY")
    parser.add_argument("--sample-pdf", type=Path, default=None)
    parser.add_argument("--model-version", default="pipeline")
    parser.add_argument("--language", default="ch")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sample_pdf is not None and not args.sample_pdf.is_file():
        print(f"Sample PDF not found: {args.sample_pdf}", file=sys.stderr)
        return 2
    if not os.environ.get(args.api_key_env, "").strip():
        print(f"Missing API key env var '{args.api_key_env}'.", file=sys.stderr)
        return 2

    report = asyncio.run(
        probe_cloud_instance(
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            sample_pdf=args.sample_pdf,
            model_version=args.model_version,
            language=args.language,
            timeout_s=args.timeout_s,
        )
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
