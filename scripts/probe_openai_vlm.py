#!/usr/bin/env python3
"""Phase 3 contract probe for OpenAI-compatible VLM OCR endpoints."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from ocr_orchestrator.config import ProviderConfig
from ocr_orchestrator.providers.openai_vlm import OpenAiVlmProvider


async def probe_vlm_instance(
    *,
    base_url: str,
    model: str,
    egress_class: str,
    api_key_env: str | None,
    sample_pdf: Path | None,
    dpi: int = 150,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run non-billing `/models` probe and optional sample chunk VLM extraction."""
    cfg = ProviderConfig(
        kind="openai_vlm",
        egress_class=egress_class,  # type: ignore[arg-type]
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        vlm_render_dpi=dpi,
        deadline_s=timeout_s,
    )
    provider = OpenAiVlmProvider("openai_vlm", cfg)
    try:
        probe_res = await provider.probe()
        report: dict[str, Any] = {
            "target_identity": provider.target_identity,
            "egress_class": provider.egress_class,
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

        sub = await provider.submit_chunk(sample_pdf)
        report["submit"] = {"task_id": sub.remote_task_id, "raw_status": sub.raw_status}
        steps = max(1, int(timeout_s // 0.5))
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
                    "warnings": poll_res.output.warnings if poll_res.output else [],
                }
                break
            await asyncio.sleep(0.5)
        return report
    finally:
        await provider.aclose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenAI-compatible VLM contract probe")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--egress-class", default="local", choices=["local", "cloud"])
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--sample-pdf", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sample_pdf is not None and not args.sample_pdf.is_file():
        print(f"Sample PDF not found: {args.sample_pdf}", file=sys.stderr)
        return 2
    report = asyncio.run(
        probe_vlm_instance(
            base_url=args.base_url,
            model=args.model,
            egress_class=args.egress_class,
            api_key_env=args.api_key_env,
            sample_pdf=args.sample_pdf,
            dpi=args.dpi,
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
