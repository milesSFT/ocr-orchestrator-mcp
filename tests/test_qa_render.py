"""Tests for pixel-bounded visual QA page rendering (`ocr_render_qa_pages`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter

from ocr_orchestrator.config import (
    OrchestratorConfig,
    ProviderConfig,
    QaRenderConfig,
    SecurityConfig,
    StorageConfig,
)
from ocr_orchestrator.pipeline.qa_render import select_qa_pages_from_manifest
from ocr_orchestrator.pipeline.scheduler import JobScheduler
from ocr_orchestrator.providers.mock import MockProvider


def _make_pdf_pages(path: Path, sizes: list[tuple[int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    for w, h in sizes:
        writer.add_blank_page(width=w, height=h)
    with path.open("wb") as fh:
        writer.write(fh)


def test_select_qa_pages_prioritizes_missing_unverified_and_low_char(tmp_path: Path) -> None:
    manifest = tmp_path / "page_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "pages": [
                    {"global_page_index": 1, "status": "ok", "char_count": 400},
                    {"global_page_index": 2, "status": "ok", "char_count": 20},
                    {"global_page_index": 3, "status": "unverified", "char_count": 0},
                    {"global_page_index": 4, "status": "missing", "char_count": 0},
                    {"global_page_index": 5, "status": "ok", "char_count": 800},
                ]
            }
        ),
        encoding="utf-8",
    )
    picks = select_qa_pages_from_manifest(manifest, expected_pages=5, max_pages=3)
    assert picks == [2, 3, 4]


@pytest.mark.asyncio
async def test_render_qa_pages_auto_sample_clamps_pixels_and_isolates_auth_scope(
    tmp_path: Path,
) -> None:
    imports = tmp_path / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    # Include an oversized blueprint page (3000pt x 3000pt) to verify pre-render pixel clamping
    src = imports / "large_blueprint.pdf"
    _make_pdf_pages(src, [(612, 792), (3000, 3000)])

    cfg = OrchestratorConfig(
        security=SecurityConfig(allowed_import_roots=[imports]),
        storage=StorageConfig(
            db_path=tmp_path / "data" / "orchestrator.db",
            artifact_root=tmp_path / "artifacts",
            staging_root=tmp_path / "staging",
        ),
        qa_render=QaRenderConfig(
            default_dpi=200,
            max_pages_per_call=2,
            max_image_pixels=1_000_000,
            max_cached_qa_pages=2,
        ),
        providers={"mock": ProviderConfig(kind="mock", egress_class="local", poll_interval_s=0.01)},
    )
    sched = JobScheduler(cfg, providers={"mock": MockProvider("mock")}, use_process_pool=False)
    await sched.startup()
    try:
        sub = await sched.submit_job(auth_scope="alice", raw_file_path=str(src), engine="mock")
        job_id = sub["job_id"]
        for _ in range(100):
            st = sched.get_job_status(auth_scope="alice", job_id=job_id)
            if st["status"] in ("completed", "partial"):
                break
            await asyncio.sleep(0.02)

        # Cross-scope caller denied
        with pytest.raises(KeyError):
            await sched.render_qa_pages(auth_scope="bob", job_id=job_id)

        # Explicitly rendering page 2 clamps DPI below 200 to stay <= 1_000_000 pixels
        res = await sched.render_qa_pages(auth_scope="alice", job_id=job_id, pages=[1, 2], dpi=200)
        assert len(res["pages"]) == 2
        p1, p2 = res["pages"]
        assert p1["width"] * p1["height"] <= 1_050_000
        assert p2["effective_dpi"] < 200
        assert p2["width"] * p2["height"] <= 1_050_000
        assert Path(p2["png_path"]).is_file()
        with Image.open(p2["png_path"]) as img:
            assert img.size == (p2["width"], p2["height"])
    finally:
        await sched.shutdown()
