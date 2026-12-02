"""Unit tests for PDF inspection/splitting, page manifest, and two-phase artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pypdf import PdfWriter

from ocr_orchestrator.models import ChunkRecord, ChunkStatus, PageStatus
from ocr_orchestrator.pipeline.artifacts import (
    assemble_job_outputs,
    build_chunk_page_records,
    stage_and_publish_chunk,
)
from ocr_orchestrator.pipeline.pdf_utils import (
    PdfValidationError,
    inspect_pdf,
    snapshot_and_hash,
    split_pdf_lossless,
)


def _create_blank_pdf(path: Path, pages: int) -> None:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=300, height=400)
    with path.open("wb") as fh:
        writer.write(fh)


def test_inspect_and_split_pdf_and_reject_encrypted_or_corrupt(tmp_path: Path) -> None:
    sample = Path("data/samples/phase0_sample.pdf")
    summary = inspect_pdf(sample)
    assert summary.page_count == 2
    assert summary.sample_chars_first_pages > 0
    assert summary.is_encrypted is False

    snap = tmp_path / "snap" / "source.pdf"
    digest = snapshot_and_hash(sample, snap)
    assert len(digest) == 64
    assert snap.is_file()

    multi = tmp_path / "five_pages.pdf"
    _create_blank_pdf(multi, 5)
    chunks = split_pdf_lossless(multi, tmp_path / "chunks", chunk_pages=2)
    assert [(idx, s, e) for idx, s, e, _ in chunks] == [(0, 1, 2), (1, 3, 4), (2, 5, 5)]
    assert all(p.is_file() for _, _, _, p in chunks)

    # Encrypted PDF rejected
    enc = tmp_path / "encrypted.pdf"
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    w.encrypt("secret")
    with enc.open("wb") as fh:
        w.write(fh)
    with pytest.raises(PdfValidationError):
        inspect_pdf(enc)

    # Corrupt file rejected
    bad = tmp_path / "corrupt.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(PdfValidationError):
        inspect_pdf(bad)


def test_build_chunk_page_records_handles_all_structural_states() -> None:
    chunk = ChunkRecord(
        chunk_id="job-1-c0000",
        job_id="job-1",
        chunk_index=0,
        page_start=26,
        page_end=28,
        status=ChunkStatus.RUNNING_REMOTE,
        current_generation=1,
        updated_at="2026-12-02T00:00:00Z",
    )

    # Missing page_json -> all UNVERIFIED
    unv_pages, unv_warn = build_chunk_page_records(chunk, None)
    assert [p.status for p in unv_pages] == [PageStatus.UNVERIFIED] * 3
    assert unv_warn

    # Page 0: OK, Page 1: BLANK_PAGE (Phase 0 empty-text block), Page 2: omitted -> MISSING
    page_json = [
        {"type": "text", "text": "Clause 2.1", "page_idx": 0},
        {"type": "text", "text": "", "bbox": [0, 0, 1000, 1000], "page_idx": 1},
    ]
    pages, warn = build_chunk_page_records(chunk, page_json)
    assert [(p.global_page_index, p.status) for p in pages] == [
        (26, PageStatus.OK),
        (27, PageStatus.BLANK_PAGE),
        (28, PageStatus.MISSING),
    ]
    assert len(warn) == 1


def test_two_phase_publish_and_image_namespacing(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    artifacts = tmp_path / "artifacts"

    c0 = ChunkRecord(
        chunk_id="job-1-c0000",
        job_id="job-1",
        chunk_index=0,
        page_start=1,
        page_end=1,
        status=ChunkStatus.STAGING,
        current_generation=1,
        updated_at="2026-12-02T00:00:00Z",
    )
    c1 = ChunkRecord(
        chunk_id="job-1-c0001",
        job_id="job-1",
        chunk_index=1,
        page_start=2,
        page_end=2,
        status=ChunkStatus.STAGING,
        current_generation=1,
        updated_at="2026-12-02T00:00:00Z",
    )

    dir0, sha0 = stage_and_publish_chunk(
        staging_root=staging,
        artifact_root=artifacts,
        job_id="job-1",
        chunk=c0,
        attempt_id="att-0",
        generation=1,
        markdown="Page 1 ![fig](images/fig1.png)",
        page_json=[{"type": "text", "text": "Page 1", "page_idx": 0}],
        images={"fig1.png": b"PNG0"},
    )
    dir1, sha1 = stage_and_publish_chunk(
        staging_root=staging,
        artifact_root=artifacts,
        job_id="job-1",
        chunk=c1,
        attempt_id="att-1",
        generation=1,
        markdown="Page 2 ![fig](images/fig1.png)",
        page_json=[{"type": "text", "text": "Page 2", "page_idx": 0}],
        images={"fig1.png": b"PNG1"},
    )
    assert (dir0 / "images" / "c0000_fig1.png").read_bytes() == b"PNG0"
    assert (dir1 / "images" / "c0001_fig1.png").read_bytes() == b"PNG1"

    c0.artifact_path, c0.artifact_sha256 = str(dir0), sha0
    c1.artifact_path, c1.artifact_sha256 = str(dir1), sha1
    raw_md, manifest_json, qa_json = assemble_job_outputs(
        artifact_root=artifacts,
        job_id="job-1",
        expected_pages=2,
        chunks=[c0, c1],
    )
    merged_text = raw_md.read_text(encoding="utf-8")
    assert "images/c0000_fig1.png" in merged_text
    assert "images/c0001_fig1.png" in merged_text
    assert (raw_md.parent / "images" / "c0000_fig1.png").read_bytes() == b"PNG0"
    assert (raw_md.parent / "images" / "c0001_fig1.png").read_bytes() == b"PNG1"

    qa_data = json.loads(qa_json.read_text(encoding="utf-8"))
    assert qa_data["structural_integrity"]["passed"] is True
    assert qa_data["content_quality"]["status"] == "unknown_no_ground_truth"
    assert manifest_json.is_file()
