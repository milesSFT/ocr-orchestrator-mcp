"""Unit tests for PDF inspection/splitting, page manifest, and versioned immutable artifacts."""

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
    verify_chunk_artifact,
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

    # Chunk budget enforcement
    with pytest.raises(PdfValidationError, match="max_chunks_per_job"):
        split_pdf_lossless(multi, tmp_path / "chunks_over", chunk_pages=1, max_chunks=3)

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


def test_build_chunk_page_records_handles_all_structural_and_malformed_states() -> None:
    chunk = ChunkRecord(
        chunk_id="job-1-c0000",
        job_id="job-1",
        chunk_index=0,
        page_start=26,
        page_end=29,
        status=ChunkStatus.RUNNING_REMOTE,
        current_generation=1,
        updated_at="2026-12-02T00:00:00Z",
    )

    unv_pages, unv_warn = build_chunk_page_records(chunk, None)
    assert [p.status for p in unv_pages] == [PageStatus.UNVERIFIED] * 4
    assert unv_warn

    page_json = [
        {"type": "text", "text": "Clause 2.1", "page_idx": 0},
        {"type": "text", "text": "", "bbox": [0, 0, 1000, 1000], "page_idx": 1},
        # Unknown/malformed block without text must be UNVERIFIED, NOT BLANK_PAGE
        {"type": "mystery_node", "foo": "bar", "page_idx": 2},
        # page_idx 3 omitted -> MISSING
    ]
    pages, warn = build_chunk_page_records(chunk, page_json)
    assert [(p.global_page_index, p.status) for p in pages] == [
        (26, PageStatus.OK),
        (27, PageStatus.BLANK_PAGE),
        (28, PageStatus.UNVERIFIED),
        (29, PageStatus.MISSING),
    ]
    assert len(warn) == 1


def test_two_phase_publish_image_namespacing_collision_and_tamper_detection(
    tmp_path: Path,
) -> None:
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
        markdown="Page 1 ![a](sub1/fig1.png) and ![b](sub2/fig1.png)",
        page_json=[{"type": "text", "text": "Page 1", "page_idx": 0}],
        images={"sub1/fig1.png": b"PNG_SUB1", "sub2/fig1.png": b"PNG_SUB2"},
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
    ok0, errs0 = verify_chunk_artifact(dir0, sha0)
    assert ok0 is True and errs0 == []
    manifest0 = json.loads((dir0 / "artifact_manifest.json").read_text(encoding="utf-8"))
    listed0 = {f["path"] for f in manifest0["files"]}
    assert "content_list.json" in listed0
    assert "result.md" in listed0
    assert "page_records.json" in listed0

    # Two different paths sharing basename `fig1.png` inside c0 must NOT overwrite each other
    img_payloads0 = sorted(p.read_bytes() for p in (dir0 / "images").iterdir())
    assert img_payloads0 == [b"PNG_SUB1", b"PNG_SUB2"]
    assert (dir1 / "images" / "c0001_fig1.png").read_bytes() == b"PNG1"

    c0.status = ChunkStatus.COMMITTED
    c0.artifact_path, c0.artifact_sha256 = str(dir0), sha0
    c1.status = ChunkStatus.COMMITTED
    c1.artifact_path, c1.artifact_sha256 = str(dir1), sha1
    raw_md, manifest_json, qa_json = assemble_job_outputs(
        artifact_root=artifacts,
        job_id="job-1",
        expected_pages=2,
        chunks=[c0, c1],
    )
    merged_text = raw_md.read_text(encoding="utf-8")
    assert "images/c0001_fig1.png" in merged_text
    assert (raw_md.parent / "images" / "c0001_fig1.png").read_bytes() == b"PNG1"

    qa_data = json.loads(qa_json.read_text(encoding="utf-8"))
    assert qa_data["structural_integrity"]["passed"] is True
    assert qa_data["delivery_integrity"]["passed"] is True
    assert qa_data["delivery_integrity"]["broken_image_links"] == 0
    assert qa_data["content_quality"]["status"] == "unknown_no_ground_truth"
    assert manifest_json.is_file()

    # Tampering with content_list.json MUST fail verification
    (dir0 / "content_list.json").write_text("[]", encoding="utf-8")
    ok_after_tamper, tamper_errs = verify_chunk_artifact(dir0, sha0)
    assert ok_after_tamper is False
    assert any("content_list.json" in e for e in tamper_errs)


def test_partial_assembly_with_uncommitted_chunk_fails_structural_gate(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    staging = tmp_path / "staging"
    c0 = ChunkRecord(
        chunk_id="job-p-c0000",
        job_id="job-p",
        chunk_index=0,
        page_start=1,
        page_end=1,
        status=ChunkStatus.COMMITTED,
        current_generation=1,
        updated_at="2026-12-02T00:00:00Z",
    )
    c1 = ChunkRecord(
        chunk_id="job-p-c0001",
        job_id="job-p",
        chunk_index=1,
        page_start=2,
        page_end=2,
        status=ChunkStatus.FAILED_PERMANENT,
        current_generation=1,
        updated_at="2026-12-02T00:00:00Z",
    )
    dir0, sha0 = stage_and_publish_chunk(
        staging_root=staging,
        artifact_root=artifacts,
        job_id="job-p",
        chunk=c0,
        attempt_id="att-0",
        generation=1,
        markdown="Page 1 text",
        page_json=[{"type": "text", "text": "Page 1 text", "page_idx": 0}],
    )
    c0.artifact_path, c0.artifact_sha256 = str(dir0), sha0

    _, manifest_json, qa_json = assemble_job_outputs(
        artifact_root=artifacts,
        job_id="job-p",
        expected_pages=2,
        chunks=[c0, c1],
    )
    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    qa = json.loads(qa_json.read_text(encoding="utf-8"))
    assert [p["status"] for p in manifest["pages"]] == ["ok", "unverified"]
    assert qa["structural_integrity"]["passed"] is False
    assert qa["delivery_integrity"]["passed"] is False


def test_verify_chunk_artifact_rejects_traversal_and_extra_unlisted_files(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    c0 = ChunkRecord(
        chunk_id="job-v-c0000",
        job_id="job-v",
        chunk_index=0,
        page_start=1,
        page_end=1,
        status=ChunkStatus.STAGING,
        current_generation=1,
        updated_at="2026-12-02T00:00:00Z",
    )
    pub_dir, sha = stage_and_publish_chunk(
        staging_root=tmp_path / "staging",
        artifact_root=artifacts,
        job_id="job-v",
        chunk=c0,
        attempt_id="att-0",
        generation=1,
        markdown="Text",
        page_json=[{"type": "text", "text": "Text", "page_idx": 0}],
    )
    assert verify_chunk_artifact(pub_dir, expected_sha256="wrong-digest")[0] is False

    # Extra unlisted file dropped inside published dir MUST fail verification
    (pub_dir / "rogue.txt").write_text("rogue", encoding="utf-8")
    ok_extra, errs_extra = verify_chunk_artifact(pub_dir, expected_sha256=sha)
    assert ok_extra is False
    assert any("rogue.txt" in e for e in errs_extra)

    # Path traversal entry in manifest MUST fail verification
    (pub_dir / "rogue.txt").unlink()
    bad_manifest = {"files": [{"path": "../escape.txt", "size": 1, "sha256": "0" * 64}]}
    (pub_dir / "artifact_manifest.json").write_text(
        json.dumps(bad_manifest), encoding="utf-8"
    )
    ok_trav, errs_trav = verify_chunk_artifact(pub_dir)
    assert ok_trav is False
    assert any("Unsafe manifest path" in e for e in errs_trav)


def test_delivery_counterexamples_empty_md_broken_img_mixed_blocks_and_all_blank(
    tmp_path: Path,
) -> None:
    # 1. Mixed valid empty text block + unknown block -> UNVERIFIED (not BLANK_PAGE)
    mixed_chunk = ChunkRecord(
        chunk_id="job-m-c0000",
        job_id="job-m",
        chunk_index=0,
        page_start=1,
        page_end=1,
        status=ChunkStatus.COMMITTED,
        current_generation=1,
        updated_at="2026-12-02T00:00:00Z",
    )
    mixed_pages, _ = build_chunk_page_records(
        mixed_chunk,
        [
            {"type": "text", "text": "", "page_idx": 0},
            {"type": "mystery_block", "text": "ignored", "page_idx": 0},
        ],
    )
    assert mixed_pages[0].status == PageStatus.UNVERIFIED

    # 2. OK text page with empty result.md AND unrewritten remote image URL MUST fail delivery gate
    art_fail = tmp_path / "art_fail"
    pub_fail, sha_fail = stage_and_publish_chunk(
        staging_root=tmp_path / "stg1",
        artifact_root=art_fail,
        job_id="job-fail-deliv",
        chunk=mixed_chunk,
        attempt_id="att-0",
        generation=1,
        markdown="",
        page_json=[{"type": "text", "text": "Actual page text", "page_idx": 0}],
    )
    mixed_chunk.artifact_path, mixed_chunk.artifact_sha256 = str(pub_fail), sha_fail
    _, _, qa_fail_path = assemble_job_outputs(
        artifact_root=art_fail, job_id="job-fail-deliv", expected_pages=1, chunks=[mixed_chunk]
    )
    qa_fail = json.loads(qa_fail_path.read_text(encoding="utf-8"))
    assert qa_fail["structural_integrity"]["passed"] is True
    assert qa_fail["delivery_integrity"]["passed"] is False
    assert any("result.md is empty" in e for e in qa_fail["delivery_integrity"]["delivery_errors"])

    # Unrewritten image link
    img_chunk = mixed_chunk.model_copy(update={"job_id": "job-broken-img"})
    art_img = tmp_path / "art_img"
    pub_img, sha_img = stage_and_publish_chunk(
        staging_root=tmp_path / "stg2",
        artifact_root=art_img,
        job_id="job-broken-img",
        chunk=img_chunk,
        attempt_id="att-0",
        generation=1,
        markdown="See ![fig](/api/v1/files/output/other/fig.png)",
        page_json=[{"type": "text", "text": "See", "page_idx": 0}],
    )
    img_chunk.artifact_path, img_chunk.artifact_sha256 = str(pub_img), sha_img
    _, _, qa_img_path = assemble_job_outputs(
        artifact_root=art_img, job_id="job-broken-img", expected_pages=1, chunks=[img_chunk]
    )
    qa_img = json.loads(qa_img_path.read_text(encoding="utf-8"))
    assert qa_img["delivery_integrity"]["broken_image_links"] == 1
    assert qa_img["delivery_integrity"]["passed"] is False

    # 3. Legitimate all-blank document passes both structural and delivery gates
    blank_chunk = mixed_chunk.model_copy(update={"job_id": "job-blank"})
    art_blank = tmp_path / "art_blank"
    pub_blank, sha_blank = stage_and_publish_chunk(
        staging_root=tmp_path / "stg3",
        artifact_root=art_blank,
        job_id="job-blank",
        chunk=blank_chunk,
        attempt_id="att-0",
        generation=1,
        markdown="",
        page_json=[{"type": "text", "text": "", "page_idx": 0}],
    )
    blank_chunk.artifact_path, blank_chunk.artifact_sha256 = str(pub_blank), sha_blank
    _, _, qa_blank_path = assemble_job_outputs(
        artifact_root=art_blank, job_id="job-blank", expected_pages=1, chunks=[blank_chunk]
    )
    qa_blank = json.loads(qa_blank_path.read_text(encoding="utf-8"))
    assert qa_blank["structural_integrity"]["passed"] is True
    assert qa_blank["delivery_integrity"]["passed"] is True
