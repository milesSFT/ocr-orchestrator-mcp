"""Lightweight PDF inspection, streaming snapshot/hashing, and lossless splitting."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError

from ocr_orchestrator.models import PdfInspectSummary

IO_BLOCK_BYTES = 1024 * 1024
LEGACY_OCR_PRODUCERS = ("acrobat", "paper capture", "abbyy", "caj")


class PdfValidationError(ValueError):
    """Raised when a PDF is encrypted, empty, or structurally unreadable."""


def _open_reader(path: Path) -> PdfReader:
    try:
        reader = PdfReader(str(path), strict=False)
    except (OSError, PdfReadError, ValueError) as exc:
        raise PdfValidationError(f"Unreadable PDF '{path.name}': {exc}") from exc

    if reader.is_encrypted:
        raise PdfValidationError(f"Encrypted PDF is not supported in Phase 1: {path.name}")
    if len(reader.pages) == 0:
        raise PdfValidationError(f"PDF has zero pages: {path.name}")
    return reader


def inspect_pdf(path: Path) -> PdfInspectSummary:
    """Inspect PDF metadata and sample first pages without hashing the entire file."""
    reader = _open_reader(path)
    page_count = len(reader.pages)
    meta = reader.metadata or {}
    producer_raw = meta.get("/Producer") or meta.get("/Creator")
    producer = str(producer_raw).strip() if producer_raw else None

    sample_pages = min(3, page_count)
    sample_chars = 0
    for idx in range(sample_pages):
        extracted = reader.pages[idx].extract_text() or ""
        sample_chars += len(extracted.strip())

    warnings: list[str] = []
    lower_prod = (producer or "").lower()
    if any(token in lower_prod for token in LEGACY_OCR_PRODUCERS):
        warnings.append(f"Legacy OCR producer hint ({producer}); verify forced OCR.")
        tier = "tier3_suspect_ocr_layer"
    elif sample_chars == 0:
        tier = "tier4_scan_pdf"
    else:
        tier = "tier2_or_mixed_pdf"

    return PdfInspectSummary(
        file_path=str(path),
        size_bytes=path.stat().st_size,
        page_count=page_count,
        is_encrypted=False,
        producer=producer,
        sample_chars_first_pages=sample_chars,
        recommended_tier=tier,
        warnings=warnings,
    )


def snapshot_and_hash(src: Path, dest: Path) -> str:
    """Stream-copy `src` into an immutable local `dest` while computing SHA256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    digest = hashlib.sha256()
    try:
        with src.open("rb") as fin, tmp.open("wb") as fout:
            while True:
                buf = fin.read(IO_BLOCK_BYTES)
                if not buf:
                    break
                digest.update(buf)
                fout.write(buf)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def split_pdf_lossless(
    pdf_path: Path,
    out_dir: Path,
    chunk_pages: int = 25,
) -> list[tuple[int, int, int, Path]]:
    """Split `pdf_path` into deterministic 1-indexed `(chunk_idx, start, end, path)` chunks."""
    if chunk_pages < 1:
        raise ValueError("chunk_pages must be >= 1")

    reader = _open_reader(pdf_path)
    total_pages = len(reader.pages)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[tuple[int, int, int, Path]] = []
    chunk_idx = 0
    for start0 in range(0, total_pages, chunk_pages):
        end0 = min(total_pages - 1, start0 + chunk_pages - 1)
        writer = PdfWriter()
        for p0 in range(start0, end0 + 1):
            writer.add_page(reader.pages[p0])
        writer.compress_identical_objects(remove_identicals=True, remove_orphans=True)

        chunk_file = out_dir / f"chunk_{chunk_idx:04d}_p{start0 + 1:04d}-{end0 + 1:04d}.pdf"
        tmp = chunk_file.with_name(f".{chunk_file.name}.part")
        with tmp.open("wb") as fh:
            writer.write(fh)
        os.replace(tmp, chunk_file)

        chunks.append((chunk_idx, start0 + 1, end0 + 1, chunk_file))
        chunk_idx += 1

    return chunks
