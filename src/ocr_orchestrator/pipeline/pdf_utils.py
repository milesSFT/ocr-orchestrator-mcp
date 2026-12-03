"""Lightweight PDF inspection, stream-bound snapshot/hashing, and lossless splitting."""

from __future__ import annotations

import hashlib
import math
import os
import uuid
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError

from ocr_orchestrator.models import PdfInspectSummary

IO_BLOCK_BYTES = 1024 * 1024
LEGACY_OCR_PRODUCERS = ("acrobat", "paper capture", "abbyy", "caj")


class PdfValidationError(ValueError):
    """Raised when a PDF is encrypted, empty, oversized, or structurally unreadable."""


def sha256_file_stream(path: Path) -> str:
    """Compute SHA256 hex digest of a file using bounded chunk reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(IO_BLOCK_BYTES)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def _reader_from_stream(
    file_obj: BinaryIO, *, display_name: str, max_pages: int
) -> PdfReader:
    try:
        file_obj.seek(0)
        reader = PdfReader(file_obj, strict=False)
    except (OSError, PdfReadError, ValueError) as exc:
        raise PdfValidationError(f"Unreadable PDF '{display_name}': {exc}") from exc

    if reader.is_encrypted:
        raise PdfValidationError(f"Encrypted PDF is not supported in Phase 1: {display_name}")
    total = len(reader.pages)
    if total == 0:
        raise PdfValidationError(f"PDF has zero pages: {display_name}")
    if total > max_pages:
        raise PdfValidationError(
            f"PDF page count {total} exceeds max_pages_per_job={max_pages}: {display_name}"
        )
    return reader


def inspect_pdf_stream(
    file_obj: BinaryIO,
    *,
    display_path: str,
    size_bytes: int,
    max_pages: int = 2000,
) -> PdfInspectSummary:
    """Inspect PDF metadata from an already-opened verified file stream."""
    name = Path(display_path).name
    reader = _reader_from_stream(file_obj, display_name=name, max_pages=max_pages)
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
        file_path=display_path,
        size_bytes=size_bytes,
        page_count=page_count,
        is_encrypted=False,
        producer=producer,
        sample_chars_first_pages=sample_chars,
        recommended_tier=tier,
        warnings=warnings,
    )


def inspect_pdf(path: Path, *, max_pages: int = 2000) -> PdfInspectSummary:
    """Inspect PDF metadata and sample first pages without hashing the entire file."""
    try:
        with path.open("rb") as fh:
            size_bytes = os.fstat(fh.fileno()).st_size
            return inspect_pdf_stream(
                fh,
                display_path=str(path),
                size_bytes=size_bytes,
                max_pages=max_pages,
            )
    except OSError as exc:
        raise PdfValidationError(f"Unreadable PDF '{path.name}': {exc}") from exc


def snapshot_open_file_and_hash(
    file_obj: BinaryIO,
    dest: Path,
    *,
    max_bytes: int = 512 * 1024 * 1024,
) -> str:
    """Stream-copy an already-verified open file stream into `dest` while computing SHA256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.part")
    digest = hashlib.sha256()
    copied = 0
    try:
        file_obj.seek(0)
        with tmp.open("wb") as fout:
            while True:
                buf = file_obj.read(IO_BLOCK_BYTES)
                if not buf:
                    break
                copied += len(buf)
                if copied > max_bytes:
                    raise PdfValidationError(
                        f"Input PDF exceeded max_file_bytes={max_bytes} during snapshotting."
                    )
                digest.update(buf)
                fout.write(buf)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def snapshot_and_hash(
    src: Path,
    dest: Path,
    *,
    max_bytes: int = 512 * 1024 * 1024,
) -> str:
    """Stream-copy `src` into an immutable local `dest` while computing SHA256."""
    with src.open("rb") as fin:
        return snapshot_open_file_and_hash(fin, dest, max_bytes=max_bytes)


def split_pdf_lossless(
    pdf_path: Path,
    out_dir: Path,
    chunk_pages: int = 25,
    *,
    max_pages: int = 2000,
    max_chunks: int = 200,
) -> list[tuple[int, int, int, Path]]:
    """Split `pdf_path` into deterministic 1-indexed `(chunk_idx, start, end, path)` chunks."""
    if chunk_pages < 1:
        raise ValueError("chunk_pages must be >= 1")

    with pdf_path.open("rb") as pdf_fh:
        reader = _reader_from_stream(pdf_fh, display_name=pdf_path.name, max_pages=max_pages)
        total_pages = len(reader.pages)
        expected_chunks = math.ceil(total_pages / chunk_pages)
        if expected_chunks > max_chunks:
            raise PdfValidationError(
                f"Chunk count {expected_chunks} exceeds max_chunks_per_job={max_chunks} "
                f"(increase chunk_pages from {chunk_pages})."
            )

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
            tmp = chunk_file.with_name(f".{chunk_file.name}.{uuid.uuid4().hex[:8]}.part")
            try:
                with tmp.open("wb") as fh:
                    writer.write(fh)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, chunk_file)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise

            chunks.append((chunk_idx, start0 + 1, end0 + 1, chunk_file))
            chunk_idx += 1

        return chunks
