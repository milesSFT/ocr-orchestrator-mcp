"""Pixel-bounded, serialized `pypdfium2` PNG visual QA page renderer."""

from __future__ import annotations

import math
import os
import threading
import uuid
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image

from ocr_orchestrator.pipeline.pdf_utils import sha256_file_stream

# `pypdfium2` wraps native PDFium which is not safe for concurrent multi-thread access.
_PDFIUM_LOCK = threading.Lock()


def render_pdf_pages_memory_png(
    pdf_path: Path,
    *,
    dpi: int,
    max_image_pixels: int,
) -> list[tuple[int, bytes, int, int, int]]:
    """Render all pages of a PDF chunk to bounded PNG bytes inside `_PDFIUM_LOCK`."""
    import io

    rendered: list[tuple[int, bytes, int, int, int]] = []
    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            total = len(pdf)
            for idx in range(total):
                page = pdf[idx]
                try:
                    w_pt, h_pt = page.get_size()
                    scale = dpi / 72.0
                    est_pixels = max(1.0, (w_pt * scale) * (h_pt * scale))
                    if est_pixels > max_image_pixels:
                        scale = scale * math.sqrt(max_image_pixels / est_pixels)
                    eff_dpi = max(1, int(round(scale * 72.0)))
                    bitmap = page.render(scale=scale)
                    try:
                        pil_img = bitmap.to_pil()
                        try:
                            buf = io.BytesIO()
                            pil_img.save(buf, format="PNG")
                            raw = buf.getvalue()
                            width, height = pil_img.size
                        finally:
                            pil_img.close()
                    finally:
                        bitmap.close()
                    rendered.append((idx, raw, width, height, eff_dpi))
                finally:
                    page.close()
        finally:
            pdf.close()
    return rendered


def select_qa_pages_from_manifest(
    manifest_path: Path | None,
    *,
    expected_pages: int,
    max_pages: int,
) -> list[int]:
    """Deterministically sample high-risk QA pages from `page_manifest.json`."""
    cap = max(1, min(max_pages, max(1, expected_pages)))
    if manifest_path is None or not manifest_path.is_file():
        if expected_pages <= cap:
            return list(range(1, expected_pages + 1))
        step = max(1, (expected_pages - 1) // max(1, cap - 1))
        picks = sorted({1, expected_pages, *range(1, expected_pages + 1, step)})
        return picks[:cap]

    import json

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_pages = [p for p in data.get("pages", []) if isinstance(p, dict)]

    missing = [
        int(p["global_page_index"])
        for p in raw_pages
        if p.get("status") == "missing" and isinstance(p.get("global_page_index"), int)
    ]
    unverified = [
        int(p["global_page_index"])
        for p in raw_pages
        if p.get("status") == "unverified" and isinstance(p.get("global_page_index"), int)
    ]
    low_char_ok = sorted(
        (
            (int(p.get("char_count") or 0), int(p["global_page_index"]))
            for p in raw_pages
            if p.get("status") == "ok" and isinstance(p.get("global_page_index"), int)
        ),
        key=lambda item: (item[0], item[1]),
    )

    ordered_candidates: list[int] = [
        *missing,
        *unverified,
        *(pg for _, pg in low_char_ok),
        1,
        expected_pages,
        *(
            int(p["global_page_index"])
            for p in raw_pages
            if isinstance(p.get("global_page_index"), int)
        ),
    ]
    selected: list[int] = []
    seen: set[int] = set()
    for pg in ordered_candidates:
        if 1 <= pg <= expected_pages and pg not in seen:
            seen.add(pg)
            selected.append(pg)
            if len(selected) >= cap:
                break
    return sorted(selected)


def _enforce_qa_cache_cap(output_dir: Path, max_cached: int, preserve: set[Path]) -> None:
    if not output_dir.is_dir():
        return
    entries = sorted(
        (p for p in output_dir.glob("*.png") if p.is_file()),
        key=lambda p: (p.stat().st_mtime, p.name),
    )
    excess = len(entries) - max_cached
    if excess <= 0:
        return
    removed = 0
    for item in entries:
        if removed >= excess:
            break
        if item.resolve(strict=False) in preserve:
            continue
        item.unlink(missing_ok=True)
        removed += 1


def render_pdf_pages_to_png(
    *,
    snapshot_path: Path,
    output_dir: Path,
    pages: list[int],
    requested_dpi: int,
    max_image_pixels: int,
    max_png_bytes: int,
    max_cached_qa_pages: int,
) -> list[dict[str, Any]]:
    """Render selected 1-based pages from a canonical PDF snapshot to bounded atomic PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    preserved: set[Path] = set()

    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(str(snapshot_path))
        try:
            page_total = len(pdf)
            for page_num in pages:
                if page_num < 1 or page_num > page_total:
                    raise ValueError(f"Page number {page_num} out of bounds [1, {page_total}].")
                page = pdf[page_num - 1]
                try:
                    w_pt, h_pt = page.get_size()
                    scale = requested_dpi / 72.0
                    est_pixels = max(1.0, (w_pt * scale) * (h_pt * scale))
                    if est_pixels > max_image_pixels:
                        scale = scale * math.sqrt(max_image_pixels / est_pixels)
                    effective_dpi = max(1, int(round(scale * 72.0)))

                    dest = output_dir / f"p{page_num:04d}_{effective_dpi}dpi.png"
                    if (
                        dest.is_file()
                        and not dest.is_symlink()
                        and dest.stat().st_size <= max_png_bytes
                    ):
                        with Image.open(dest) as img:
                            width, height = img.size
                    else:
                        bitmap = page.render(scale=scale)
                        try:
                            pil_img = bitmap.to_pil()
                            try:
                                width, height = pil_img.size
                                tmp = output_dir / f".tmp_{uuid.uuid4().hex[:8]}.png"
                                try:
                                    pil_img.save(tmp, format="PNG")
                                    if tmp.stat().st_size > max_png_bytes:
                                        raise ValueError(
                                            f"Page {page_num} PNG exceeds max_png_bytes."
                                        )
                                    os.replace(tmp, dest)
                                except Exception:
                                    tmp.unlink(missing_ok=True)
                                    raise
                            finally:
                                pil_img.close()
                        finally:
                            bitmap.close()

                    preserved.add(dest.resolve(strict=False))
                    results.append(
                        {
                            "page_number": page_num,
                            "png_path": str(dest),
                            "sha256": sha256_file_stream(dest),
                            "width": int(width),
                            "height": int(height),
                            "effective_dpi": effective_dpi,
                            "size_bytes": dest.stat().st_size,
                        }
                    )
                finally:
                    page.close()
            _enforce_qa_cache_cap(output_dir, max_cached_qa_pages, preserved)
        finally:
            pdf.close()

    return results
