"""Page-level structural manifest builder and two-phase atomic artifact publisher."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from ocr_orchestrator.models import ChunkRecord, PageManifest, PageRecord, PageStatus

IMAGE_LINK_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
NON_TEXT_BLOCK_TYPES = frozenset({"image", "table", "equation", "formula", "figure"})


def _classify_page_items(items: list[dict[str, Any]]) -> tuple[PageStatus, int]:
    """Determine structural status and character count for a single `page_idx` bucket."""
    total_chars = 0
    has_non_text = False
    for item in items:
        block_type = str(item.get("type") or "").lower()
        text = str(item.get("text") or item.get("latex") or item.get("html") or "").strip()
        total_chars += len(text)
        if block_type in NON_TEXT_BLOCK_TYPES and (text or item.get("img_path")):
            has_non_text = True

    if total_chars > 0 or has_non_text:
        return PageStatus.OK, total_chars
    return PageStatus.BLANK_PAGE, 0


def build_chunk_page_records(
    chunk: ChunkRecord,
    page_json: list[dict[str, Any]] | None,
) -> tuple[list[PageRecord], list[str]]:
    """Build per-page structural records strictly from backend `page_idx` outputs."""
    expected_count = chunk.page_end - chunk.page_start + 1
    warnings: list[str] = []

    if page_json is None:
        records = [
            PageRecord(
                global_page_index=chunk.page_start + offset,
                chunk_index=chunk.chunk_index,
                local_page_index=offset + 1,
                backend_page_id=None,
                status=PageStatus.UNVERIFIED,
                char_count=0,
            )
            for offset in range(expected_count)
        ]
        warnings.append(f"Chunk {chunk.chunk_index}: backend returned no page-indexed JSON.")
        return records, warnings

    buckets: dict[int, list[dict[str, Any]]] = {}
    for item in page_json:
        if not isinstance(item, dict):
            continue
        pidx = item.get("page_idx")
        if not isinstance(pidx, int) or isinstance(pidx, bool):
            continue
        if pidx < 0 or pidx >= expected_count:
            warnings.append(f"Chunk {chunk.chunk_index}: out-of-range page_idx={pidx}.")
            continue
        buckets.setdefault(pidx, []).append(item)

    records = []
    for offset in range(expected_count):
        items = buckets.get(offset)
        global_page = chunk.page_start + offset
        if items is None:
            records.append(
                PageRecord(
                    global_page_index=global_page,
                    chunk_index=chunk.chunk_index,
                    local_page_index=offset + 1,
                    backend_page_id=None,
                    status=PageStatus.MISSING,
                    char_count=0,
                )
            )
            warnings.append(f"Page {global_page} missing from backend page_idx output.")
            continue

        status, char_count = _classify_page_items(items)
        records.append(
            PageRecord(
                global_page_index=global_page,
                chunk_index=chunk.chunk_index,
                local_page_index=offset + 1,
                backend_page_id=str(offset),
                status=status,
                char_count=char_count,
            )
        )
    return records, warnings


def _rewrite_chunk_markdown_images(
    markdown: str,
    *,
    chunk_index: int,
    images: dict[str, bytes],
) -> tuple[str, dict[str, bytes]]:
    """Namespace chunk image filenames (`cXXXX_<name>`) to avoid cross-chunk collisions."""
    if not images:
        return markdown, {}

    renamed_bytes: dict[str, bytes] = {}
    name_map: dict[str, str] = {}
    for orig_name, payload in images.items():
        base = Path(orig_name).name
        safe_name = f"c{chunk_index:04d}_{base}"
        renamed_bytes[safe_name] = payload
        name_map[orig_name] = f"images/{safe_name}"
        name_map[f"images/{base}"] = f"images/{safe_name}"
        name_map[base] = f"images/{safe_name}"

    def _replace(match: re.Match[str]) -> str:
        alt, target = match.group(1), match.group(2)
        for candidate in (target, target.lstrip("./"), Path(target).name):
            if candidate in name_map:
                return f"![{alt}]({name_map[candidate]})"
        return match.group(0)

    return IMAGE_LINK_RE.sub(_replace, markdown), renamed_bytes


def stage_and_publish_chunk(
    *,
    staging_root: Path,
    artifact_root: Path,
    job_id: str,
    chunk: ChunkRecord,
    attempt_id: str,
    generation: int,
    markdown: str,
    page_json: list[dict[str, Any]] | None,
    images: dict[str, bytes] | None = None,
) -> tuple[Path, str]:
    """Two-phase publish: write & verify in staging, then atomically publish immutable dir."""
    stage_dir = staging_root / job_id / f"c{chunk.chunk_index:04d}_g{generation}_{attempt_id}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    rewritten_md, namespaced_images = _rewrite_chunk_markdown_images(
        markdown,
        chunk_index=chunk.chunk_index,
        images=images or {},
    )
    records, warnings = build_chunk_page_records(chunk, page_json)

    md_path = stage_dir / "result.md"
    md_path.write_text(rewritten_md, encoding="utf-8")

    if page_json is not None:
        (stage_dir / "content_list.json").write_text(
            json.dumps(page_json, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    records_payload = {
        "chunk_id": chunk.chunk_id,
        "attempt_id": attempt_id,
        "generation": generation,
        "pages": [r.model_dump(mode="json") for r in records],
        "warnings": warnings,
    }
    records_bytes = (json.dumps(records_payload, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    (stage_dir / "page_records.json").write_bytes(records_bytes)

    if namespaced_images:
        img_dir = stage_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for img_name, img_bytes in namespaced_images.items():
            (img_dir / img_name).write_bytes(img_bytes)

    digest = hashlib.sha256()
    digest.update(rewritten_md.encode("utf-8"))
    digest.update(records_bytes)
    for img_name in sorted(namespaced_images):
        digest.update(img_name.encode("utf-8"))
        digest.update(namespaced_images[img_name])
    artifact_sha256 = digest.hexdigest()

    publish_parent = artifact_root / job_id / "chunks"
    publish_parent.mkdir(parents=True, exist_ok=True)
    publish_dir = publish_parent / f"c{chunk.chunk_index:04d}_g{generation}"
    if publish_dir.exists():
        shutil.rmtree(publish_dir)
    os.replace(stage_dir, publish_dir)
    return publish_dir, artifact_sha256


def assemble_job_outputs(
    *,
    artifact_root: Path,
    job_id: str,
    expected_pages: int,
    chunks: list[ChunkRecord],
) -> tuple[Path, Path, Path]:
    """Assemble committed chunk artifacts into immutable final outputs and manifests."""
    final_dir = artifact_root / job_id / "final"
    tmp_dir = artifact_root / job_id / ".final_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final_images = tmp_dir / "images"

    merged_parts: list[str] = []
    all_pages: list[PageRecord] = []
    warnings: list[str] = []

    for chunk in sorted(chunks, key=lambda c: c.chunk_index):
        if not chunk.artifact_path:
            warnings.append(f"Chunk {chunk.chunk_index} has no committed artifact_path.")
            continue
        chunk_dir = Path(chunk.artifact_path)
        md_file = chunk_dir / "result.md"
        if md_file.is_file():
            merged_parts.append(md_file.read_text(encoding="utf-8").strip())

        rec_file = chunk_dir / "page_records.json"
        if rec_file.is_file():
            rec_data = json.loads(rec_file.read_text(encoding="utf-8"))
            for raw_page in rec_data.get("pages", []):
                raw_page["artifact_ref"] = str(md_file)
                all_pages.append(PageRecord.model_validate(raw_page))
            warnings.extend(rec_data.get("warnings", []))

        src_imgs = chunk_dir / "images"
        if src_imgs.is_dir():
            final_images.mkdir(parents=True, exist_ok=True)
            for img in src_imgs.iterdir():
                if img.is_file():
                    shutil.copy2(img, final_images / img.name)

    raw_merged_md = tmp_dir / "raw_merged.md"
    raw_merged_md.write_text("\n\n".join(p for p in merged_parts if p) + "\n", encoding="utf-8")

    manifest = PageManifest(job_id=job_id, expected_pages=expected_pages, pages=all_pages)
    manifest_path = tmp_dir / "page_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    counts = manifest.summary_counts()
    qa_summary = {
        "job_id": job_id,
        "structural_integrity": {
            "expected_pages": expected_pages,
            "tracked_pages": len(all_pages),
            "counts": counts,
            "passed": counts["missing"] == 0 and counts["unverified"] == 0,
            "warnings": warnings,
        },
        "content_quality": {
            "status": "unknown_no_ground_truth",
            "note": "Phase 1 does not fabricate OCR accuracy metrics without ground truth.",
        },
        "delivery_integrity": {
            "raw_merged_md": str(final_dir / "raw_merged.md"),
            "page_manifest_json": str(final_dir / "page_manifest.json"),
            "committed_chunks": sum(1 for c in chunks if c.artifact_path),
            "total_chunks": len(chunks),
        },
    }
    qa_path = tmp_dir / "qa_summary.json"
    qa_path.write_text(
        json.dumps(qa_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(tmp_dir, final_dir)
    return (
        final_dir / "raw_merged.md",
        final_dir / "page_manifest.json",
        final_dir / "qa_summary.json",
    )
