"""Page-level structural manifest auditor and versioned immutable artifact publisher."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

from ocr_orchestrator.config import PostprocessConfig
from ocr_orchestrator.models import ChunkRecord, PageManifest, PageRecord, PageStatus
from ocr_orchestrator.pipeline.pdf_utils import IO_BLOCK_BYTES, sha256_file_stream
from ocr_orchestrator.pipeline.postprocess import (
    POSTPROCESS_RULES_VERSION,
    extract_header_footer_candidates,
    run_postprocess,
)

IMAGE_LINK_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
KNOWN_TEXT_BLOCK_TYPES = frozenset(
    {"text", "title", "header", "footer", "list", "code", "caption"}
)
NON_TEXT_BLOCK_TYPES = frozenset({"image", "table", "equation", "formula", "figure"})
UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
IMAGE_FAILURE_WARNING_TOKENS = (
    "Skipped image",
    "Skipped unauthorized image",
    "Contradictory task output directories",
    "Image attempt limit reached",
    "image byte budget exceeded",
)


def _write_bytes_fsync(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _canonical_json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def chunk_publish_dir(
    artifact_root: Path, job_id: str, chunk_index: int, generation: int, attempt_id: str
) -> Path:
    """Return the canonical immutable publish directory path for one chunk attempt."""
    return artifact_root / job_id / "chunks" / f"c{chunk_index:04d}_g{generation}_{attempt_id}"


def _classify_page_items(items: list[dict[str, Any]]) -> tuple[PageStatus, int]:
    """Determine structural status strictly from contract-valid block types."""
    total_chars = 0
    has_non_text = False
    has_valid_text_block = False
    has_unknown_block = False

    for item in items:
        block_type = str(item.get("type") or "").lower()
        if block_type not in KNOWN_TEXT_BLOCK_TYPES and block_type not in NON_TEXT_BLOCK_TYPES:
            has_unknown_block = True
            continue

        raw_text = None
        for key in ("text", "latex", "html"):
            val = item.get(key)
            if isinstance(val, str):
                raw_text = val.strip()
                break
        text = raw_text or ""
        total_chars += len(text)
        if block_type in KNOWN_TEXT_BLOCK_TYPES and raw_text is not None:
            has_valid_text_block = True
        if block_type in NON_TEXT_BLOCK_TYPES and (
            text or (isinstance(item.get("img_path"), str) and bool(item["img_path"].strip()))
        ):
            has_non_text = True

    if total_chars > 0 or has_non_text:
        return PageStatus.OK, total_chars
    if has_valid_text_block and not has_unknown_block:
        return PageStatus.BLANK_PAGE, 0
    return PageStatus.UNVERIFIED, 0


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
    """Namespace chunk images without intra-chunk basename collisions."""
    if not images:
        return markdown, {}

    sanitized_bases: dict[str, str] = {}
    base_counts: dict[str, int] = {}
    for orig_key in images:
        raw_name = Path(orig_key.replace("\\", "/")).name or "image.bin"
        safe_base = UNSAFE_FILENAME_RE.sub("_", raw_name).lstrip(".") or "image.bin"
        sanitized_bases[orig_key] = safe_base
        base_counts[safe_base] = base_counts.get(safe_base, 0) + 1

    renamed_bytes: dict[str, bytes] = {}
    exact_map: dict[str, str] = {}
    unique_base_map: dict[str, str] = {}

    for orig_key, payload in images.items():
        safe_base = sanitized_bases[orig_key]
        if base_counts[safe_base] > 1:
            key_hash = hashlib.sha256(orig_key.encode("utf-8")).hexdigest()[:8]
            safe_name = f"c{chunk_index:04d}_{key_hash}_{safe_base}"
        else:
            safe_name = f"c{chunk_index:04d}_{safe_base}"
        renamed_bytes[safe_name] = payload
        target_rel = f"images/{safe_name}"
        norm_orig = orig_key.replace("\\", "/").lstrip("./")
        exact_map[orig_key] = target_rel
        exact_map[norm_orig] = target_rel
        if base_counts[safe_base] == 1:
            unique_base_map[f"images/{Path(norm_orig).name}"] = target_rel
            unique_base_map[Path(norm_orig).name] = target_rel

    def _replace(match: re.Match[str]) -> str:
        alt, raw_target = match.group(1), match.group(2)
        stripped = raw_target.strip().lstrip("./")
        for lookup in (raw_target, stripped):
            if lookup in exact_map:
                return f"![{alt}]({exact_map[lookup]})"
        base = Path(stripped).name
        if stripped in unique_base_map:
            return f"![{alt}]({unique_base_map[stripped]})"
        if base in unique_base_map:
            return f"![{alt}]({unique_base_map[base]})"
        return match.group(0)

    return IMAGE_LINK_RE.sub(_replace, markdown), renamed_bytes


def _build_on_disk_manifest(root_dir: Path) -> bytes:
    """Compute a deterministic file manifest strictly from files already on disk."""
    entries: list[dict[str, Any]] = []
    for file_path in sorted(p for p in root_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(root_dir).as_posix()
        if rel == "artifact_manifest.json":
            continue
        entries.append(
            {
                "path": rel,
                "size": file_path.stat().st_size,
                "sha256": sha256_file_stream(file_path),
            }
        )
    return _canonical_json_bytes({"files": entries})


def _is_safe_manifest_relpath(rel: str) -> bool:
    if not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = PurePosixPath(rel).parts
    return bool(parts) and all(part not in ("", ".", "..") for part in parts)


def stage_chunk_artifact(
    *,
    artifact_root: Path,
    job_id: str,
    chunk: ChunkRecord,
    attempt_id: str,
    generation: int,
    markdown: str,
    page_json: list[dict[str, Any]] | None,
    images: dict[str, bytes] | None = None,
    extra_warnings: list[str] | None = None,
) -> tuple[Path, str]:
    """Write all chunk artifacts to same-volume staging and build an on-disk manifest."""
    stage_dir = (
        artifact_root
        / job_id
        / ".staging"
        / f"c{chunk.chunk_index:04d}_g{generation}_{attempt_id}"
    )
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    rewritten_md, namespaced_images = _rewrite_chunk_markdown_images(
        markdown,
        chunk_index=chunk.chunk_index,
        images=images or {},
    )
    records, warnings = build_chunk_page_records(chunk, page_json)
    if extra_warnings:
        warnings.extend(extra_warnings)

    _write_bytes_fsync(stage_dir / "result.md", rewritten_md.encode("utf-8"))
    if page_json is not None:
        _write_bytes_fsync(stage_dir / "content_list.json", _canonical_json_bytes(page_json))

    records_payload = {
        "chunk_id": chunk.chunk_id,
        "attempt_id": attempt_id,
        "generation": generation,
        "pages": [r.model_dump(mode="json") for r in records],
        "warnings": warnings,
    }
    _write_bytes_fsync(stage_dir / "page_records.json", _canonical_json_bytes(records_payload))

    if namespaced_images:
        img_dir = stage_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for img_name, img_bytes in namespaced_images.items():
            _write_bytes_fsync(img_dir / img_name, img_bytes)

    manifest_bytes = _build_on_disk_manifest(stage_dir)
    _write_bytes_fsync(stage_dir / "artifact_manifest.json", manifest_bytes)
    artifact_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    return stage_dir, artifact_sha256


def verify_chunk_artifact(
    chunk_dir: Path, expected_sha256: str | None = None
) -> tuple[bool, list[str]]:
    """Verify chunk artifact directory integrity, containment, and exact file set."""
    resolved_dir = chunk_dir.resolve(strict=False)
    manifest_file = resolved_dir / "artifact_manifest.json"
    if not manifest_file.is_file() or manifest_file.is_symlink():
        return False, [f"Missing artifact_manifest.json in {chunk_dir}"]

    manifest_bytes = manifest_file.read_bytes()
    actual_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_sha256 and actual_sha != expected_sha256:
        return False, [
            f"Manifest SHA mismatch in {chunk_dir}: {actual_sha} != {expected_sha256}"
        ]

    try:
        manifest_data = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return False, [f"Invalid artifact_manifest.json in {chunk_dir}: {exc}"]

    entries = manifest_data.get("files") if isinstance(manifest_data, dict) else None
    if not isinstance(entries, list):
        return False, [f"Malformed file list in {manifest_file}"]

    errors: list[str] = []
    listed_paths: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            errors.append(f"Malformed manifest entry in {chunk_dir}")
            continue
        rel = entry["path"]
        if not _is_safe_manifest_relpath(rel):
            errors.append(f"Unsafe manifest path '{rel}' in {chunk_dir}")
            continue
        if rel in listed_paths:
            errors.append(f"Duplicate manifest path '{rel}' in {chunk_dir}")
            continue
        listed_paths.add(rel)

        target = (resolved_dir / rel).resolve(strict=False)
        if not target.is_relative_to(resolved_dir) or target.is_symlink() or not target.is_file():
            errors.append(f"Missing or invalid artifact file: {rel}")
            continue
        if target.stat().st_size != entry.get("size"):
            errors.append(f"Size mismatch for {rel}")
            continue
        if sha256_file_stream(target) != entry.get("sha256"):
            errors.append(f"Digest mismatch for {rel}")

    for required in ("result.md", "page_records.json"):
        if required not in listed_paths:
            errors.append(f"Required artifact '{required}' absent from manifest")

    disk_paths = {
        p.relative_to(resolved_dir).as_posix()
        for p in resolved_dir.rglob("*")
        if p.is_file() or p.is_symlink()
    } - {"artifact_manifest.json"}
    extra_files = sorted(disk_paths - listed_paths)
    if extra_files:
        errors.append(f"Unexpected unlisted files in {chunk_dir}: {extra_files}")

    return len(errors) == 0, errors


def _verified_manifest_images(chunk_dir: Path) -> list[str]:
    data = json.loads((chunk_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    rels: list[str] = []
    for entry in data.get("files", []):
        rel = entry.get("path", "")
        if isinstance(rel, str) and rel.startswith("images/") and _is_safe_manifest_relpath(rel):
            rels.append(rel)
    return rels


def publish_staged_chunk(
    *,
    stage_dir: Path,
    artifact_root: Path,
    job_id: str,
    chunk_index: int,
    generation: int,
    attempt_id: str,
    expected_sha256: str | None = None,
) -> Path:
    """Atomically promote a verified staging directory into an immutable versioned path."""
    publish_parent = artifact_root / job_id / "chunks"
    publish_parent.mkdir(parents=True, exist_ok=True)
    publish_dir = chunk_publish_dir(artifact_root, job_id, chunk_index, generation, attempt_id)
    if publish_dir.exists():
        ok, errs = verify_chunk_artifact(publish_dir, expected_sha256=expected_sha256)
        if not ok:
            raise ValueError(
                f"Existing published artifact {publish_dir} failed verification: {errs}"
            )
        if stage_dir.exists() and stage_dir != publish_dir:
            shutil.rmtree(stage_dir, ignore_errors=True)
        return publish_dir

    ok, errs = verify_chunk_artifact(stage_dir, expected_sha256=expected_sha256)
    if not ok:
        raise ValueError(f"Staged artifact {stage_dir} failed pre-publish verification: {errs}")
    os.replace(stage_dir, publish_dir)
    return publish_dir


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
    extra_warnings: list[str] | None = None,
) -> tuple[Path, str]:
    """Two-phase publish: write & verify in same-volume staging, then publish immutably."""
    del staging_root
    stage_dir, artifact_sha256 = stage_chunk_artifact(
        artifact_root=artifact_root,
        job_id=job_id,
        chunk=chunk,
        attempt_id=attempt_id,
        generation=generation,
        markdown=markdown,
        page_json=page_json,
        images=images,
        extra_warnings=extra_warnings,
    )
    publish_dir = publish_staged_chunk(
        stage_dir=stage_dir,
        artifact_root=artifact_root,
        job_id=job_id,
        chunk_index=chunk.chunk_index,
        generation=generation,
        attempt_id=attempt_id,
        expected_sha256=artifact_sha256,
    )
    return publish_dir, artifact_sha256


def _unverified_chunk_pages(chunk: ChunkRecord) -> list[PageRecord]:
    return [
        PageRecord(
            global_page_index=chunk.page_start + offset,
            chunk_index=chunk.chunk_index,
            local_page_index=offset + 1,
            backend_page_id=None,
            status=PageStatus.UNVERIFIED,
            char_count=0,
        )
        for offset in range(chunk.page_end - chunk.page_start + 1)
    ]


def _audit_page_coverage(
    pages: list[PageRecord], expected_pages: int
) -> tuple[list[PageRecord], int]:
    by_page: dict[int, list[PageRecord]] = {}
    for rec in pages:
        by_page.setdefault(rec.global_page_index, []).append(rec)

    duplicate_count = 0
    ordered: list[PageRecord] = []
    for gpage in range(1, expected_pages + 1):
        matches = by_page.get(gpage)
        if not matches:
            ordered.append(
                PageRecord(
                    global_page_index=gpage,
                    chunk_index=0,
                    local_page_index=1,
                    backend_page_id=None,
                    status=PageStatus.MISSING,
                    char_count=0,
                )
            )
            continue
        if len(matches) > 1:
            duplicate_count += len(matches) - 1
        ordered.append(matches[0])
    return ordered, duplicate_count


def _count_broken_image_links(merged_md_path: Path, final_images_dir: Path) -> int:
    broken = 0
    with merged_md_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            for match in IMAGE_LINK_RE.finditer(line):
                target = match.group(2).strip().split(None, 1)[0]
                if not target.startswith("images/"):
                    broken += 1
                    continue
                img_name = target[len("images/") :]
                if not _is_safe_manifest_relpath(img_name) or not (
                    final_images_dir / img_name
                ).is_file():
                    broken += 1
    return broken


def _md_has_non_whitespace(md_file: Path) -> bool:
    with md_file.open("r", encoding="utf-8") as fh:
        while True:
            buf = fh.read(65536)
            if not buf:
                return False
            if buf.strip():
                return True


def assemble_job_outputs(
    *,
    artifact_root: Path,
    job_id: str,
    expected_pages: int,
    chunks: list[ChunkRecord],
    postprocess_config: PostprocessConfig | None = None,
) -> tuple[Path, Path, Path]:
    """Assemble committed and missing/unverified chunks into immutable final outputs."""
    job_root = artifact_root / job_id
    job_root.mkdir(parents=True, exist_ok=True)
    version_tag = uuid.uuid4().hex[:8]
    tmp_dir = job_root / f".final_tmp_{version_tag}"
    final_dir = job_root / f"final_v{version_tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _assemble_into_tmp_dir(
            tmp_dir=tmp_dir,
            final_dir=final_dir,
            job_id=job_id,
            expected_pages=expected_pages,
            chunks=chunks,
            postprocess_config=postprocess_config,
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _assemble_into_tmp_dir(
    *,
    tmp_dir: Path,
    final_dir: Path,
    job_id: str,
    expected_pages: int,
    chunks: list[ChunkRecord],
    postprocess_config: PostprocessConfig | None,
) -> tuple[Path, Path, Path]:
    final_images = tmp_dir / "images"

    raw_merged_md = tmp_dir / "raw_merged.md"
    raw_pages: list[PageRecord] = []
    warnings: list[str] = []
    delivery_errors: list[str] = []
    committed_chunk_dirs: list[Path] = []
    committed_count = 0
    wrote_any_md = False

    with raw_merged_md.open("wb") as merged_fh:
        for chunk in sorted(chunks, key=lambda c: c.chunk_index):
            if chunk.status.value != "committed" or not chunk.artifact_path:
                delivery_errors.append(
                    f"Chunk {chunk.chunk_index} is {chunk.status.value} "
                    f"(pages {chunk.page_start}-{chunk.page_end})."
                )
                raw_pages.extend(_unverified_chunk_pages(chunk))
                continue

            chunk_dir = Path(chunk.artifact_path)
            ok, v_errors = verify_chunk_artifact(chunk_dir, chunk.artifact_sha256)
            if not ok:
                delivery_errors.extend(v_errors)
                raw_pages.extend(_unverified_chunk_pages(chunk))
                continue

            committed_count += 1
            committed_chunk_dirs.append(chunk_dir)
            md_file = chunk_dir / "result.md"
            rec_file = chunk_dir / "page_records.json"
            rec_data = json.loads(rec_file.read_text(encoding="utf-8"))
            chunk_pages: list[PageRecord] = []
            for raw_page in rec_data.get("pages", []):
                raw_page["artifact_ref"] = str(md_file)
                chunk_pages.append(PageRecord.model_validate(raw_page))
            raw_pages.extend(chunk_pages)

            chunk_warnings = rec_data.get("warnings", [])
            warnings.extend(chunk_warnings)
            for warn in chunk_warnings:
                if any(tok in warn for tok in IMAGE_FAILURE_WARNING_TOKENS):
                    delivery_errors.append(warn)

            has_ok_text_pages = any(
                p.status == PageStatus.OK and p.char_count > 0 for p in chunk_pages
            )
            has_md_content = _md_has_non_whitespace(md_file)
            if has_ok_text_pages and not has_md_content:
                delivery_errors.append(
                    f"Chunk {chunk.chunk_index} reported OK text pages but result.md is empty."
                )

            if md_file.stat().st_size > 0 and has_md_content:
                if wrote_any_md:
                    merged_fh.write(b"\n\n")
                with md_file.open("rb") as part_fh:
                    while True:
                        buf = part_fh.read(IO_BLOCK_BYTES)
                        if not buf:
                            break
                        merged_fh.write(buf)
                wrote_any_md = True

            for rel_img in _verified_manifest_images(chunk_dir):
                src_img = chunk_dir / rel_img
                dest_img = final_images / Path(rel_img).name
                final_images.mkdir(parents=True, exist_ok=True)
                if dest_img.exists():
                    delivery_errors.append(
                        f"Image filename collision in final dir: {dest_img.name}"
                    )
                else:
                    shutil.copy2(src_img, dest_img)

        if wrote_any_md:
            merged_fh.write(b"\n")
        merged_fh.flush()
        os.fsync(merged_fh.fileno())

    audited_pages, duplicate_pages = _audit_page_coverage(raw_pages, expected_pages)
    if duplicate_pages > 0:
        warnings.append(f"Detected {duplicate_pages} duplicate page records.")

    manifest = PageManifest(job_id=job_id, expected_pages=expected_pages, pages=audited_pages)
    _write_bytes_fsync(
        tmp_dir / "page_manifest.json", _canonical_json_bytes(manifest.model_dump(mode="json"))
    )

    pp_cfg = postprocess_config or PostprocessConfig()
    clean_md_path = tmp_dir / "clean.md"
    report_json_path = tmp_dir / "postprocess_report.json"
    clean_written = False
    clean_broken_links = 0
    if pp_cfg.enabled:
        try:
            hf_candidates = (
                extract_header_footer_candidates(
                    committed_chunk_dirs, min_repeats=pp_cfg.min_header_footer_repeats
                )
                if pp_cfg.strip_repeated_headers_footers
                else set()
            )
            pp_report = run_postprocess(
                raw_md_path=raw_merged_md,
                out_clean_md=clean_md_path,
                out_report_json=report_json_path,
                config=pp_cfg,
                header_footer_candidates=hf_candidates,
            )
            warnings.extend(pp_report.get("warnings", []))
            clean_broken_links = _count_broken_image_links(clean_md_path, final_images)
            if clean_broken_links > 0:
                delivery_errors.append(
                    f"clean.md contains {clean_broken_links} broken image link(s)."
                )
            clean_written = True
        except Exception as exc:
            delivery_errors.append(f"Post-processing error: {exc}")

    counts = manifest.summary_counts()
    broken_links = _count_broken_image_links(raw_merged_md, final_images)
    structural_passed = (
        len(audited_pages) == expected_pages
        and duplicate_pages == 0
        and counts["missing"] == 0
        and counts["unverified"] == 0
    )
    delivery_passed = (
        committed_count == len(chunks)
        and len(delivery_errors) == 0
        and broken_links == 0
        and clean_broken_links == 0
        and raw_merged_md.is_file()
    )

    delivery_integrity: dict[str, Any] = {
        "passed": delivery_passed,
        "raw_merged_md": str(final_dir / "raw_merged.md"),
        "raw_merged_bytes": raw_merged_md.stat().st_size,
        "raw_merged_sha256": sha256_file_stream(raw_merged_md),
        "page_manifest_json": str(final_dir / "page_manifest.json"),
        "committed_chunks": committed_count,
        "total_chunks": len(chunks),
        "broken_image_links": broken_links,
        "delivery_errors": delivery_errors,
        "postprocess_enabled": pp_cfg.enabled,
    }
    if clean_written:
        delivery_integrity["clean_md"] = str(final_dir / "clean.md")
        delivery_integrity["clean_md_bytes"] = clean_md_path.stat().st_size
        delivery_integrity["clean_md_sha256"] = sha256_file_stream(clean_md_path)
        delivery_integrity["postprocess_version"] = POSTPROCESS_RULES_VERSION
        delivery_integrity["postprocess_report_json"] = str(final_dir / "postprocess_report.json")

    qa_summary = {
        "job_id": job_id,
        "structural_integrity": {
            "expected_pages": expected_pages,
            "tracked_pages": len(audited_pages),
            "counts": counts,
            "duplicate_pages": duplicate_pages,
            "passed": structural_passed,
            "warnings": warnings,
        },
        "content_quality": {
            "status": "unknown_no_ground_truth",
            "note": "Control plane does not fabricate OCR accuracy metrics without ground truth.",
        },
        "delivery_integrity": delivery_integrity,
        "overall_deliverable": bool(structural_passed and delivery_passed),
    }
    _write_bytes_fsync(tmp_dir / "qa_summary.json", _canonical_json_bytes(qa_summary))

    os.replace(tmp_dir, final_dir)
    return (
        final_dir / "raw_merged.md",
        final_dir / "page_manifest.json",
        final_dir / "qa_summary.json",
    )


def reprocess_final_dir(
    *,
    artifact_root: Path,
    job_id: str,
    old_final_dir: Path,
    chunk_dirs: list[Path],
    postprocess_config: PostprocessConfig,
) -> tuple[Path, Path, Path | None, Path, Path, bool]:
    """Deterministically rebuild `clean.md` into a new immutable `final_v<tag>` snapshot."""
    raw_src = old_final_dir / "raw_merged.md"
    manifest_src = old_final_dir / "page_manifest.json"
    if not raw_src.is_file() or not manifest_src.is_file():
        raise FileNotFoundError(
            f"Immutable source outputs missing in '{old_final_dir}'."
        )

    job_root = artifact_root / job_id
    version_tag = uuid.uuid4().hex[:8]
    tmp_dir = job_root / f".final_tmp_{version_tag}"
    final_dir = job_root / f"final_v{version_tag}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _reprocess_into_tmp_dir(
            tmp_dir=tmp_dir,
            final_dir=final_dir,
            old_final_dir=old_final_dir,
            raw_src=raw_src,
            manifest_src=manifest_src,
            chunk_dirs=chunk_dirs,
            postprocess_config=postprocess_config,
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _reprocess_into_tmp_dir(
    *,
    tmp_dir: Path,
    final_dir: Path,
    old_final_dir: Path,
    raw_src: Path,
    manifest_src: Path,
    chunk_dirs: list[Path],
    postprocess_config: PostprocessConfig,
) -> tuple[Path, Path, Path | None, Path, Path, bool]:
    raw_dest = tmp_dir / "raw_merged.md"
    manifest_dest = tmp_dir / "page_manifest.json"
    shutil.copy2(raw_src, raw_dest)
    shutil.copy2(manifest_src, manifest_dest)
    images_src = old_final_dir / "images"
    final_images = tmp_dir / "images"
    if images_src.is_dir():
        shutil.copytree(images_src, final_images)

    old_qa_path = old_final_dir / "qa_summary.json"
    qa_data: dict[str, Any] = (
        json.loads(old_qa_path.read_text(encoding="utf-8"))
        if old_qa_path.is_file()
        else {}
    )
    delivery = dict(qa_data.get("delivery_integrity", {}))
    delivery_errors = [
        err
        for err in delivery.get("delivery_errors", [])
        if not str(err).startswith("clean.md ") and not str(err).startswith("Post-processing ")
    ]

    clean_dest = tmp_dir / "clean.md"
    report_dest = tmp_dir / "postprocess_report.json"
    clean_final: Path | None = None
    clean_broken = 0
    if postprocess_config.enabled:
        hf_candidates = (
            extract_header_footer_candidates(
                chunk_dirs, min_repeats=postprocess_config.min_header_footer_repeats
            )
            if postprocess_config.strip_repeated_headers_footers
            else set()
        )
        run_postprocess(
            raw_md_path=raw_dest,
            out_clean_md=clean_dest,
            out_report_json=report_dest,
            config=postprocess_config,
            header_footer_candidates=hf_candidates,
        )
        clean_broken = _count_broken_image_links(clean_dest, final_images)
        if clean_broken > 0:
            delivery_errors.append(f"clean.md contains {clean_broken} broken image link(s).")
        delivery["clean_md"] = str(final_dir / "clean.md")
        delivery["clean_md_bytes"] = clean_dest.stat().st_size
        delivery["clean_md_sha256"] = sha256_file_stream(clean_dest)
        delivery["postprocess_version"] = POSTPROCESS_RULES_VERSION
        delivery["postprocess_report_json"] = str(final_dir / "postprocess_report.json")
        clean_final = final_dir / "clean.md"
    else:
        for obsolete in (
            "clean_md",
            "clean_md_bytes",
            "clean_md_sha256",
            "postprocess_report_json",
        ):
            delivery.pop(obsolete, None)

    broken_raw = _count_broken_image_links(raw_dest, final_images)
    delivery_passed = (
        len(delivery_errors) == 0
        and broken_raw == 0
        and clean_broken == 0
        and int(delivery.get("committed_chunks", 0)) == int(delivery.get("total_chunks", 0))
    )
    delivery["passed"] = delivery_passed
    delivery["raw_merged_md"] = str(final_dir / "raw_merged.md")
    delivery["page_manifest_json"] = str(final_dir / "page_manifest.json")
    delivery["delivery_errors"] = delivery_errors
    delivery["postprocess_enabled"] = postprocess_config.enabled
    qa_data["delivery_integrity"] = delivery
    structural_ok = bool(qa_data.get("structural_integrity", {}).get("passed", False))
    qa_data["overall_deliverable"] = bool(structural_ok and delivery_passed)
    _write_bytes_fsync(tmp_dir / "qa_summary.json", _canonical_json_bytes(qa_data))

    os.replace(tmp_dir, final_dir)
    return (
        final_dir,
        final_dir / "raw_merged.md",
        clean_final,
        final_dir / "page_manifest.json",
        final_dir / "qa_summary.json",
        delivery_passed,
    )


def cleanup_unreferenced_artifacts(
    artifact_root: Path,
    job_id: str,
    referenced_chunk_dirs: set[Path],
    referenced_final_dir: Path | None,
) -> int:
    """Garbage-collect unreferenced staging, chunk, and stale final directories for a job."""
    job_root = artifact_root / job_id
    if not job_root.is_dir():
        return 0
    removed = 0
    resolved_chunks = {p.resolve(strict=False) for p in referenced_chunk_dirs}
    resolved_final = referenced_final_dir.resolve(strict=False) if referenced_final_dir else None

    staging_dir = job_root / ".staging"
    if staging_dir.is_dir():
        shutil.rmtree(staging_dir, ignore_errors=True)
        removed += 1

    chunks_dir = job_root / "chunks"
    if chunks_dir.is_dir():
        for entry in chunks_dir.iterdir():
            if entry.is_dir() and entry.resolve(strict=False) not in resolved_chunks:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1

    for entry in job_root.iterdir():
        if entry.is_dir() and (
            entry.name.startswith("final_v") or entry.name.startswith(".final_tmp_")
        ):
            if resolved_final is None or entry.resolve(strict=False) != resolved_final:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
    return removed
