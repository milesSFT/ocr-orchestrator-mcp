"""Versioned deterministic Chinese Markdown post-processing over immutable raw outputs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ocr_orchestrator.config import PostprocessConfig
from ocr_orchestrator.pipeline.pdf_utils import sha256_file_stream

POSTPROCESS_RULES_VERSION = "v1"

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_TERMINAL_PUNCT = frozenset("。！？：；….”’）】》.!?:;")
_PAGE_NUMBER_RES = (
    re.compile(r"^-?\s*\d{1,4}\s*-?$"),
    re.compile(r"^第\s*\d{1,4}\s*页(?:\s*/\s*共\s*\d{1,4}\s*页)?$"),
    re.compile(r"^Page\s+\d+(?:\s+of\s+\d+)?$", re.IGNORECASE),
)
_PIPE_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_PIPE_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")
_INLINE_PROTECT_RE = re.compile(
    r"!\[[^\]]*\]\([^)]+\)"
    r"|`+[^`\n]+`+"
    r"|(?<!\$)\$(?!\s)(?![0-9][0-9.,]*(?:\s|$))([^$\n]+?)(?<!\s)\$(?!\$)"
)
# CommonMark: backtick fence info strings MUST NOT contain backticks.
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(?:(`{3,})[^`\n]*|(~{3,})[^\n]*)$")
_HTML_TABLE_OPEN_RE = re.compile(r"^<table(?:\s|>|$)", re.IGNORECASE)
_NON_PROSE_PREFIX_RE = re.compile(
    r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||[-*_]{3,}\s*$"
    r"|\*\*.*\*\*\s*$"
    r"|[（(][一二三四五六七八九十\d]+[）)]"
    r"|[一二三四五六七八九十]+[、.])"
)


@dataclass(frozen=True)
class _Sentinels:
    hf: str
    blk_prefix: str
    inl_prefix: str


def _make_sentinels(text: str) -> _Sentinels:
    while True:
        nonce = uuid.uuid4().hex[:8]
        token_root = f"\x00PP_{nonce}_"
        if token_root not in text:
            return _Sentinels(
                hf=f"{token_root}HF\x00",
                blk_prefix=f"{token_root}BLK_",
                inl_prefix=f"{token_root}INL_",
            )


def _write_bytes_fsync(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _is_isolated_page_number(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(pat.match(stripped) for pat in _PAGE_NUMBER_RES)


def _is_short_prose_candidate(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    if _NON_PROSE_PREFIX_RE.match(stripped) or stripped.startswith("!["):
        return False
    return True


def extract_header_footer_candidates(
    chunk_dirs: list[Path],
    *,
    min_repeats: int = 3,
) -> set[str]:
    """Derive repeated header/footer candidates from per-page `content_list.json` blocks."""
    freq: Counter[str] = Counter()
    for c_idx, chunk_dir in enumerate(chunk_dirs):
        cl_path = chunk_dir / "content_list.json"
        if not cl_path.is_file():
            continue
        try:
            blocks = json.loads(cl_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(blocks, list):
            continue

        by_page: dict[tuple[int, int], list[str]] = {}
        for item in blocks:
            if not isinstance(item, dict):
                continue
            page_idx = item.get("page_idx")
            text = str(item.get("text") or "").strip()
            if not isinstance(page_idx, int) or not text:
                continue
            by_page.setdefault((c_idx, page_idx), []).extend(
                ln.strip() for ln in text.splitlines() if ln.strip()
            )

        for lines in by_page.values():
            edge_lines: set[str] = set()
            if lines and _is_short_prose_candidate(lines[0]):
                edge_lines.add(lines[0])
            if len(lines) > 1 and _is_short_prose_candidate(lines[-1]):
                edge_lines.add(lines[-1])
            for candidate in edge_lines:
                freq[candidate] += 1

    return {line for line, count in freq.items() if count >= min_repeats}


def _extract_protected_blocks(text: str, sentinels: _Sentinels) -> tuple[str, list[str]]:
    """Replace fenced code blocks, `$$` math blocks, and HTML tables with unique placeholders."""
    lines = text.split("\n")
    out: list[str] = []
    blocks: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        m_fence = _FENCE_OPEN_RE.match(line)
        if m_fence:
            fence = m_fence.group(1) or m_fence.group(2)
            assert fence is not None
            fchar, flen = fence[0], len(fence)
            close_re = re.compile(rf"^ {{0,3}}{re.escape(fchar)}{{{flen},}}\s*$")
            buf = [line]
            i += 1
            while i < n:
                buf.append(lines[i])
                if close_re.match(lines[i]):
                    i += 1
                    break
                i += 1
            out.append(f"{sentinels.blk_prefix}{len(blocks)}\x00")
            blocks.append("\n".join(buf))
            continue

        stripped = line.strip()
        if stripped.startswith("$$"):
            buf = [line]
            closed_same = len(stripped) >= 4 and stripped.endswith("$$")
            i += 1
            while not closed_same and i < n:
                buf.append(lines[i])
                if lines[i].strip().endswith("$$"):
                    i += 1
                    break
                i += 1
            out.append(f"{sentinels.blk_prefix}{len(blocks)}\x00")
            blocks.append("\n".join(buf))
            continue

        if _HTML_TABLE_OPEN_RE.match(stripped):
            buf = [line]
            closed_same = "</table>" in stripped.lower()
            i += 1
            while not closed_same and i < n:
                buf.append(lines[i])
                if "</table>" in lines[i].lower():
                    i += 1
                    break
                i += 1
            out.append(f"{sentinels.blk_prefix}{len(blocks)}\x00")
            blocks.append("\n".join(buf))
            continue

        out.append(line)
        i += 1

    return "\n".join(out), blocks


def _protect_inline_spans(line: str, spans: list[str], sentinels: _Sentinels) -> str:
    if line.startswith(sentinels.blk_prefix) or line == sentinels.hf:
        return line

    def _repl(match: re.Match[str]) -> str:
        idx = len(spans)
        spans.append(match.group(0))
        return f"{sentinels.inl_prefix}{idx}\x00"

    return _INLINE_PROTECT_RE.sub(_repl, line)


def _restore_inline_spans(line: str, spans: list[str], inl_re: re.Pattern[str]) -> str:
    if not spans or "\x00" not in line:
        return line
    return inl_re.sub(lambda m: spans[int(m.group(1))], line)


def _pipe_col_count(row: str) -> int:
    return len(row.strip().strip("|").split("|"))


def _parse_pipe_table_at(lines: list[str], start: int) -> tuple[int, list[str], int] | None:
    if start + 1 >= len(lines):
        return None
    if not _PIPE_TABLE_ROW_RE.match(lines[start]) or not _PIPE_TABLE_SEP_RE.match(lines[start + 1]):
        return None
    header_cols = _pipe_col_count(lines[start])
    sep_cols = _pipe_col_count(lines[start + 1])
    if header_cols == 0 or header_cols != sep_cols:
        return None
    end = start + 2
    while end < len(lines) and _PIPE_TABLE_ROW_RE.match(lines[end]):
        end += 1
    return end, lines[start:end], header_cols


def _try_merge_table_continuation(
    lines: list[str],
    cursor: int,
    cur_table: list[str],
    cols_a: int,
    sentinels: _Sentinels,
    warnings: list[str],
) -> int | None:
    scan = cursor
    saw_hf = False
    while scan < len(lines) and (not lines[scan].strip() or lines[scan] == sentinels.hf):
        if lines[scan] == sentinels.hf:
            saw_hf = True
        scan += 1
    if scan >= len(lines):
        return None

    next_parsed = _parse_pipe_table_at(lines, scan)
    if next_parsed is not None:
        end_b, table_b, cols_b = next_parsed
        same_header = table_b[0].strip() == cur_table[0].strip() and (
            table_b[1].strip() == cur_table[1].strip()
        )
        if not same_header:
            return None
        if cols_a != cols_b:
            warnings.append(f"Skipped merging split tables ({cols_a} vs {cols_b} cols).")
            return None
        cur_table.extend(table_b[2:])
        return end_b

    if (
        saw_hf
        and _PIPE_TABLE_ROW_RE.match(lines[scan])
        and not _PIPE_TABLE_SEP_RE.match(lines[scan])
    ):
        cols_b = _pipe_col_count(lines[scan])
        if cols_b != cols_a:
            warnings.append(f"Skipped merging headless split rows ({cols_a} vs {cols_b} cols).")
            return None
        end_b = scan
        while end_b < len(lines) and _PIPE_TABLE_ROW_RE.match(lines[end_b]):
            if _pipe_col_count(lines[end_b]) != cols_a:
                break
            cur_table.append(lines[end_b])
            end_b += 1
        return end_b

    return None


def _merge_split_tables(
    lines: list[str],
    sentinels: _Sentinels,
    warnings: list[str],
) -> tuple[list[str], int]:
    """Merge split Markdown tables only across matching repeated headers or headless rows."""
    out: list[str] = []
    merged_count = 0
    i = 0
    n = len(lines)

    while i < n:
        parsed = _parse_pipe_table_at(lines, i)
        if parsed is None:
            out.append(lines[i])
            i += 1
            continue

        cursor, table_a, cols_a = parsed
        cur_table = list(table_a)
        while cursor < n:
            next_cursor = _try_merge_table_continuation(
                lines, cursor, cur_table, cols_a, sentinels, warnings
            )
            if next_cursor is None:
                break
            merged_count += 1
            cursor = next_cursor

        out.extend(cur_table)
        i = cursor

    return out, merged_count


def _can_join_zh_lines(
    prev_line: str,
    cur_line: str,
    spans: list[str],
    sentinels: _Sentinels,
    inl_re: re.Pattern[str],
) -> bool:
    if not prev_line.strip() or not cur_line.strip():
        return False
    if prev_line.startswith(sentinels.blk_prefix) or cur_line.startswith(sentinels.blk_prefix):
        return False
    if _NON_PROSE_PREFIX_RE.match(prev_line) or _NON_PROSE_PREFIX_RE.match(cur_line):
        return False
    real_prev = _restore_inline_spans(prev_line, spans, inl_re).rstrip()
    real_cur = _restore_inline_spans(cur_line, spans, inl_re).lstrip()
    if real_prev.startswith("![") or real_cur.startswith("!["):
        return False
    if not _CJK_RE.search(real_prev):
        return False
    if real_prev[-1] in _TERMINAL_PUNCT:
        return False
    return True


def _is_ascii_word_or_inline_edge(ch: str) -> bool:
    return (ch.isascii() and ch.isalnum()) or ch in ("`", "$")


def _join_prose_pair(
    prev_line: str,
    cur_line: str,
    spans: list[str],
    inl_re: re.Pattern[str],
) -> str:
    left = prev_line.rstrip()
    right = cur_line.lstrip()
    real_left = _restore_inline_spans(left, spans, inl_re)
    real_right = _restore_inline_spans(right, spans, inl_re)
    if (
        real_left
        and real_right
        and _is_ascii_word_or_inline_edge(real_left[-1])
        and _is_ascii_word_or_inline_edge(real_right[0])
    ):
        return f"{left} {right}"
    return f"{left}{right}"


def postprocess_markdown(
    raw_text: str,
    *,
    config: PostprocessConfig,
    header_footer_candidates: set[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Apply deterministic Phase 3 post-processing rules to raw Markdown text."""
    warnings: list[str] = []
    removed_hf: list[str] = []
    merged_paragraphs = 0
    merged_tables = 0

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    sentinels = _make_sentinels(text)
    inl_re = re.compile(rf"{re.escape(sentinels.inl_prefix)}(\d+)\x00")
    masked_text, blocks = _extract_protected_blocks(text, sentinels)
    lines = masked_text.split("\n")

    if config.normalize_whitespace:
        lines = [
            ln if ln.startswith(sentinels.blk_prefix) else ln.rstrip(" \t")
            for ln in lines
        ]

    if config.strip_repeated_headers_footers:
        candidates = header_footer_candidates or set()
        new_lines: list[str] = []
        for ln in lines:
            stripped = ln.strip()
            if not ln.startswith(sentinels.blk_prefix) and (
                stripped in candidates or _is_isolated_page_number(stripped)
            ):
                removed_hf.append(stripped)
                new_lines.append(sentinels.hf)
            else:
                new_lines.append(ln)
        lines = new_lines

    if config.merge_split_tables:
        lines, merged_tables = _merge_split_tables(lines, sentinels, warnings)

    lines = [ln for ln in lines if ln != sentinels.hf]

    inline_spans: list[str] = []
    lines = [_protect_inline_spans(ln, inline_spans, sentinels) for ln in lines]

    if config.merge_broken_zh_paragraphs:
        joined: list[str] = []
        for ln in lines:
            if joined and _can_join_zh_lines(joined[-1], ln, inline_spans, sentinels, inl_re):
                joined[-1] = _join_prose_pair(joined[-1], ln, inline_spans, inl_re)
                merged_paragraphs += 1
            else:
                joined.append(ln)
        lines = joined

    if config.normalize_whitespace:
        collapsed: list[str] = []
        blank_run = 0
        for ln in lines:
            if not ln.strip():
                blank_run += 1
                if blank_run <= 2:
                    collapsed.append("")
            else:
                blank_run = 0
                collapsed.append(ln)
        lines = collapsed

    restored = [_restore_inline_spans(ln, inline_spans, inl_re) for ln in lines]
    final_lines: list[str] = []
    for ln in restored:
        if ln.startswith(sentinels.blk_prefix) and ln.endswith("\x00"):
            idx = int(ln[len(sentinels.blk_prefix) : -1])
            final_lines.append(blocks[idx])
        else:
            final_lines.append(ln)

    clean_text = "\n".join(final_lines).strip()
    if clean_text:
        clean_text += "\n"

    cfg_payload = json.dumps(
        {
            "rules_version": POSTPROCESS_RULES_VERSION,
            **config.model_dump(mode="json"),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return clean_text, {
        "rules_version": POSTPROCESS_RULES_VERSION,
        "config_hash": hashlib.sha256(cfg_payload.encode("utf-8")).hexdigest(),
        "removed_headers_footers": removed_hf,
        "removed_header_footer_count": len(removed_hf),
        "merged_paragraphs": merged_paragraphs,
        "merged_tables": merged_tables,
        "warnings": warnings,
    }


def run_postprocess(
    *,
    raw_md_path: Path,
    out_clean_md: Path,
    out_report_json: Path,
    config: PostprocessConfig,
    header_footer_candidates: set[str] | None = None,
) -> dict[str, Any]:
    """Read immutable `raw_md_path` and write `clean.md` + `postprocess_report.json`."""
    raw_text = raw_md_path.read_text(encoding="utf-8")
    clean_text, metrics = postprocess_markdown(
        raw_text,
        config=config,
        header_footer_candidates=header_footer_candidates,
    )
    _write_bytes_fsync(out_clean_md, clean_text.encode("utf-8"))
    report = {
        **metrics,
        "raw_sha256": sha256_file_stream(raw_md_path),
        "clean_sha256": sha256_file_stream(out_clean_md),
        "raw_bytes": raw_md_path.stat().st_size,
        "clean_bytes": out_clean_md.stat().st_size,
    }
    report_bytes = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _write_bytes_fsync(out_report_json, report_bytes)
    return report
