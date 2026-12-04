#!/usr/bin/env python3
"""Synthetic golden-corpus regression evaluator for Phase 3 deterministic post-processing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ocr_orchestrator.config import PostprocessConfig
from ocr_orchestrator.pipeline.postprocess import POSTPROCESS_RULES_VERSION, postprocess_markdown

DEFAULT_GOLDEN_DIR = Path(__file__).resolve().parents[1] / "data" / "golden"


def _levenshtein_bounded(a: str, b: str) -> int:
    """Linear-space Levenshtein distance between two bounded strings."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def compute_char_error_rate(expected: str, actual: str) -> float:
    """Compute bounded line-aligned character error rate against expected post-processed text."""
    exp_lines = expected.splitlines()
    act_lines = actual.splitlines()
    total_chars = max(1, sum(len(ln) for ln in exp_lines))
    if len(exp_lines) == len(act_lines):
        edits = sum(
            _levenshtein_bounded(e, a) for e, a in zip(exp_lines, act_lines, strict=True)
        )
    else:
        edits = _levenshtein_bounded(expected[:4000], actual[:4000])
    return round(edits / total_chars, 6)


def evaluate_golden_corpus(golden_dir: Path = DEFAULT_GOLDEN_DIR) -> dict[str, Any]:
    """Run `postprocess_markdown` across all golden fixtures and aggregate regression metrics."""
    case_dirs = sorted(p for p in golden_dir.iterdir() if p.is_dir())
    if not case_dirs:
        raise FileNotFoundError(f"No golden corpus cases found under '{golden_dir}'.")

    cases_report: list[dict[str, Any]] = []
    protected_total = 0
    protected_preserved = 0
    exact_matches = 0
    max_cer = 0.0

    for cdir in case_dirs:
        raw_md = (cdir / "raw.md").read_text(encoding="utf-8")
        expected_clean = (cdir / "expected_clean.md").read_text(encoding="utf-8")
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        candidates = set(meta.get("header_footer_candidates", []))
        pp_cfg = PostprocessConfig(**meta.get("config", {}))

        actual_clean, metrics = postprocess_markdown(
            raw_md,
            config=pp_cfg,
            header_footer_candidates=candidates,
        )
        cer = compute_char_error_rate(expected_clean, actual_clean)
        max_cer = max(max_cer, cer)
        exact = actual_clean == expected_clean
        if exact:
            exact_matches += 1

        fragments = [str(f) for f in meta.get("protected_fragments", [])]
        preserved_here = sum(1 for frag in fragments if frag in actual_clean)
        protected_total += len(fragments)
        protected_preserved += preserved_here

        cases_report.append(
            {
                "case": cdir.name,
                "exact_match": exact,
                "cer": cer,
                "protected_preserved": preserved_here,
                "protected_total": len(fragments),
                "merged_tables": metrics["merged_tables"],
                "merged_paragraphs": metrics["merged_paragraphs"],
                "removed_header_footer_count": metrics["removed_header_footer_count"],
            }
        )

    prot_rate = (protected_preserved / protected_total) if protected_total > 0 else 1.0
    return {
        "rules_version": POSTPROCESS_RULES_VERSION,
        "total_cases": len(cases_report),
        "exact_matches": exact_matches,
        "max_cer": max_cer,
        "protected_block_preservation_rate": round(prot_rate, 6),
        "cases": cases_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 post-processing golden corpus")
    parser.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR)
    parser.add_argument("--check", action="store_true", help="Fail non-zero on any regression")
    parser.add_argument("--max-cer", type=float, default=0.01)
    args = parser.parse_args(argv)

    report = evaluate_golden_corpus(args.golden_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.check:
        if (
            report["protected_block_preservation_rate"] < 1.0
            or report["max_cer"] > args.max_cer
            or report["exact_matches"] != report["total_cases"]
        ):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
