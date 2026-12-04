"""Tests for Phase 3 synthetic golden-corpus regression and SPDX license audit gates."""

from __future__ import annotations

from scripts.audit_licenses import (
    audit_installed_licenses,
    audit_metadata_record,
    is_spdx_expression_allowed,
)
from scripts.eval_golden_corpus import evaluate_golden_corpus
from scripts.eval_golden_corpus import main as eval_main


def test_golden_corpus_exact_preservation_and_zero_cer() -> None:
    report = evaluate_golden_corpus()
    assert report["total_cases"] == 5
    assert report["exact_matches"] == 5
    assert report["max_cer"] == 0.0
    assert report["protected_block_preservation_rate"] == 1.0
    assert eval_main(["--check"]) == 0


def test_license_audit_gate_passes_venv_and_blocks_copyleft_bypasses() -> None:
    report = audit_installed_licenses()
    assert report["violation_count"] == 0
    assert is_spdx_expression_allowed("(Apache-2.0 OR BSD-3-Clause) AND MIT") is True
    assert is_spdx_expression_allowed("AGPL-3.0-only") is False
    assert is_spdx_expression_allowed("GPL-3.0-or-later") is False
    # Anti-bypass regressions:
    assert is_spdx_expression_allowed("MIT AND LGPL-3.0") is False
    assert is_spdx_expression_allowed("Apache-2.0 AND SSPL-1.0") is False
    assert is_spdx_expression_allowed("MIT OR") is False

    # Multi-line License header smuggling AGPL on line 2 MUST fail
    multi = audit_metadata_record(
        "evil-multi",
        "1.0",
        {"License": "MIT License\nGNU Affero General Public License v3"},
    )
    assert multi["allowed"] is False

    # Multi-classifier package with AGPL alongside MIT MUST fail
    dual_cls = audit_metadata_record(
        "evil-cls",
        "1.0",
        {
            "Classifiers": [
                "License :: OSI Approved :: MIT License",
                "License :: OSI Approved :: GNU Affero General Public License v3 (AGPLv3)",
            ]
        },
    )
    assert dual_cls["allowed"] is False
