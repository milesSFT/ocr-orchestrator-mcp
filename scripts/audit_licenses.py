#!/usr/bin/env python3
"""SPDX-aware dependency license compliance audit gate for Phase 3."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import re
from typing import Any

PERMISSIVE_ALLOWLIST = frozenset(
    {
        "mit",
        "mit license",
        "mit-0",
        "mit-cmu",
        "hpnd",
        "historical permission notice and disclaimer (hpnd)",
        "bsd",
        "bsd license",
        "bsd-2-clause",
        "bsd-3-clause",
        "apache-2.0",
        "apache 2.0",
        "apache license 2.0",
        "apache license, version 2.0",
        "apache software license",
        "isc",
        "psf",
        "psf-2.0",
        "python software foundation license",
        "mpl-2.0",
        "mozilla public license 2.0 (mpl 2.0)",
        "0bsd",
        "unlicense",
        "cc0-1.0",
        "python-2.0",
        "zlib",
        "artistic-2.0",
        # PDFium bundled permissive third-party notices (reviewed in pypdfium2 4.30)
        "licenseref-pdfiumthirdparty",
    }
)

FORBIDDEN_TOKENS = (
    "agpl",
    "affero",
    "gpl",
    "lgpl",
    "sspl",
    "gnu general public",
    "gnu lesser general public",
    "copyleft",
)
_SPDX_OP_RE = re.compile(r"\b(?:AND|OR)\b", re.IGNORECASE)


def _normalize_token(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip()).lower()


def _contains_forbidden_copyleft(text: str) -> bool:
    norm = _normalize_token(text)
    return any(re.search(rf"\b{re.escape(tok)}", norm) for tok in FORBIDDEN_TOKENS)


def _is_single_token_allowed(token: str) -> bool:
    norm = _normalize_token(token)
    if not norm:
        return False
    if _contains_forbidden_copyleft(norm):
        return False
    return norm in PERMISSIVE_ALLOWLIST


def _tokenize_spdx(expr: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        if expr[i].isspace():
            i += 1
        elif expr[i] in ("(", ")"):
            tokens.append(expr[i])
            i += 1
        else:
            j = i
            while j < n and not expr[j].isspace() and expr[j] not in ("(", ")"):
                j += 1
            tokens.append(expr[i:j])
            i = j
    return tokens


def _parse_spdx_or(tokens: list[str], pos: int) -> tuple[bool, int]:
    left, pos = _parse_spdx_and(tokens, pos)
    while pos < len(tokens) and tokens[pos].upper() == "OR":
        if pos + 1 >= len(tokens):
            return False, len(tokens) + 1
        right, pos = _parse_spdx_and(tokens, pos + 1)
        left = left or right
    return left, pos


def _parse_spdx_and(tokens: list[str], pos: int) -> tuple[bool, int]:
    left, pos = _parse_spdx_atom(tokens, pos)
    while pos < len(tokens) and tokens[pos].upper() == "AND":
        if pos + 1 >= len(tokens):
            return False, len(tokens) + 1
        right, pos = _parse_spdx_atom(tokens, pos + 1)
        left = left and right
    return left, pos


def _parse_spdx_atom(tokens: list[str], pos: int) -> tuple[bool, int]:
    if pos >= len(tokens):
        return False, pos + 1
    if tokens[pos] == "(":
        val, next_pos = _parse_spdx_or(tokens, pos + 1)
        if next_pos < len(tokens) and tokens[next_pos] == ")":
            return val, next_pos + 1
        return False, len(tokens) + 1
    parts: list[str] = []
    while (
        pos < len(tokens)
        and tokens[pos] not in ("(", ")")
        and tokens[pos].upper() not in ("AND", "OR")
    ):
        parts.append(tokens[pos])
        pos += 1
    if not parts:
        return False, len(tokens) + 1
    return _is_single_token_allowed(" ".join(parts)), pos


def is_classifier_allowed(classifier: str) -> bool:
    """Validate a single PyPI License classifier against exact allowlist and copyleft blocklist."""
    return _is_single_token_allowed(classifier)


def is_spdx_expression_allowed(expr: str) -> bool:
    """Evaluate SPDX boolean `OR` / `AND` / `(...)` license expressions safely."""
    cleaned = expr.strip()
    if not cleaned or cleaned.upper() == "UNKNOWN" or "\n" in cleaned or "\r" in cleaned:
        return False
    if "(" not in cleaned and ")" not in cleaned and not _SPDX_OP_RE.search(cleaned):
        return _is_single_token_allowed(cleaned)
    tokens = _tokenize_spdx(cleaned)
    if not tokens:
        return False
    allowed, next_pos = _parse_spdx_or(tokens, 0)
    return bool(allowed and next_pos == len(tokens))


def _get_classifiers(meta: Any) -> list[str]:
    if hasattr(meta, "get_all"):
        raw = meta.get_all("Classifier") or []
    else:
        raw = meta.get("Classifiers") or []
    specific = [
        str(c).split("::")[-1].strip()
        for c in raw
        if str(c).startswith("License ::") and str(c).strip() != "License :: OSI Approved"
    ]
    return specific


def audit_metadata_record(name: str, version: str, meta: Any) -> dict[str, Any]:
    """Audit one package metadata mapping without short-circuiting copyleft hazards."""
    expr = str(meta.get("License-Expression") or "").strip()
    classifiers = _get_classifiers(meta)
    lic_raw = str(meta.get("License") or "").strip()
    lic_present = bool(lic_raw) and lic_raw.upper() != "UNKNOWN"

    sources: list[str] = []
    licenses: list[str] = []
    allowed = False

    if expr:
        sources.append("License-Expression")
        licenses.append(expr)
        allowed = is_spdx_expression_allowed(expr)
        if classifiers:
            sources.append("Classifier")
            licenses.extend(classifiers)
            allowed = allowed and all(is_classifier_allowed(c) for c in classifiers)
    elif classifiers:
        sources.append("Classifier")
        licenses.extend(classifiers)
        allowed = all(is_classifier_allowed(c) for c in classifiers)
        if lic_present:
            sources.append("License")
            licenses.append(lic_raw)
            if _contains_forbidden_copyleft(lic_raw) and not is_spdx_expression_allowed(lic_raw):
                allowed = False
    elif lic_present:
        sources.append("License")
        licenses.append(lic_raw)
        allowed = is_spdx_expression_allowed(lic_raw)
    else:
        return {
            "name": name,
            "version": version,
            "source": "Missing",
            "licenses": [],
            "allowed": False,
            "reason": "missing_or_unknown_license",
        }

    return {
        "name": name,
        "version": version,
        "source": "+".join(sources),
        "licenses": licenses,
        "allowed": allowed,
        "reason": None if allowed else "non_permissive_or_unapproved_license",
    }


def audit_installed_licenses() -> dict[str, Any]:
    """Audit all distributions in the active environment and return compliance report."""
    passed: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []

    seen: set[str] = set()
    dists = sorted(
        importlib_metadata.distributions(),
        key=lambda d: (d.metadata["Name"] or "").lower(),
    )
    for dist in dists:
        name = str(dist.metadata["Name"] or "unknown")
        norm_name = name.lower()
        if norm_name in seen:
            continue
        seen.add(norm_name)

        record = audit_metadata_record(name, dist.version, dist.metadata)
        if record.pop("allowed"):
            record.pop("reason", None)
            passed.append(record)
        else:
            violations.append(record)

    return {
        "total_checked": len(passed) + len(violations),
        "passed_count": len(passed),
        "violation_count": len(violations),
        "violations": violations,
    }


def main() -> int:
    report = audit_installed_licenses()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["violation_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
