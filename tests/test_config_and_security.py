"""Unit tests for config loading, controlled import roots, and cloud policy."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ocr_orchestrator.config import (
    PathAccessDeniedError,
    SecurityConfig,
    is_cloud_allowed,
    load_config,
    resolve_allowed_input_path,
)


def test_load_example_config() -> None:
    cfg = load_config(Path("providers.example.yaml"))
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 8765
    assert cfg.security.allow_cloud_default is False
    assert cfg.security.allow_job_cloud_override is False
    assert "mineru_tianshu" in cfg.providers
    assert cfg.providers["mineru_tianshu"].concurrency_slots == 2


def test_resolve_allowed_input_path_blocks_traversal_and_outside_files(tmp_path: Path) -> None:
    import_root = tmp_path / "imports"
    secret_dir = tmp_path / "secrets"
    import_root.mkdir()
    secret_dir.mkdir()

    ok_file = import_root / "doc.pdf"
    ok_file.write_bytes(b"%PDF-1.4")
    outside_file = secret_dir / "id_ed25519"
    outside_file.write_text("secret", encoding="utf-8")

    security = SecurityConfig(allowed_import_roots=[import_root])

    resolved = resolve_allowed_input_path(str(ok_file), security)
    assert resolved == ok_file.resolve()

    traversal = str(import_root / ".." / "secrets" / "id_ed25519")
    with pytest.raises(PathAccessDeniedError):
        resolve_allowed_input_path(traversal, security)

    with pytest.raises(PathAccessDeniedError):
        resolve_allowed_input_path(str(outside_file), security)

    with pytest.raises(PathAccessDeniedError):
        resolve_allowed_input_path(str(import_root / "bad\x00.pdf"), security)


def test_resolve_allowed_input_path_blocks_escaping_symlink(tmp_path: Path) -> None:
    import_root = tmp_path / "imports"
    outside_dir = tmp_path / "outside"
    import_root.mkdir()
    outside_dir.mkdir()

    target = outside_dir / "secret.pdf"
    target.write_bytes(b"%PDF-1.4")
    link = import_root / "escape.pdf"

    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges in this environment")

    security = SecurityConfig(allowed_import_roots=[import_root])
    with pytest.raises(PathAccessDeniedError):
        resolve_allowed_input_path(str(link), security)


def test_cloud_egress_policy_cannot_be_bypassed_by_caller(tmp_path: Path) -> None:
    import_root = tmp_path / "imports"
    denied_root = import_root / "confidential"
    import_root.mkdir()
    denied_root.mkdir()

    normal_file = import_root / "public.pdf"
    secret_file = denied_root / "nda.pdf"
    normal_file.write_bytes(b"%PDF")
    secret_file.write_bytes(b"%PDF")

    strict_sec = SecurityConfig(
        allowed_import_roots=[import_root],
        cloud_denied_roots=[denied_root],
        allow_cloud_default=False,
        allow_job_cloud_override=False,
    )
    assert is_cloud_allowed(normal_file, requested_allow_cloud=True, security=strict_sec) is False
    assert is_cloud_allowed(secret_file, requested_allow_cloud=True, security=strict_sec) is False

    permissive_sec = SecurityConfig(
        allowed_import_roots=[import_root],
        cloud_denied_roots=[denied_root],
        allow_cloud_default=False,
        allow_job_cloud_override=True,
    )
    assert (
        is_cloud_allowed(normal_file, requested_allow_cloud=True, security=permissive_sec)
        is True
    )
    assert (
        is_cloud_allowed(secret_file, requested_allow_cloud=True, security=permissive_sec)
        is False
    )
