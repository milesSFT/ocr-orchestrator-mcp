"""Unit tests for config loading, handle-bound import verification, and cloud egress policy."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from ocr_orchestrator.config import (
    OrchestratorConfig,
    PathAccessDeniedError,
    SecurityConfig,
    ServerConfig,
    StorageConfig,
    is_cloud_allowed,
    load_config,
    open_allowed_input_file,
    resolve_allowed_input_path,
)


def test_load_example_config() -> None:
    cfg = load_config(Path("providers.example.yaml"))
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 8765
    assert cfg.security.allow_cloud_default is False
    assert cfg.security.allow_job_cloud_override is False
    assert cfg.providers["mineru_tianshu"].egress_class == "local"
    assert cfg.providers["mineru_tianshu"].concurrency_slots == 2


def test_config_rejects_reserved_mcp_path_and_storage_import_overlap(tmp_path: Path) -> None:
    imports = tmp_path / "imports"
    imports.mkdir()

    with pytest.raises(ValidationError, match="reserved routes"):
        OrchestratorConfig(
            server=ServerConfig(mcp_path="/healthz"),
            security=SecurityConfig(allowed_import_roots=[imports]),
            storage=StorageConfig(
                db_path=tmp_path / "data" / "orchestrator.db",
                artifact_root=tmp_path / "artifacts",
                staging_root=tmp_path / "staging",
            ),
        )

    with pytest.raises(ValidationError, match="overlaps"):
        OrchestratorConfig(
            security=SecurityConfig(allowed_import_roots=[imports]),
            storage=StorageConfig(
                db_path=imports / "orchestrator.db",
                artifact_root=tmp_path / "artifacts",
                staging_root=tmp_path / "staging",
            ),
        )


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

    resolved, fh = open_allowed_input_file(str(ok_file), security)
    fh.close()
    assert resolved == ok_file.resolve()

    traversal = str(import_root / ".." / "secrets" / "id_ed25519")
    with pytest.raises(PathAccessDeniedError):
        resolve_allowed_input_path(traversal, security)

    with pytest.raises(PathAccessDeniedError):
        resolve_allowed_input_path(str(outside_file), security)

    with pytest.raises(PathAccessDeniedError):
        resolve_allowed_input_path(str(import_root / "bad\x00.pdf"), security)


def test_open_allowed_input_file_enforces_size_limit(tmp_path: Path) -> None:
    import_root = tmp_path / "imports"
    import_root.mkdir()
    big_file = import_root / "big.pdf"
    big_file.write_bytes(b"0" * 2048)

    security = SecurityConfig(allowed_import_roots=[import_root], max_file_bytes=1024)
    with pytest.raises(PathAccessDeniedError, match="exceeds limit"):
        open_allowed_input_file(str(big_file), security)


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


def test_cloud_egress_policy_cannot_be_bypassed_and_explicit_false_wins(tmp_path: Path) -> None:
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

    default_cloud_sec = SecurityConfig(
        allowed_import_roots=[import_root],
        cloud_denied_roots=[denied_root],
        allow_cloud_default=True,
        allow_job_cloud_override=False,
    )
    assert is_cloud_allowed(normal_file, requested_allow_cloud=None, security=default_cloud_sec)
    # Explicit caller allow_cloud=False overrides server allow_cloud_default=True
    assert (
        is_cloud_allowed(normal_file, requested_allow_cloud=False, security=default_cloud_sec)
        is False
    )
    assert (
        is_cloud_allowed(secret_file, requested_allow_cloud=True, security=default_cloud_sec)
        is False
    )


def test_windows_handle_check_refuses_fallback_when_final_path_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows-specific GetFinalPathNameByHandleW fallback check")

    import_root = tmp_path / "imports"
    import_root.mkdir()
    doc = import_root / "doc.pdf"
    doc.write_bytes(b"%PDF-1.4")
    security = SecurityConfig(allowed_import_roots=[import_root])

    monkeypatch.setattr("ocr_orchestrator.config._final_path_from_handle_windows", lambda _fd: None)
    with pytest.raises(PathAccessDeniedError, match="final OS handle identity"):
        open_allowed_input_file(str(doc), security)
