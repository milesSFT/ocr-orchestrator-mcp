"""Configuration loading and path/cloud security policy enforcement."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class PathAccessDeniedError(PermissionError):
    """Raised when a caller supplies an out-of-root or unsafe file path."""


class ServerConfig(BaseModel):
    """Streamable HTTP MCP server listener and auth settings."""

    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    mcp_path: str = "/mcp"
    bearer_token_env: str = "OCR_ORCHESTRATOR_TOKEN"
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1", "http://localhost"]
    )


class SecurityConfig(BaseModel):
    """Controlled import roots and non-overridable cloud egress policy."""

    allowed_import_roots: list[Path] = Field(default_factory=list)
    cloud_denied_roots: list[Path] = Field(default_factory=list)
    allow_cloud_default: bool = False
    allow_job_cloud_override: bool = False


class StorageConfig(BaseModel):
    """Local filesystem paths for SQLite state, staging, and immutable artifacts."""

    db_path: Path = Path("./data/orchestrator.db")
    artifact_root: Path = Path("./artifacts")
    staging_root: Path = Path("./staging")


class RetryConfig(BaseModel):
    """Single-layer retry policy with bounded exponential backoff."""

    max_attempts: int = Field(default=3, ge=1, le=10)
    base_backoff_s: float = Field(default=2.0, gt=0)
    max_backoff_s: float = Field(default=30.0, gt=0)


class ProviderConfig(BaseModel):
    """Configuration for an external black-box OCR backend."""

    kind: str
    enabled: bool = True
    base_url: str | None = None
    concurrency_slots: int = Field(default=2, ge=1)
    deadline_s: float = Field(default=600.0, gt=0)
    image_digest: str | None = None
    username: str | None = None
    password_env: str | None = None
    api_key_env: str | None = None
    trust_env: bool = False
    default_backend: str = "pipeline"
    default_method: str = "auto"
    poll_interval_s: float = Field(default=2.0, gt=0)


class OrchestratorConfig(BaseModel):
    """Top-level configuration schema for the OCR orchestrator control plane."""

    server: ServerConfig = Field(default_factory=ServerConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


def _resolve_root(root: Path, base_dir: Path | None) -> Path:
    candidate = root if root.is_absolute() or base_dir is None else base_dir / root
    return candidate.resolve(strict=False)


def load_config(path: Path) -> OrchestratorConfig:
    """Load and validate an orchestrator YAML config file."""
    raw_text = path.read_text(encoding="utf-8")
    raw_data = yaml.safe_load(raw_text) or {}
    cfg = OrchestratorConfig.model_validate(raw_data)
    base_dir = path.resolve().parent

    cfg.security.allowed_import_roots = [
        _resolve_root(p, base_dir) for p in cfg.security.allowed_import_roots
    ]
    cfg.security.cloud_denied_roots = [
        _resolve_root(p, base_dir) for p in cfg.security.cloud_denied_roots
    ]
    cfg.storage.db_path = _resolve_root(cfg.storage.db_path, base_dir)
    cfg.storage.artifact_root = _resolve_root(cfg.storage.artifact_root, base_dir)
    cfg.storage.staging_root = _resolve_root(cfg.storage.staging_root, base_dir)
    return cfg


def resolve_allowed_input_path(raw_path: str, security: SecurityConfig) -> Path:
    """Resolve symlinks and verify `raw_path` resides inside an allowed import root."""
    if not raw_path or "\x00" in raw_path:
        raise PathAccessDeniedError("Input path is empty or contains null bytes.")
    if not security.allowed_import_roots:
        raise PathAccessDeniedError("No allowed_import_roots configured on server.")

    try:
        resolved = Path(raw_path).resolve(strict=True)
    except OSError as exc:
        raise PathAccessDeniedError(f"Input path cannot be resolved: {raw_path}") from exc

    if not resolved.is_file():
        raise PathAccessDeniedError(f"Input path must be an existing regular file: {resolved}")

    for root in security.allowed_import_roots:
        resolved_root = root.resolve(strict=False)
        if resolved.is_relative_to(resolved_root):
            return resolved

    raise PathAccessDeniedError(
        f"Path '{resolved}' is outside server allowed_import_roots."
    )


def is_cloud_allowed(
    resolved_path: Path,
    requested_allow_cloud: bool,
    security: SecurityConfig,
) -> bool:
    """Evaluate non-overridable server cloud egress policy for a resolved file path."""
    canonical = resolved_path.resolve(strict=False)
    for denied in security.cloud_denied_roots:
        if canonical.is_relative_to(denied.resolve(strict=False)):
            return False

    if security.allow_cloud_default:
        return True
    if security.allow_job_cloud_override and requested_allow_cloud:
        return True
    return False
