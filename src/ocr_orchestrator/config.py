"""Configuration loading, handle-bound import verification, and cloud egress policy."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import BinaryIO, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field, model_validator

FILE_ATTRIBUTE_REPARSE_POINT = 0x400


class PathAccessDeniedError(PermissionError):
    """Raised when a caller supplies an out-of-root, unsafe, or oversized file path."""


class OAuth2Config(BaseModel):
    """Optional OAuth 2.1 Resource Server (RFC 9728 + HS256/Introspection) settings."""

    enabled: bool = False
    issuer: str | None = None
    audience: str | None = None
    resource_url: str | None = None
    required_scopes: list[str] = Field(default_factory=lambda: ["ocr:use"])
    hmac_secret_env: str | None = None
    introspection_url: str | None = None
    introspection_client_id: str | None = None
    introspection_client_secret_env: str | None = None
    introspection_cache_ttl_s: float = Field(default=30.0, ge=0.0)
    introspection_cache_max_entries: int = Field(default=1024, ge=1)

    @model_validator(mode="after")
    def _validate_oauth2_settings(self) -> OAuth2Config:
        if self.introspection_url:
            parsed = urlparse(self.introspection_url.strip())
            host = (parsed.hostname or "").lower()
            if parsed.scheme.lower() not in ("http", "https") or not host:
                raise ValueError("oauth2.introspection_url must be a valid http(s) URL.")
            if host not in {"127.0.0.1", "localhost", "::1"} and parsed.scheme.lower() != "https":
                raise ValueError("Non-loopback oauth2.introspection_url must use https://.")
        if self.enabled and not (self.hmac_secret_env or self.introspection_url):
            raise ValueError(
                "server.oauth2.enabled=True requires hmac_secret_env or introspection_url."
            )
        return self


class ServerConfig(BaseModel):
    """Stateless Streamable HTTP MCP server listener and auth settings."""

    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)
    mcp_path: str = "/mcp"
    bearer_token_env: str = "OCR_ORCHESTRATOR_TOKEN"
    auth_principal_id: str = "default-bearer"
    auth_tokens: dict[str, str] = Field(default_factory=dict)
    oauth2: OAuth2Config = Field(default_factory=OAuth2Config)
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost"])
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8765", "http://localhost:8765"]
    )
    max_request_body_bytes: int = Field(default=1_048_576, ge=1024)


class SecurityConfig(BaseModel):
    """Controlled import roots, resource limits, and non-overridable cloud egress policy."""

    allowed_import_roots: list[Path] = Field(default_factory=list)
    cloud_denied_roots: list[Path] = Field(default_factory=list)
    allow_cloud_default: bool = False
    allow_job_cloud_override: bool = False
    max_file_bytes: int = Field(default=512 * 1024 * 1024, ge=1024)
    max_pages_per_job: int = Field(default=2000, ge=1)
    max_chunks_per_job: int = Field(default=200, ge=1)
    max_chunk_pages: int = Field(default=200, ge=1)
    max_active_jobs_per_scope: int = Field(default=16, ge=1)
    reject_reparse_points: bool = True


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


class BudgetConfig(BaseModel):
    """Hard daily and per-job limits guarding cloud failover spend."""

    daily_cloud_page_limit: int = Field(default=500, ge=0)
    daily_cloud_cost_usd_limit: float = Field(default=5.0, ge=0.0)
    per_job_cloud_page_limit: int = Field(default=200, ge=0)
    per_job_cloud_cost_usd_limit: float = Field(default=2.0, ge=0.0)


class PostprocessConfig(BaseModel):
    """Deterministic versioned Chinese Markdown post-processing rules."""

    enabled: bool = True
    normalize_whitespace: bool = True
    strip_repeated_headers_footers: bool = True
    min_header_footer_repeats: int = Field(default=3, ge=2)
    merge_broken_zh_paragraphs: bool = True
    merge_split_tables: bool = True


class QaRenderConfig(BaseModel):
    """Bounds guarding on-demand snapshot PNG visual QA rendering."""

    default_dpi: int = Field(default=200, ge=72, le=300)
    max_pages_per_call: int = Field(default=5, ge=1, le=20)
    max_image_pixels: int = Field(default=25_000_000, ge=100_000)
    max_png_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_cached_qa_pages: int = Field(default=50, ge=1)


class ProviderConfig(BaseModel):
    """Configuration for an external black-box OCR backend."""

    kind: str
    enabled: bool = True
    egress_class: Literal["local", "cloud", "unclassified"] = "unclassified"
    base_url: str | None = None
    concurrency_slots: int = Field(default=2, ge=1)
    max_remote_inflight: int | None = Field(default=None, ge=1)
    deadline_s: float = Field(default=600.0, gt=0)
    cost_per_page_usd: float = Field(default=0.0, ge=0.0)
    circuit_failure_threshold: int = Field(default=3, ge=1)
    circuit_cooldown_s: float = Field(default=60.0, gt=0.0)
    image_digest: str | None = None
    username: str | None = None
    password_env: str | None = None
    api_key_env: str | None = None
    trust_env: bool = False
    default_backend: str = "pipeline"
    default_method: str = "auto"
    model_version: str = "pipeline"
    language: str = "ch"
    poll_interval_s: float = Field(default=2.0, gt=0)
    max_image_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    max_total_image_bytes: int = Field(default=100 * 1024 * 1024, ge=1024)
    max_images_per_chunk: int = Field(default=200, ge=1)
    allowed_upload_hosts: list[str] = Field(default_factory=lambda: ["*.aliyuncs.com"])
    allowed_download_hosts: list[str] = Field(
        default_factory=lambda: [
            "cdn-mineru.openxlab.org.cn",
            "*.openxlab.org.cn",
            "*.aliyuncs.com",
        ]
    )
    max_zip_bytes: int = Field(default=200 * 1024 * 1024, ge=1024)
    max_zip_uncompressed_bytes: int = Field(default=300 * 1024 * 1024, ge=1024)
    model: str | None = None
    vlm_render_dpi: int = Field(default=150, ge=72, le=300)
    vlm_max_tokens: int = Field(default=4096, ge=64)
    vlm_page_concurrency: int = Field(default=2, ge=1, le=8)
    vlm_max_image_pixels: int = Field(default=4_000_000, ge=100_000)
    max_vlm_response_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    vlm_prompt: str | None = None
    vlm_image_first: bool = False

    @model_validator(mode="after")
    def _validate_provider_egress(self) -> ProviderConfig:
        if self.kind == "mock" and self.egress_class == "unclassified":
            self.egress_class = "local"
        if self.kind == "mineru_cloud_v4":
            if self.egress_class != "cloud":
                raise ValueError("Provider kind 'mineru_cloud_v4' must set egress_class='cloud'.")
            if self.base_url:
                parsed = urlparse(self.base_url.strip())
                if parsed.scheme.lower() != "https" or not parsed.hostname:
                    raise ValueError(
                        "Provider kind 'mineru_cloud_v4' requires an https:// base_url."
                    )
        if self.kind == "openai_vlm":
            if self.egress_class not in ("local", "cloud"):
                raise ValueError(
                    "Provider kind 'openai_vlm' requires egress_class 'local' or 'cloud'."
                )
            if not self.base_url or not self.base_url.strip():
                raise ValueError("Provider kind 'openai_vlm' requires non-empty base_url.")
            if not self.model or not self.model.strip():
                raise ValueError("Provider kind 'openai_vlm' requires non-empty model.")
            if self.vlm_prompt is not None and not self.vlm_prompt.strip():
                raise ValueError(
                    "Provider kind 'openai_vlm' forbids empty/whitespace-only vlm_prompt."
                )
            parsed = urlparse(self.base_url.strip())
            if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
                raise ValueError("Provider kind 'openai_vlm' requires valid http(s) base_url.")
            if parsed.username is not None or parsed.password is not None:
                raise ValueError("Provider kind 'openai_vlm' forbids embedded URL credentials.")
            if self.egress_class == "cloud":
                if parsed.scheme.lower() != "https":
                    raise ValueError("Cloud 'openai_vlm' requires an https:// base_url.")
                if not self.api_key_env or not self.api_key_env.strip():
                    raise ValueError("Cloud 'openai_vlm' requires api_key_env.")
        return self


class OrchestratorConfig(BaseModel):
    """Top-level configuration schema for the OCR orchestrator control plane."""

    server: ServerConfig = Field(default_factory=ServerConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    qa_render: QaRenderConfig = Field(default_factory=QaRenderConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_runtime_invariants(self) -> OrchestratorConfig:
        """Validate reserved HTTP route conflicts and storage/import isolation."""
        norm_mcp = self.server.mcp_path.rstrip("/") or "/"
        if norm_mcp in ("/", "/healthz", "/.well-known/oauth-protected-resource"):
            raise ValueError(
                f"server.mcp_path '{self.server.mcp_path}' conflicts with reserved routes."
            )
        if self.security.allowed_import_roots:
            resolved_imports = [p.resolve(strict=False) for p in self.security.allowed_import_roots]
            private_dirs = [
                self.storage.db_path.resolve(strict=False).parent,
                self.storage.artifact_root.resolve(strict=False),
                self.storage.staging_root.resolve(strict=False),
            ]
            for priv in private_dirs:
                for imp in resolved_imports:
                    if priv.is_relative_to(imp) or imp.is_relative_to(priv):
                        raise ValueError(
                            f"Private storage '{priv}' overlaps allowed_import_root '{imp}'."
                        )
        return self


def _resolve_root(root: Path, base_dir: Path | None) -> Path:
    candidate = root if root.is_absolute() or base_dir is None else base_dir / root
    return candidate.resolve(strict=False)


def load_config(path: Path) -> OrchestratorConfig:
    """Load and validate an orchestrator YAML config file."""
    raw_text = path.read_text(encoding="utf-8")
    raw_data = yaml.safe_load(raw_text) or {}
    cfg = OrchestratorConfig.model_validate(raw_data)
    base_dir = path.resolve().parent

    resolved_imports = [_resolve_root(p, base_dir) for p in cfg.security.allowed_import_roots]
    resolved_denied = [_resolve_root(p, base_dir) for p in cfg.security.cloud_denied_roots]
    resolved_db = _resolve_root(cfg.storage.db_path, base_dir)
    resolved_art = _resolve_root(cfg.storage.artifact_root, base_dir)
    resolved_stg = _resolve_root(cfg.storage.staging_root, base_dir)

    return OrchestratorConfig.model_validate(
        {
            **cfg.model_dump(),
            "security": {
                **cfg.security.model_dump(),
                "allowed_import_roots": resolved_imports,
                "cloud_denied_roots": resolved_denied,
            },
            "storage": {
                "db_path": resolved_db,
                "artifact_root": resolved_art,
                "staging_root": resolved_stg,
            },
        }
    )


def _strip_windows_extended_prefix(raw: str) -> str:
    if raw.startswith("\\\\?\\UNC\\"):
        return "\\\\" + raw[8:]
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


def _final_path_from_handle_windows(fd: int) -> Path | None:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    handle = msvcrt.get_osfhandle(fd)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_final = kernel32.GetFinalPathNameByHandleW
    get_final.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    get_final.restype = wintypes.DWORD

    buf = ctypes.create_unicode_buffer(32768)
    length = get_final(wintypes.HANDLE(handle), buf, len(buf), 0)
    if length == 0 or length >= len(buf):
        return None
    return Path(_strip_windows_extended_prefix(buf.value)).resolve(strict=False)


def _is_reparse_point_windows(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise PathAccessDeniedError(f"Input path cannot be inspected: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)


def _path_in_allowed_roots(candidate: Path, allowed_roots: list[Path]) -> bool:
    resolved_candidate = candidate.resolve(strict=False)
    return any(
        resolved_candidate.is_relative_to(root.resolve(strict=False)) for root in allowed_roots
    )


def _open_windows_allowed_file(candidate: Path, security: SecurityConfig) -> tuple[Path, BinaryIO]:
    if security.reject_reparse_points and _is_reparse_point_windows(candidate):
        raise PathAccessDeniedError(f"Reparse point / symlink rejected at input path: {candidate}")
    try:
        fh = candidate.open("rb")
    except OSError as exc:
        raise PathAccessDeniedError(f"Input path cannot be opened: {candidate}") from exc

    try:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise PathAccessDeniedError(f"Input path is not a regular file: {candidate}")
        if st.st_size > security.max_file_bytes:
            raise PathAccessDeniedError(
                f"Input file size {st.st_size} exceeds limit {security.max_file_bytes} bytes."
            )
        final_path = _final_path_from_handle_windows(fh.fileno())
        if final_path is None:
            raise PathAccessDeniedError(
                f"Unable to verify final OS handle identity for '{candidate}'."
            )
        if not _path_in_allowed_roots(final_path, security.allowed_import_roots):
            raise PathAccessDeniedError(
                f"Path '{final_path}' is outside server allowed_import_roots."
            )
        return final_path, fh
    except Exception:
        fh.close()
        raise


def _open_posix_dirfd_chain(
    root: Path, rel_parts: tuple[str, ...], security: SecurityConfig
) -> tuple[Path, BinaryIO]:
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    if security.reject_reparse_points:
        dir_flags |= getattr(os, "O_NOFOLLOW", 0)
    leaf_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if security.reject_reparse_points:
        leaf_flags |= getattr(os, "O_NOFOLLOW", 0)

    try:
        resolved_root = root.resolve(strict=True)
        cur_fd = os.open(resolved_root, dir_flags)
    except OSError as exc:
        raise PathAccessDeniedError(f"Import root cannot be opened safely: {root}") from exc

    try:
        for seg in rel_parts[:-1]:
            if seg in ("", ".", ".."):
                raise PathAccessDeniedError(f"Unsafe path segment '{seg}'.")
            try:
                next_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                raise PathAccessDeniedError(
                    f"Directory segment rejected or unreadable: {seg}"
                ) from exc
            os.close(cur_fd)
            cur_fd = next_fd
        leaf = rel_parts[-1]
        if leaf in ("", ".", ".."):
            raise PathAccessDeniedError(f"Unsafe leaf segment '{leaf}'.")
        try:
            file_fd = os.open(leaf, leaf_flags, dir_fd=cur_fd)
        except OSError as exc:
            raise PathAccessDeniedError(f"Input file rejected or unreadable: {leaf}") from exc
    finally:
        os.close(cur_fd)

    fh = os.fdopen(file_fd, "rb")
    try:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise PathAccessDeniedError(f"Input path must be a regular file: {leaf}")
        if st.st_size > security.max_file_bytes:
            raise PathAccessDeniedError(
                f"Input file size {st.st_size} exceeds limit {security.max_file_bytes} bytes."
            )
        return resolved_root.joinpath(*rel_parts), fh
    except Exception:
        fh.close()
        raise


def _open_posix_allowed_file(raw_path: str, security: SecurityConfig) -> tuple[Path, BinaryIO]:
    norm_input = Path(os.path.abspath(raw_path))
    for root in security.allowed_import_roots:
        resolved_root = root.resolve(strict=False)
        if not norm_input.is_relative_to(resolved_root):
            continue
        rel_parts = norm_input.relative_to(resolved_root).parts
        if not rel_parts:
            continue
        return _open_posix_dirfd_chain(resolved_root, rel_parts, security)

    raise PathAccessDeniedError(f"Path '{raw_path}' is outside server allowed_import_roots.")


def open_allowed_input_file(raw_path: str, security: SecurityConfig) -> tuple[Path, BinaryIO]:
    """Open an input file safely, binding root containment directly to the open OS handle."""
    if not raw_path or "\x00" in raw_path:
        raise PathAccessDeniedError("Input path is empty or contains null bytes.")
    if not security.allowed_import_roots:
        raise PathAccessDeniedError("No allowed_import_roots configured on server.")

    if sys.platform == "win32":
        return _open_windows_allowed_file(Path(raw_path), security)
    return _open_posix_allowed_file(raw_path, security)


def resolve_allowed_input_path(raw_path: str, security: SecurityConfig) -> Path:
    """Validate and resolve an allowed regular file inside `allowed_import_roots`."""
    resolved, fh = open_allowed_input_file(raw_path, security)
    fh.close()
    return resolved


def is_cloud_allowed(
    resolved_path: Path,
    requested_allow_cloud: bool | None,
    security: SecurityConfig,
) -> bool:
    """Evaluate non-overridable server cloud egress policy for a resolved file path."""
    canonical = resolved_path.resolve(strict=False)
    for denied in security.cloud_denied_roots:
        if canonical.is_relative_to(denied.resolve(strict=False)):
            return False

    if requested_allow_cloud is False:
        return False
    if requested_allow_cloud is True:
        return bool(security.allow_cloud_default or security.allow_job_cloud_override)
    return bool(security.allow_cloud_default)
