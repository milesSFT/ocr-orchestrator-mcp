"""Optional OAuth 2.1 Resource Server verification (RFC 9728 + HS256 JWT + Introspection)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from ocr_orchestrator.config import OAuth2Config


def _b64url_decode(segment: str) -> bytes:
    padded = segment + "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _extract_scopes(claims: dict[str, Any]) -> set[str]:
    scopes: set[str] = set()
    raw_scope = claims.get("scope")
    if isinstance(raw_scope, str):
        scopes.update(tok for tok in raw_scope.split() if tok)
    raw_scp = claims.get("scp")
    if isinstance(raw_scp, list):
        scopes.update(str(s) for s in raw_scp if s)
    elif isinstance(raw_scp, str):
        scopes.update(tok for tok in raw_scp.split() if tok)
    return scopes


def _aud_matches(aud_claim: Any, expected: str | None) -> bool:
    if not expected:
        return True
    if isinstance(aud_claim, str):
        return aud_claim == expected
    if isinstance(aud_claim, list):
        return expected in [str(x) for x in aud_claim]
    return False


def _parse_finite_timestamp(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        val = float(raw)
    except (OverflowError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _token_cache_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class OAuth2TokenVerifier:
    """Validate Bearer JWTs (HS256) or RFC 7662 introspection tokens into stable `oauth:<sub>`."""

    def __init__(
        self,
        config: OAuth2Config,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._cfg = config
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._cache: dict[str, tuple[str, float]] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(10.0),
                trust_env=False,
                follow_redirects=False,
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def resource_metadata_url(self, *, request_scheme: str, host_header: str) -> str:
        """Build the RFC 9728 protected-resource metadata URL matching external scheme."""
        if self._cfg.resource_url:
            parsed = urlparse(self._cfg.resource_url.strip())
            if parsed.scheme and parsed.netloc:
                return f"{parsed.scheme}://{parsed.netloc}/.well-known/oauth-protected-resource"
        scheme = request_scheme if request_scheme in ("http", "https") else "http"
        return f"{scheme}://{host_header}/.well-known/oauth-protected-resource"

    def protected_resource_metadata(self, default_resource: str) -> dict[str, Any]:
        """Build RFC 9728 OAuth 2.0 Protected Resource Metadata payload."""
        auth_servers = [self._cfg.issuer] if self._cfg.issuer else []
        return {
            "resource": self._cfg.resource_url or default_resource,
            "authorization_servers": auth_servers,
            "scopes_supported": list(self._cfg.required_scopes),
            "bearer_methods_supported": ["header"],
        }

    def _validate_claims(self, claims: dict[str, Any], *, require_exp: bool = True) -> str | None:
        now = time.time()
        raw_exp = claims.get("exp")
        if raw_exp is not None:
            exp_val = _parse_finite_timestamp(raw_exp)
            if exp_val is None or exp_val <= now:
                return None
        elif require_exp:
            return None

        raw_nbf = claims.get("nbf")
        if raw_nbf is not None:
            nbf_val = _parse_finite_timestamp(raw_nbf)
            if nbf_val is None or nbf_val > now + 5.0:
                return None

        if self._cfg.issuer and claims.get("iss") != self._cfg.issuer:
            return None
        if not _aud_matches(claims.get("aud"), self._cfg.audience):
            return None

        required = set(self._cfg.required_scopes)
        if required and not required.issubset(_extract_scopes(claims)):
            return None

        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            return None
        return f"oauth:{sub.strip()}"

    def _verify_hs256_jwt(self, token: str) -> str | None:
        secret = os.environ.get(self._cfg.hmac_secret_env or "", "").strip()
        if not secret:
            return None
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        try:
            header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
            claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
            sig_bytes = _b64url_decode(sig_b64)
        except Exception:
            return None
        if not isinstance(header, dict) or header.get("alg") != "HS256":
            return None
        if not isinstance(claims, dict):
            return None

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        if not hmac.compare_digest(sig_bytes, expected_sig):
            return None
        return self._validate_claims(claims, require_exp=True)

    def _cache_put(self, cache_key: str, principal: str, expires_at: float) -> None:
        now = time.monotonic()
        max_entries = self._cfg.introspection_cache_max_entries
        if len(self._cache) >= max_entries:
            expired = [k for k, (_, exp_ts) in self._cache.items() if now >= exp_ts]
            for k in expired:
                self._cache.pop(k, None)
        while len(self._cache) >= max_entries and self._cache:
            oldest_key = next(iter(self._cache))
            self._cache.pop(oldest_key, None)
        self._cache[cache_key] = (principal, expires_at)

    async def _verify_introspection(self, token: str) -> str | None:
        if not self._cfg.introspection_url:
            return None
        now = time.monotonic()
        cache_key = _token_cache_key(token)
        cached = self._cache.get(cache_key)
        if cached is not None:
            if now < cached[1]:
                return cached[0]
            self._cache.pop(cache_key, None)

        form: dict[str, str] = {"token": token}
        if self._cfg.introspection_client_id:
            form["client_id"] = self._cfg.introspection_client_id
        if self._cfg.introspection_client_secret_env:
            csec = os.environ.get(self._cfg.introspection_client_secret_env, "").strip()
            if csec:
                form["client_secret"] = csec

        try:
            resp = await self._get_client().post(self._cfg.introspection_url, data=form)
        except httpx.HTTPError:
            return None

        if resp.status_code != 200:
            return None
        try:
            claims = resp.json()
        except ValueError:
            return None
        if not isinstance(claims, dict) or claims.get("active") is not True:
            return None

        principal = self._validate_claims(claims, require_exp=False)
        if principal is None:
            return None
        exp_val = _parse_finite_timestamp(claims.get("exp"))
        ttl = (
            min(self._cfg.introspection_cache_ttl_s, max(0.0, exp_val - time.time()))
            if exp_val is not None
            else self._cfg.introspection_cache_ttl_s
        )
        if ttl > 0:
            self._cache_put(cache_key, principal, time.monotonic() + ttl)
        return principal

    async def verify(self, token: str) -> str | None:
        """Verify an OAuth 2.1 Bearer token and return a stable caller `auth_scope`."""
        if self._cfg.hmac_secret_env:
            principal = self._verify_hs256_jwt(token)
            if principal is not None:
                return principal
        if self._cfg.introspection_url:
            return await self._verify_introspection(token)
        return None
