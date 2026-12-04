"""API-key authentication with roles, per-key token-bucket rate limiting, and security headers.

* Keys come from VOICEGUARD_API_KEYS="key1:ingest,key2:reviewer". Only SHA-256 digests are kept in
  memory and compared with hmac.compare_digest (constant time).
* With no keys configured, random keys are generated at start-up and printed ONCE to stderr.
  There are no hard-coded default credentials.
* Roles: ingest (POST audits), reviewer (read results, dashboard), admin (both).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sys
import threading
import time
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

ROLE_GRANTS = {"ingest": {"ingest"}, "reviewer": {"reviewer"}, "admin": {"ingest", "reviewer"}}

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


@dataclass(frozen=True)
class Principal:
    key_id: str  # first 8 hex chars of the digest, safe to log
    role: str


class KeyRing:
    def __init__(self, spec: str | None) -> None:
        self._keys: list[tuple[bytes, str]] = []
        if not spec:
            spec = self._generate()
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            key, _, role = item.rpartition(":")
            if role not in ROLE_GRANTS or len(key) < 16:
                raise ValueError("VOICEGUARD_API_KEYS entries must look like '<key of >=16 chars>:<ingest|reviewer|admin>'")
            self._keys.append((_digest(key), role))

    @staticmethod
    def _generate() -> str:
        ingest, reviewer = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        print(f"[voiceguard] no VOICEGUARD_API_KEYS set; generated one-time keys:\n"
              f"  ingest   : {ingest}\n  reviewer : {reviewer}", file=sys.stderr, flush=True)
        return f"{ingest}:ingest,{reviewer}:reviewer"

    def lookup(self, key: str | None) -> Principal | None:
        if not key:
            return None
        d = _digest(key)
        match = None
        for digest, role in self._keys:  # scan everything (constant time with respect to which key matched)
            if hmac.compare_digest(digest, d):
                match = role
        return Principal(d.hex()[:8], match) if match else None


class TokenBucket:
    """Per-principal token bucket. In-process; with several replicas this moves to Redis (SUBMISSION.md section 7)."""

    def __init__(self, rate_per_s: float, burst: int) -> None:
        self.rate, self.burst = rate_per_s, burst
        self._state: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._state.get(key, (float(self.burst), now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens < 1:
                self._state[key] = (tokens, now)
                return False
            self._state[key] = (tokens - 1, now)
            return True


def require(role: str):
    def dep(request: Request, key: str | None = Depends(_api_key_header)) -> Principal:
        ring: KeyRing = request.app.state.keyring
        principal = ring.lookup(key)
        if principal is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid API key")
        if role not in ROLE_GRANTS[principal.role]:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"role '{principal.role}' cannot perform '{role}' actions")
        if not request.app.state.limiter.allow(principal.key_id):
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded", headers={"Retry-After": "1"})
        return principal

    return dep


SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                               "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def keyring_from_env() -> KeyRing:
    return KeyRing(os.environ.get("VOICEGUARD_API_KEYS"))
