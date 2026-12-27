"""Lightweight security & quota primitives (auth, rate limiting, turn ID validation)."""

from __future__ import annotations

import hashlib
import re
import secrets
import time
from collections import deque

TURN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
USER_ID_HEADER_RE = re.compile(r"^[A-Za-z0-9_-]{3,48}$")
USER_COOKIE_NAME = "vs_uid"
USER_HEADER_NAME = "x-vanistream-user"
USER_ID_RESPONSE_HEADER = "X-VaniStream-User-ID"


def derive_cookie_user_id(cookie_token: str) -> str:
    """Derive a stable, non-secret public user_id from an opaque HttpOnly cookie token."""
    digest = hashlib.sha256(cookie_token.encode("utf-8")).hexdigest()[:12]
    return f"u_{digest}"


def mint_session_cookie() -> tuple[str, str]:
    """Return (opaque_cookie_token, public_user_id) for a new browser session."""
    token = secrets.token_urlsafe(24)
    return token, derive_cookie_user_id(token)


def resolve_user_identity(
    *,
    cookie_token: str | None,
    header_value: str | None,
) -> tuple[str, str | None]:
    """Resolve (user_id, new_cookie_token_to_set).

    - Explicit valid `X-VaniStream-User` header maps to `h_<id>` (separate namespace so
      callers can never impersonate or cancel a cookie-authenticated `u_*` browser user).
    - Existing valid `vs_uid` cookie maps to `u_<sha256[:12]>` (opaque token never exposed).
    - Missing/invalid identity mints a fresh HttpOnly cookie token.
    """
    raw_header = (header_value or "").strip()
    if raw_header and USER_ID_HEADER_RE.match(raw_header):
        return f"h_{raw_header}", None
    raw_cookie = (cookie_token or "").strip()
    if len(raw_cookie) >= 16 and re.match(r"^[A-Za-z0-9_-]+$", raw_cookie):
        return derive_cookie_user_id(raw_cookie), None
    token, user_id = mint_session_cookie()
    return user_id, token


def verify_bearer_token(expected_token: str | None, authorization_header: str | None) -> bool:
    """Return True if auth is disabled or the Bearer token matches in constant time."""
    if not expected_token:
        return True
    if not authorization_header:
        return False
    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    return secrets.compare_digest(parts[1].strip(), expected_token)


class SlidingWindowRateLimiter:
    """Simple per-client-IP sliding window limiter protecting API quota."""

    def __init__(self, max_requests: int = 60, window_sec: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Return (allowed, retry_after_sec)."""
        if self.max_requests <= 0:
            return True, 0.0
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_sec
        bucket = self._hits.setdefault(key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(1.0, (bucket[0] + self.window_sec) - ts)
            return False, round(retry_after, 1)
        bucket.append(ts)
        # Bound memory on many transient IPs
        if len(self._hits) > 5000:
            empty_keys = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
            for k in empty_keys:
                self._hits.pop(k, None)
        return True, 0.0
