"""Lightweight security & quota primitives (auth, HMAC sessions, O(1) LRU rate limiting, turn ID validation)."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from collections import OrderedDict, deque

TURN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
USER_ID_HEADER_RE = re.compile(r"^[A-Za-z0-9_-]{3,48}$")
USER_COOKIE_NAME = "vs_uid"
USER_HEADER_NAME = "x-vanistream-user"
USER_ID_RESPONSE_HEADER = "X-VaniStream-User-ID"


def derive_cookie_user_id(cookie_token: str) -> str:
    """Derive a stable, non-secret public user_id from an opaque HttpOnly cookie token."""
    raw = cookie_token.split(".", 1)[0]
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"u_{digest}"


def sign_session_token(nonce: str, secret: str) -> str:
    """Sign a session nonce using HMAC-SHA256 so cookies cannot be forged."""
    sig = hmac.new(secret.encode("utf-8"), nonce.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    return f"{nonce}.{sig}"


def verify_signed_session_token(token: str, secret: str) -> str | None:
    """Verify `<nonce>.<sig>` in constant time and return `nonce`, or None if invalid/tampered."""
    if "." not in token:
        return None
    nonce, sig = token.split(".", 1)
    if len(nonce) < 16 or not re.match(r"^[A-Za-z0-9_-]+$", nonce):
        return None
    if not re.match(r"^[0-9a-f]{24}$", sig):
        return None
    expected = hmac.new(secret.encode("utf-8"), nonce.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    return nonce if hmac.compare_digest(sig, expected) else None


def mint_session_cookie(signing_secret: str | None = None) -> tuple[str, str]:
    """Return (cookie_token, public_user_id) for a new browser session."""
    nonce = secrets.token_urlsafe(24)
    token = sign_session_token(nonce, signing_secret) if signing_secret else nonce
    return token, derive_cookie_user_id(nonce)


def resolve_user_identity(
    *,
    cookie_token: str | None,
    header_value: str | None,
    signing_secret: str | None = None,
    allow_unsigned_header: bool = True,
) -> tuple[str, str | None]:
    """Resolve (user_id, new_cookie_token_to_set).

    - Explicit valid `X-VaniStream-User` header maps to `h_<id>` (separate namespace so
      callers can never impersonate or cancel a cookie-authenticated `u_*` browser user).
      When `allow_unsigned_header=False` (e.g., behind strict auth), unsigned headers are ignored.
    - Existing valid `vs_uid` cookie is HMAC-verified when `signing_secret` is set and maps
      to `u_<sha256[:12]>` (opaque token never exposed).
    - Missing/invalid/tampered identity mints a fresh HttpOnly signed cookie token.
    """
    raw_header = (header_value or "").strip()
    if raw_header and allow_unsigned_header and USER_ID_HEADER_RE.match(raw_header):
        return f"h_{raw_header}", None
    raw_cookie = (cookie_token or "").strip()
    if raw_cookie:
        if signing_secret:
            verified_nonce = verify_signed_session_token(raw_cookie, signing_secret)
            if verified_nonce is not None:
                return derive_cookie_user_id(verified_nonce), None
        elif len(raw_cookie) >= 16 and re.match(r"^[A-Za-z0-9_-]+$", raw_cookie):
            return derive_cookie_user_id(raw_cookie), None
    token, user_id = mint_session_cookie(signing_secret=signing_secret)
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
    """O(1)-bounded LRU per-key sliding window limiter protecting API quota."""

    def __init__(self, max_requests: int = 60, window_sec: float = 60.0, max_keys: int = 5000) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self.max_keys = max(16, max_keys)
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Return (allowed, retry_after_sec) with O(1) amortized LRU eviction."""
        if self.max_requests <= 0:
            return True, 0.0
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_sec
        bucket = self._hits.get(key)
        if bucket is None:
            while len(self._hits) >= self.max_keys:
                self._hits.popitem(last=False)
            bucket = deque()
            self._hits[key] = bucket
        else:
            self._hits.move_to_end(key)
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(1.0, (bucket[0] + self.window_sec) - ts)
            return False, round(retry_after, 1)
        bucket.append(ts)
        return True, 0.0
