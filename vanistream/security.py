"""Lightweight security & quota primitives (auth, rate limiting, turn ID validation)."""

from __future__ import annotations

import re
import secrets
import time
from collections import deque

TURN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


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
