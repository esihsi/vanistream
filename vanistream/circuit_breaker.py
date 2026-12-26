"""Load-aware circuit breaker for graceful Bulbul Pro -> Flash degradation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class CircuitBreakerState:
    state: str  # closed | open | half_open
    consecutive_failures: int
    opened_at: float | None
    retry_after_sec: float
    total_trips: int


class CircuitBreaker:
    """Trips on repeated 429/503/504/timeout failures and routes traffic to Flash."""

    def __init__(
        self,
        failure_threshold: int = 2,
        cooldown_sec: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        probe_timeout_sec: float = 30.0,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_sec = max(0.0, cooldown_sec)
        self.probe_timeout_sec = max(1.0, probe_timeout_sec)
        self._clock = clock
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._retry_after_override: float | None = None
        self._total_trips = 0
        self._half_open_probe_in_flight = False
        self._probe_started_at: float | None = None

    @property
    def _effective_cooldown(self) -> float:
        if self._retry_after_override is not None:
            return max(self.cooldown_sec, self._retry_after_override)
        return self.cooldown_sec

    def _current_state(self) -> str:
        if self._opened_at is None:
            return "closed"
        elapsed = self._clock() - self._opened_at
        if elapsed >= self._effective_cooldown:
            return "half_open"
        return "open"

    def allow_request(self) -> bool:
        """Return True if a call to bulbul:v4-pro is allowed right now."""
        state = self._current_state()
        if state == "closed":
            return True
        if state == "half_open":
            probe_expired = (
                self._probe_started_at is not None
                and (self._clock() - self._probe_started_at) >= self.probe_timeout_sec
            )
            if not self._half_open_probe_in_flight or probe_expired:
                self._half_open_probe_in_flight = True
                self._probe_started_at = self._clock()
                return True
        return False

    def release_probe(self) -> None:
        """Release an in-flight half-open probe when a turn exits without probing upstream."""
        self._half_open_probe_in_flight = False
        self._probe_started_at = None

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_at = None
        self._retry_after_override = None
        self._half_open_probe_in_flight = False
        self._probe_started_at = None

    def record_failure(self, status_code: int | None = None, retry_after_sec: float | None = None) -> None:
        # Caller/input mistakes (400/401/403/404/422) must never trip the global breaker.
        if status_code is not None and 400 <= status_code < 500 and status_code != 429:
            self.release_probe()
            return
        self._consecutive_failures += 1
        self.release_probe()
        immediate_trip = status_code == 429 or (retry_after_sec is not None and retry_after_sec > 0)
        if immediate_trip or self._consecutive_failures >= self.failure_threshold:
            if self._opened_at is None:
                self._total_trips += 1
            self._opened_at = self._clock()
            self._retry_after_override = retry_after_sec

    def snapshot(self) -> CircuitBreakerState:
        state = self._current_state()
        remaining = 0.0
        if state == "open" and self._opened_at is not None:
            remaining = max(0.0, self._effective_cooldown - (self._clock() - self._opened_at))
        return CircuitBreakerState(
            state=state,
            consecutive_failures=self._consecutive_failures,
            opened_at=self._opened_at,
            retry_after_sec=round(remaining, 2),
            total_trips=self._total_trips,
        )
