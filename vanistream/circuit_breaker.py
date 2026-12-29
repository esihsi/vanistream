"""Load-aware, windowed circuit breaker & keyed per-model/language isolation for Bulbul Pro -> Flash."""

from __future__ import annotations

import random
import time
from collections import OrderedDict, deque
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
    """Trips on repeated/windowed 429/503/504/timeout failures with optional exponential backoff + jitter."""

    def __init__(
        self,
        failure_threshold: int = 2,
        cooldown_sec: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        probe_timeout_sec: float = 30.0,
        *,
        window_sec: float = 60.0,
        min_window_requests: int = 0,
        failure_rate_threshold: float = 0.5,
        backoff_factor: float = 1.0,
        max_cooldown_sec: float = 300.0,
        jitter_ratio: float = 0.0,
        trip_on_429: bool = True,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_sec = max(0.0, cooldown_sec)
        self.probe_timeout_sec = max(1.0, probe_timeout_sec)
        self.window_sec = max(1.0, window_sec)
        self.min_window_requests = max(0, min_window_requests)
        self.failure_rate_threshold = min(1.0, max(0.05, failure_rate_threshold))
        self.backoff_factor = max(1.0, backoff_factor)
        self.max_cooldown_sec = max(self.cooldown_sec, max_cooldown_sec)
        self.jitter_ratio = min(0.5, max(0.0, jitter_ratio))
        self.trip_on_429 = trip_on_429
        self._clock = clock
        self._rng = rng
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._retry_after_override: float | None = None
        self._active_cooldown: float = self.cooldown_sec
        self._open_streak = 0
        self._total_trips = 0
        self._half_open_probe_in_flight = False
        self._probe_started_at: float | None = None
        self._events: deque[tuple[float, bool]] = deque()

    def _prune_window(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._events and self._events[0][0] <= cutoff:
            self._events.popleft()

    def _window_tripped(self, now: float) -> bool:
        if self.min_window_requests <= 0:
            return False
        self._prune_window(now)
        total = len(self._events)
        if total < self.min_window_requests:
            return False
        failures = sum(1 for _, ok in self._events if not ok)
        return (failures / total) >= self.failure_rate_threshold

    def _compute_cooldown(self, retry_after_sec: float | None) -> float:
        base = self.cooldown_sec
        if self.backoff_factor > 1.0 and self._open_streak > 0:
            exp_mult = self.backoff_factor ** min(self._open_streak - 1, 5)
            base = min(self.max_cooldown_sec, self.cooldown_sec * exp_mult)
        if self.jitter_ratio > 0.0 and base > 0.0:
            jitter = base * self.jitter_ratio * self._rng()
            base = min(self.max_cooldown_sec, base + jitter)
        if retry_after_sec is not None:
            return max(base, retry_after_sec)
        return base

    @property
    def _effective_cooldown(self) -> float:
        if self._retry_after_override is not None:
            return max(self._active_cooldown, self._retry_after_override)
        return self._active_cooldown if self._opened_at is not None else self.cooldown_sec

    def _current_state(self) -> str:
        if self._opened_at is None:
            return "closed"
        elapsed = self._clock() - self._opened_at
        if elapsed >= self._effective_cooldown:
            return "half_open"
        return "open"

    def allow_request(self) -> bool:
        """Return True if a call is allowed right now."""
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
        now = self._clock()
        self._prune_window(now)
        self._events.append((now, True))
        self._consecutive_failures = 0
        self._opened_at = None
        self._retry_after_override = None
        self._active_cooldown = self.cooldown_sec
        self._open_streak = 0
        self._half_open_probe_in_flight = False
        self._probe_started_at = None

    def record_failure(self, status_code: int | None = None, retry_after_sec: float | None = None) -> None:
        # Caller/input mistakes (400/401/403/404/422) must never trip the breaker.
        if status_code is not None and 400 <= status_code < 500 and status_code != 429:
            self.release_probe()
            return
        now = self._clock()
        self._prune_window(now)
        self._events.append((now, False))
        self._consecutive_failures += 1
        self.release_probe()
        immediate_trip = (
            (self.trip_on_429 and status_code == 429)
            or (retry_after_sec is not None and retry_after_sec > 0)
        )
        if immediate_trip or self._consecutive_failures >= self.failure_threshold or self._window_tripped(now):
            if self._opened_at is None:
                self._total_trips += 1
            self._open_streak += 1
            self._opened_at = now
            self._retry_after_override = retry_after_sec
            self._active_cooldown = (
                retry_after_sec
                if (retry_after_sec is not None and retry_after_sec == 0.0 and self.backoff_factor == 1.0)
                else self._compute_cooldown(retry_after_sec)
            )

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


class KeyedCircuitBreaker:
    """Bounded per-key (e.g. model:language) circuit breakers with windowed error-rate isolation."""

    def __init__(
        self,
        *,
        max_keys: int = 128,
        failure_threshold: int = 3,
        cooldown_sec: float = 15.0,
        max_cooldown_sec: float = 180.0,
        window_sec: float = 60.0,
        min_window_requests: int = 6,
        failure_rate_threshold: float = 0.5,
        backoff_factor: float = 2.0,
        jitter_ratio: float = 0.15,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_keys = max(8, max_keys)
        self._kwargs = dict(
            failure_threshold=failure_threshold,
            cooldown_sec=cooldown_sec,
            max_cooldown_sec=max_cooldown_sec,
            window_sec=window_sec,
            min_window_requests=min_window_requests,
            failure_rate_threshold=failure_rate_threshold,
            backoff_factor=backoff_factor,
            jitter_ratio=jitter_ratio,
            trip_on_429=False,  # Global quota 429s handled by primary breaker; keyed isolates 5xx/lang faults
            clock=clock,
        )
        self._breakers: OrderedDict[str, CircuitBreaker] = OrderedDict()

    def _get(self, key: str) -> CircuitBreaker:
        cb = self._breakers.get(key)
        if cb is None:
            while len(self._breakers) >= self.max_keys:
                self._breakers.popitem(last=False)
            cb = CircuitBreaker(**self._kwargs)
            self._breakers[key] = cb
        else:
            self._breakers.move_to_end(key)
        return cb

    def allow_request(self, key: str) -> bool:
        return self._get(key).allow_request()

    def release_probe(self, key: str) -> None:
        if key in self._breakers:
            self._breakers[key].release_probe()

    def record_success(self, key: str) -> None:
        self._get(key).record_success()

    def record_failure(self, key: str, status_code: int | None = None, retry_after_sec: float | None = None) -> None:
        self._get(key).record_failure(status_code=status_code, retry_after_sec=retry_after_sec)

    def snapshot(self, key: str) -> CircuitBreakerState:
        return self._get(key).snapshot()

    def snapshots(self) -> dict[str, dict]:
        return {k: v.snapshot().__dict__ for k, v in self._breakers.items()}
