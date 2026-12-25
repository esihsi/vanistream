from vanistream.circuit_breaker import CircuitBreaker


def test_circuit_breaker_trips_on_429_and_recovers():
    now = [100.0]
    cb = CircuitBreaker(failure_threshold=3, cooldown_sec=10.0, clock=lambda: now[0])

    assert cb.allow_request() is True
    cb.record_failure(status_code=429, retry_after_sec=25.0)
    assert cb.allow_request() is False
    snap = cb.snapshot()
    assert snap.state == "open"
    assert snap.retry_after_sec == 25.0
    assert snap.total_trips == 1

    now[0] += 26.0
    assert cb.allow_request() is True
    assert cb.snapshot().state == "half_open"

    cb.record_success()
    assert cb.snapshot().state == "closed"
    assert cb.snapshot().consecutive_failures == 0
