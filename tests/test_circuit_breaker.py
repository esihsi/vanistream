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


def test_half_open_probe_release_and_timeout_prevents_lockout():
    now = [10.0]
    cb = CircuitBreaker(failure_threshold=1, cooldown_sec=5.0, clock=lambda: now[0], probe_timeout_sec=10.0)
    cb.record_failure(status_code=503)
    assert cb.allow_request() is False

    now[0] += 5.1
    assert cb.allow_request() is True
    assert cb.allow_request() is False  # single-flight while probe is active

    # Explicit release (e.g., cancelled turn) immediately frees half-open slot
    cb.release_probe()
    assert cb.allow_request() is True
    assert cb.allow_request() is False

    # Safety timeout also frees a stuck probe automatically
    now[0] += 10.1
    assert cb.allow_request() is True


async def test_cancelled_half_open_probe_releases_in_orchestrator(tmp_path):
    import asyncio
    from tests.test_orchestrator import _make_orch
    from vanistream.orchestrator import TurnRequest

    orch, client = _make_orch(tmp_path)
    orch.breaker.cooldown_sec = 0.0
    orch.breaker.record_failure(status_code=429, retry_after_sec=0.0)
    assert orch.breaker.snapshot().state == "half_open"

    orig_compose = client.compose_two_beat_reply

    async def _slow_llm(**kwargs):
        await asyncio.sleep(5.0)
        return await orig_compose(**kwargs)

    client.compose_two_beat_reply = _slow_llm
    events = []

    async def _run():
        async for e in orch.run_turn_events(
            TurnRequest(text="अरे यार, रात की कोई suspense story सुनाओ!", mode="vanistream", turn_id="probe-cancel")
        ):
            events.append(e)

    t = asyncio.create_task(_run())
    await asyncio.sleep(0.1)
    orch.cancel_turn("probe-cancel")
    await t
    assert any(e["event"] == "turn_cancelled" for e in events)

    # Breaker must NOT be permanently stuck — next turn can claim probe and close breaker
    client.compose_two_beat_reply = orig_compose
    events2 = [
        e
        async for e in orch.run_turn_events(
            TurnRequest(text="सुनो यार। <whisper>कोई दरवाज़ा खटखटा रहा है।</whisper>", mode="vanistream", direct_script=True)
        )
    ]
    assert events2[-1]["event"] == "turn_complete"
    assert orch.breaker.snapshot().state == "closed"

