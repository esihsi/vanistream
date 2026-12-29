import asyncio
import struct
import time
import unicodedata

import pytest
from fastapi.testclient import TestClient

from vanistream.cache import AudioCache, CacheKeySpec, normalize_cache_text
from vanistream.circuit_breaker import CircuitBreaker, KeyedCircuitBreaker
from vanistream.config import Settings
from vanistream.orchestrator import TurnRequest
from vanistream.sarvam_client import PrismDecision, trim_history_budget
from vanistream.security import (
    USER_COOKIE_NAME,
    SlidingWindowRateLimiter,
    mint_session_cookie,
    resolve_user_identity,
    verify_signed_session_token,
)
from vanistream.server import SynthesizePayload, create_app


@pytest.mark.asyncio
async def test_parallel_prism_and_llm_overlap_and_flash_tag_strip(tmp_path):
    from tests.test_orchestrator import _make_orch

    orch, client = _make_orch(tmp_path)

    async def _slow_prism(_text, *, timeout_sec=None):
        await asyncio.sleep(0.14)
        return PrismDecision(0.12, "neutral", {"neutral": 1.0}, 0.5, 140.0)

    async def _slow_llm(**kwargs):
        await asyncio.sleep(0.14)
        return "<happy>Hello there.</happy>", "<happy>All set for today.</happy>", 140.0

    client.decide_routing = _slow_prism
    client.compose_two_beat_reply = _slow_llm

    t0 = time.perf_counter()
    compiled_wall = None
    events = []
    async for e in orch.run_turn_events(
        TurnRequest(text="What is the time?", mode="vanistream", language_code="en-IN", language_explicit=True)
    ):
        if e["event"] == "script_compiled" and compiled_wall is None:
            compiled_wall = time.perf_counter() - t0
        events.append(e)
    assert compiled_wall is not None and compiled_wall < 0.22, (
        f"Expected parallel Prism+LLM overlap (<0.22s vs 0.28s sequential), got {compiled_wall:.3f}s"
    )
    compiled = next(e for e in events if e["event"] == "script_compiled")
    assert compiled["parallel_prism"] is True
    assert "<happy>" not in compiled["flash_opener"]
    segs = [e for e in events if e["event"] == "audio_segment"]
    assert all("<happy>" not in s["text"] for s in segs)


@pytest.mark.asyncio
async def test_cache_l1_ram_unicode_normalization_and_async_io(tmp_path):
    cache = AudioCache(tmp_path / "c", max_entries=10, mem_max_entries=2, mem_max_bytes=1024)
    nfd = unicodedata.normalize("NFD", "नमस्ते   café\u200b")
    nfc = unicodedata.normalize("NFC", "नमस्ते café")
    assert normalize_cache_text(nfd) == normalize_cache_text(nfc)

    s_nfd = CacheKeySpec(model="m", speaker="s", language_code="hi-IN", text=nfd)
    s_nfc = CacheKeySpec(model="m", speaker="s", language_code="hi-IN", text=nfc)
    assert s_nfd.digest() == s_nfc.digest()

    await cache.aput(s_nfd, b"pcm-payload-1")
    cache.put_meta(s_nfd, {"duration_sec": 1.2})
    # Remove backing disk file to prove L1 RAM serves hot hit directly
    for f in (tmp_path / "c").glob("*.*"):
        f.unlink()
    got = await cache.aget(s_nfc)
    assert got == b"pcm-payload-1"
    assert cache.stats()["mem_hits"] == 1
    assert cache.get_meta(s_nfc) == {"duration_sec": 1.2}


def test_ws_turn_binary_pcm_frames_and_inband_cancel(tmp_path):
    app = create_app(
        Settings(
            mode="mock",
            cache_dir=tmp_path / "cache",
            telemetry_file=tmp_path / "cache" / "telemetry.jsonl",
        )
    )
    client = TestClient(app)
    with client.websocket_connect("/ws/turn") as ws:
        ws.send_json({"text": "tell me a secret story!", "mode": "vanistream", "language_code": "en-IN"})
        binary_frames = []
        json_events = []
        while True:
            msg = ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                binary_frames.append(msg["bytes"])
            elif "text" in msg and msg["text"] is not None:
                import json

                evt = json.loads(msg["text"])
                json_events.append(evt)
                if evt["event"] == "turn_complete":
                    break
        assert len(binary_frames) >= 1
        magic, _idx = struct.unpack("!4sB", binary_frames[0][:5])
        sr = int.from_bytes(binary_frames[0][5:8], "big")
        assert magic == b"VS01" and sr == 22050
        segs = [e for e in json_events if e["event"] == "audio_segment"]
        assert segs and all("audio_b64" not in s and "stitched_b64" not in s for s in segs)

    # In-band {"type": "cancel"} stops turn cleanly
    app.state.orchestrator.client.simulated_pro_ttfa_ms = 600
    with client.websocket_connect("/ws/turn") as ws:
        ws.send_json({"text": "one long secret story!", "mode": "raw_pro", "turn_id": "ws-cancel-1"})
        import json

        got_events = []
        while True:
            msg = ws.receive()
            if "text" in msg and msg["text"] is not None:
                evt = json.loads(msg["text"])
                got_events.append(evt["event"])
                if evt["event"] == "turn_started":
                    ws.send_json({"type": "cancel"})
                if evt["event"] in ("turn_complete", "turn_cancelled"):
                    break
        assert "turn_cancelled" in got_events


def test_keyed_breaker_isolation_windowed_rate_and_backoff():
    now = [0.0]
    cb = CircuitBreaker(
        failure_threshold=10,
        cooldown_sec=10.0,
        max_cooldown_sec=60.0,
        backoff_factor=2.0,
        jitter_ratio=0.1,
        window_sec=60.0,
        min_window_requests=6,
        failure_rate_threshold=0.5,
        trip_on_429=False,
        clock=lambda: now[0],
        rng=lambda: 0.5,  # deterministic +5% jitter
    )
    # 3 successes + 3 failures = 50% error rate across 6 requests -> trips window
    cb.record_success()
    cb.record_failure(status_code=503)
    cb.record_success()
    cb.record_failure(status_code=503)
    cb.record_success()
    assert cb.snapshot().state == "closed"
    cb.record_failure(status_code=503)
    assert cb.snapshot().state == "open"
    assert 10.0 <= cb.snapshot().retry_after_sec <= 11.0  # 10s + 5% jitter

    # Backoff doubles on subsequent failure before success
    now[0] += 11.0
    assert cb.allow_request() is True
    cb.record_failure(status_code=503)
    assert 20.0 <= cb.snapshot().retry_after_sec <= 22.0

    # KeyedCircuitBreaker isolates bn-IN 5xx from hi-IN
    keyed = KeyedCircuitBreaker(failure_threshold=2, cooldown_sec=15.0, clock=lambda: now[0])
    keyed.record_failure("bulbul:v4-pro:bn-IN", status_code=503)
    keyed.record_failure("bulbul:v4-pro:bn-IN", status_code=503)
    assert keyed.allow_request("bulbul:v4-pro:bn-IN") is False
    assert keyed.allow_request("bulbul:v4-pro:hi-IN") is True


def test_history_token_budget_caps_200kb_payload():
    huge = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}-" + ("a" * 1990)} for i in range(100)]
    payload = SynthesizePayload(text="latest", history=huge)
    assert len(payload.history) <= 20
    assert sum(len(m["content"]) for m in payload.history) <= 12000
    assert payload.history[-1]["content"].startswith("m99-")

    trimmed = trim_history_budget(
        [{"role": "system", "content": "inject"}, {"role": "user", "content": "hi"}],
        max_messages=5,
        max_total_chars=50,
    )
    assert trimmed == [{"role": "user", "content": "hi"}]


def test_hmac_cookies_strict_header_and_lru_rate_limiter(tmp_path):
    secret = "unit-test-hmac-secret-key"
    tok, uid = mint_session_cookie(signing_secret=secret)
    assert verify_signed_session_token(tok, secret) is not None
    assert verify_signed_session_token(tok + "tamper", secret) is None

    # Valid signed cookie keeps same user_id
    resolved_uid, rotated = resolve_user_identity(cookie_token=tok, header_value=None, signing_secret=secret)
    assert resolved_uid == uid and rotated is None

    # Forged cookie mints a fresh user_id
    bad_uid, new_tok = resolve_user_identity(cookie_token="fake_unsigned_cookie_123456", header_value=None, signing_secret=secret)
    assert bad_uid != uid and new_tok is not None

    # When auth is enabled, unsigned header identity is ignored
    hdr_uid, hdr_tok = resolve_user_identity(
        cookie_token=None, header_value="spoofed", signing_secret=secret, allow_unsigned_header=False
    )
    assert hdr_uid.startswith("u_") and hdr_tok is not None

    # Server sets signed cookie and exposes segment_breakers in /api/health
    app = create_app(
        Settings(
            mode="mock",
            session_secret=secret,
            cache_dir=tmp_path / "c",
            telemetry_file=tmp_path / "c" / "t.jsonl",
        )
    )
    client = TestClient(app)
    r = client.get("/api/me")
    assert r.status_code == 200
    raw_cookie = r.cookies.get(USER_COOKIE_NAME)
    assert raw_cookie and "." in raw_cookie
    assert verify_signed_session_token(raw_cookie, secret) is not None
    assert "segment_breakers" in client.get("/api/health").json()

    # O(1) bounded LRU rate limiter never exceeds max_keys
    lim = SlidingWindowRateLimiter(max_requests=5, window_sec=60.0, max_keys=16)
    for i in range(60):
        lim.allow(f"k-{i}", now=10.0)
    assert len(lim._hits) == 16
