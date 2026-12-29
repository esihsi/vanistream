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


@pytest.mark.asyncio
async def test_llm_breaker_and_tts_deadline_clamping(tmp_path):
    from tests.test_orchestrator import _make_orch
    from vanistream.sarvam_client import SarvamAPIError

    orch, client = _make_orch(tmp_path)
    llm_calls = {"n": 0}
    seen_timeouts: list[float | None] = []
    orig_stream = client.tts_stream

    async def _failing_llm(**kwargs):
        llm_calls["n"] += 1
        raise SarvamAPIError("LLM unavailable", status_code=503)

    async def _spy_stream(**kwargs):
        seen_timeouts.append(kwargs.get("timeout_sec"))
        return await orig_stream(**kwargs)

    client.compose_two_beat_reply = _failing_llm
    client.tts_stream = _spy_stream

    # 2 consecutive 503s trip llm_breaker and degrade gracefully to localized Flash fallback
    e1 = [e async for e in orch.run_turn_events(TurnRequest(text="hello", mode="vanistream", language_code="hi-IN", language_explicit=True))]
    e2 = [e async for e in orch.run_turn_events(TurnRequest(text="hello", mode="vanistream", language_code="hi-IN", language_explicit=True))]
    assert orch.llm_breaker.snapshot().state == "open"
    assert e1[-1]["telemetry"]["degraded_reason"] == "llm_fallback_503"
    assert e2[-1]["telemetry"]["degraded_reason"] == "llm_fallback_503"
    assert any(s["event"] == "audio_segment" and "माफ़" in s["text"] for s in e1)
    assert all(t is not None and 0.5 <= t <= 35.0 for t in seen_timeouts)

    # Next turn skips calling 105B while llm_breaker is open
    before_n = llm_calls["n"]
    e3 = [e async for e in orch.run_turn_events(TurnRequest(text="hello", mode="vanistream", language_code="en-IN", language_explicit=True))]
    assert llm_calls["n"] == before_n
    assert "llm_circuit_open" in (e3[-1]["telemetry"]["degraded_reason"] or "")
    assert "llm_breaker" in e3[-1] and "stt_breaker" in e3[-1]

    # Direct TTS timeout clamp under model cap
    seen_timeouts.clear()
    await orch._synthesize_with_cache(
        text="Quick deadline test.",
        model=orch.settings.flash_model,
        speaker=orch.settings.flash_speaker,
        language_code="en-IN",
        prefer_stream=True,
        timeout_sec=3.5,
    )
    assert seen_timeouts == [3.5]


def test_stt_breaker_gates_transcribe_endpoint(tmp_path):
    from vanistream.sarvam_client import SarvamAPIError

    app = create_app(
        Settings(
            mode="mock",
            cb_failure_threshold=2,
            cb_cooldown_sec=20.0,
            cache_dir=tmp_path / "c",
            telemetry_file=tmp_path / "c" / "t.jsonl",
        )
    )
    orch = app.state.orchestrator
    calls = {"n": 0}

    async def _fail_stt(*args, **kwargs):
        calls["n"] += 1
        raise SarvamAPIError("STT down", status_code=503)

    orch.client.transcribe = _fail_stt
    client = TestClient(app)

    r1 = client.post("/api/transcribe", files={"file": ("a.wav", b"1234", "audio/wav")})
    r2 = client.post("/api/transcribe", files={"file": ("a.wav", b"1234", "audio/wav")})
    assert r1.status_code == 502 and r2.status_code == 502
    assert orch.stt_breaker.snapshot().state == "open"

    # Circuit open -> 503 fast-fail without hitting upstream STT
    r3 = client.post("/api/transcribe", files={"file": ("a.wav", b"1234", "audio/wav")})
    assert r3.status_code == 503
    assert "retry-after" in {k.lower() for k in r3.headers}
    assert calls["n"] == 2

    health = client.get("/api/health").json()
    assert health["stt_breaker"]["state"] == "open"
    assert health["llm_breaker"]["state"] == "closed"


@pytest.mark.asyncio
async def test_clause_level_cache_stitch_and_phrase_prewarm(tmp_path):
    from tests.test_orchestrator import _make_orch
    from vanistream.cache import split_cache_clauses

    assert split_cache_clauses("Got it, let me check. Sure, one moment.") == [
        "Got it, let me check.",
        "Sure, one moment.",
    ]
    assert split_cache_clauses("<happy>Hello there. Nice day.</happy>") == [
        "<happy>Hello there. Nice day.</happy>"
    ]

    orch, client = _make_orch(tmp_path)
    warmed = await orch.prewarm_phrase_bank(["hi-IN", "en-IN"], max_phrases=6)
    assert warmed == 6
    assert orch.cache.stats()["mem_entries"] >= 6

    # Populate two individual clauses, then request the combined sentence -> zero upstream TTS calls
    tts_calls = {"n": 0}
    orig_rest = client.tts_rest
    orig_stream = client.tts_stream

    async def _count_rest(**kwargs):
        tts_calls["n"] += 1
        return await orig_rest(**kwargs)

    async def _count_stream(**kwargs):
        tts_calls["n"] += 1
        return await orig_stream(**kwargs)

    client.tts_rest = _count_rest
    client.tts_stream = _count_stream

    res, cached = await orch._synthesize_with_cache(
        text="Got it, let me check. Sure, one moment.",
        model=orch.settings.flash_model,
        speaker=orch.settings.flash_speaker,
        language_code="en-IN",
        prefer_stream=True,
    )
    assert cached is True
    assert res.transport == "cache_clauses"
    assert tts_calls["n"] == 0
    assert res.audio_bytes.startswith(b"RIFF") and len(res.audio_bytes) > 44


@pytest.mark.asyncio
async def test_early_flash_opener_streams_before_slow_prism(tmp_path):
    from tests.test_orchestrator import _make_orch

    orch, client = _make_orch(tmp_path)
    flash_calls = {"opener": 0}
    orig_stream = client.tts_stream

    async def _slow_prism(_text, *, timeout_sec=None):
        await asyncio.sleep(0.32)
        return PrismDecision(0.10, "neutral", {"neutral": 1.0}, 0.4, 320.0)

    async def _fast_llm(**kwargs):
        await asyncio.sleep(0.03)
        return "Hello there, I am ready to help.", "Let me know what you need next.", 30.0

    async def _counting_stream(**kwargs):
        if "Hello there" in kwargs.get("text", ""):
            flash_calls["opener"] += 1
        return await orig_stream(**kwargs)

    client.decide_routing = _slow_prism
    client.compose_two_beat_reply = _fast_llm
    client.tts_stream = _counting_stream

    t0 = time.perf_counter()
    first_audio_wall = None
    events = []
    async for e in orch.run_turn_events(
        TurnRequest(text="Hello", mode="vanistream", language_code="en-IN", language_explicit=True)
    ):
        if e["event"] == "audio_chunk" and first_audio_wall is None:
            first_audio_wall = time.perf_counter() - t0
        events.append(e)

    assert first_audio_wall is not None and first_audio_wall < 0.25, (
        f"Expected early flash_opener chunk before 0.32s Prism, got {first_audio_wall:.3f}s"
    )
    assert flash_calls["opener"] == 1
    assert any(e["event"] == "prism_decision" for e in events)
    assert events[-1]["event"] == "turn_complete"


@pytest.mark.asyncio
async def test_sole_acted_opener_promoted_to_pro_and_tags_used_accurate(tmp_path):
    from tests.test_orchestrator import _make_orch

    # Case A (f211f88e21): Pro route with <whisper> only in Sentence 1 must not drop acting to Flash.
    orch_pro, client_pro = _make_orch(tmp_path / "pro")

    async def _pro_prism(_text, *, timeout_sec=None):
        return PrismDecision(0.95, "angry", {"angry": 0.95}, 2.4, 20.0)

    async def _opener_whisper_llm(**kwargs):
        return "<whisper>Keep this quiet please.</whisper>", "Everything else is completely fine.", 25.0

    client_pro.decide_routing = _pro_prism
    client_pro.compose_two_beat_reply = _opener_whisper_llm
    ev_pro = [
        e
        async for e in orch_pro.run_turn_events(
            TurnRequest(text="Tell me quietly", mode="vanistream", language_code="en-IN", language_explicit=True)
        )
    ]
    segs_pro = [e for e in ev_pro if e["event"] == "audio_segment"]
    assert segs_pro[0]["segment"] == "pro_expressive"
    assert "<whisper>" in segs_pro[0]["text"]
    assert segs_pro[1]["segment"] == "flash_continuation"
    assert ev_pro[-1]["telemetry"]["tags_used"] == ["whisper"]

    # Case B (662c01c8ba): Flash route must report tags_used=[] (not stripped speculative tags).
    orch_fl, client_fl = _make_orch(tmp_path / "flash")

    async def _fl_prism(_text, *, timeout_sec=None):
        return PrismDecision(0.10, "neutral", {"neutral": 1.0}, 0.4, 20.0)

    async def _tagged_llm(**kwargs):
        return "<happy>Hello there.</happy>", "<happy>Have a nice day.</happy> [SIGH]", 25.0

    client_fl.decide_routing = _fl_prism
    client_fl.compose_two_beat_reply = _tagged_llm
    ev_fl = [
        e
        async for e in orch_fl.run_turn_events(
            TurnRequest(text="Hi", mode="vanistream", language_code="en-IN", language_explicit=True)
        )
    ]
    compiled_fl = next(e for e in ev_fl if e["event"] == "script_compiled")
    assert compiled_fl["tags"] == []
    assert set(compiled_fl["raw_tags"]) == {"happy", "SIGH"}
    assert ev_fl[-1]["telemetry"]["tags_used"] == []


@pytest.mark.asyncio
async def test_cache_miss_count_not_inflated_by_clause_or_lock_checks(tmp_path):
    from tests.test_orchestrator import _make_orch

    orch, _ = _make_orch(tmp_path)
    before_misses = orch.cache.misses
    res, cached = await orch._synthesize_with_cache(
        text="First uncached sentence here. Second uncached sentence here.",
        model=orch.settings.flash_model,
        speaker=orch.settings.flash_speaker,
        language_code="en-IN",
        prefer_stream=True,
    )
    assert cached is False and res.audio_bytes
    # Must record exactly 1 miss for the segment (not +2 for clause lookups and +1 for post-lock check).
    assert orch.cache.misses - before_misses == 1


