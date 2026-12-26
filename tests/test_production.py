import numpy as np
from fastapi.testclient import TestClient

from vanistream.cache import AudioCache, CacheKeySpec
from vanistream.config import Settings
from vanistream.dsp import (
    analyze_wav,
    array_to_wav_bytes,
    match_rms_and_crossfade,
)
from vanistream.server import create_app
from vanistream.telemetry import TelemetryStore, TurnTelemetry


def _make_client(tmp_path, **overrides):
    settings = Settings(
        mode="mock",
        cache_dir=tmp_path / "cache",
        telemetry_file=tmp_path / "cache" / "telemetry.jsonl",
        **overrides,
    )
    return TestClient(create_app(settings))


def test_security_headers_and_readiness(tmp_path):
    client = _make_client(tmp_path)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["Referrer-Policy"] == "no-referrer"
    assert r.headers["X-Request-ID"].startswith("vs-")

    ready = client.get("/api/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "vanistream_breaker_state" in metrics.text
    assert "vanistream_cache_bytes_used" in metrics.text


def test_optional_bearer_auth_protects_api(tmp_path):
    client = _make_client(tmp_path, api_token="secret-prod-token")
    # Public liveness/UI stay reachable
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health").json()["auth_required"] is True
    # Protected endpoints require matching Bearer token
    assert client.get("/api/telemetry").status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.get("/api/telemetry", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/telemetry", headers={"Authorization": "Bearer secret-prod-token"}).status_code == 200


def test_rate_limiting_and_upload_size_cap(tmp_path):
    client = _make_client(tmp_path, rate_limit_rpm=2, max_upload_bytes=2048)

    # First two transcribe requests pass (valid small payload)
    r1 = client.post("/api/transcribe", files={"file": ("a.wav", b"x" * 100, "audio/wav")})
    assert r1.status_code == 200

    # Oversized upload rejected with 413
    r2 = client.post("/api/transcribe", files={"file": ("big.wav", b"x" * 3000, "audio/wav")})
    assert r2.status_code == 413

    # Third request within window hits 429 with Retry-After
    r3 = client.post("/api/transcribe", files={"file": ("b.wav", b"x" * 100, "audio/wav")})
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers


def test_cancel_rejects_invalid_turn_id(tmp_path):
    client = _make_client(tmp_path)
    r = client.post("/api/cancel/bad!id%20chars")
    assert r.status_code == 400


def test_cache_lru_eviction(tmp_path):
    cache = AudioCache(tmp_path / "c", max_entries=2, max_bytes=1024)
    for i in range(4):
        spec = CacheKeySpec(
            model="bulbul:v4-flash",
            speaker="s",
            language_code="hi-IN",
            text=f"line-{i}",
        )
        cache.put(spec, b"a" * 100)
    stats = cache.stats()
    assert stats["entries"] == 2
    assert stats["evictions"] == 2
    assert stats["bytes_used"] == 200


def test_tag_aware_loudness_keeps_whisper_quieter_than_angry():
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    base = array_to_wav_bytes(0.15 * np.sin(2 * np.pi * 220 * t), sr)

    whisper_mix = match_rms_and_crossfade(base, base, crossfade_ms=20, target_emotion="whisper")
    angry_mix = match_rms_and_crossfade(base, base, crossfade_ms=20, target_emotion="angry")

    rep_w = analyze_wav(whisper_mix, "quiet whisper line")
    rep_a = analyze_wav(angry_mix, "loud angry line")
    assert rep_w.rms_dbfs < rep_a.rms_dbfs


def test_telemetry_pii_redaction_and_memory_cap(tmp_path):
    store = TelemetryStore(tmp_path / "t.jsonl", max_memory=50, redact_pii=True)
    for i in range(60):
        store.record(
            TurnTelemetry(
                turn_id=f"t-{i}",
                timestamp=float(i),
                mode="vanistream",
                live_api=False,
                user_text="My phone is 9876543210",
                language_code="hi-IN",
                prism_route="flash",
                prism_pro_probability=0.2,
                prism_emotion="neutral",
                prism_latency_ms=45.0,
                llm_latency_ms=100.0,
                flash_ttfa_ms=200.0,
                pro_ttfa_ms=None,
                perceived_ttfa_ms=345.0,
                total_turn_ms=500.0,
                cache_hit_opener=False,
                cache_hit_pro=False,
                pro_transport="skipped",
            )
        )
    events = store.list_events(limit=100)
    assert len(events) == 50
    assert "9876543210" not in events[0]["user_text"]
    assert events[0]["user_text"].startswith("[redacted ")


async def test_prism_timeout_raises_504_and_lifespan_warmup_runs(tmp_path):
    import httpx
    import pytest
    from vanistream.sarvam_client import SarvamAPIError, SarvamClient

    seen_timeouts: list[float | None] = []

    class _TimeoutHTTP:
        async def post(self, _url, json=None, timeout=None):
            seen_timeouts.append(timeout)
            raise httpx.ReadTimeout("slow prism")

        async def aclose(self):
            return None

    client = SarvamClient(Settings(sarvam_api_key="test-key", prism_timeout_sec=1.5))
    client._client = _TimeoutHTTP()
    with pytest.raises(SarvamAPIError) as exc_info:
        await client.decide_routing("hello")
    assert exc_info.value.status_code == 504
    assert seen_timeouts == [1.5]

    # Verify FastAPI lifespan triggers warmup() non-blockingly when live + warmup_on_start=True
    warmed = {"n": 0}
    settings = Settings(
        mode="live",
        sarvam_api_key="test-key",
        warmup_on_start=True,
        cache_dir=tmp_path / "wc",
        telemetry_file=tmp_path / "wc" / "t.jsonl",
    )
    app = create_app(settings)

    async def _fake_warmup():
        warmed["n"] += 1
        return 42.0

    app.state.orchestrator.warmup = _fake_warmup
    with TestClient(app) as tc:
        assert tc.get("/api/health").status_code == 200
    assert warmed["n"] == 1

