import asyncio

from fastapi.testclient import TestClient

from vanistream.cache import AudioCache, CacheKeySpec
from vanistream.circuit_breaker import CircuitBreaker
from vanistream.compiler import split_flash_and_pro_beats
from vanistream.config import Settings
from vanistream.orchestrator import TurnRequest
from vanistream.server import create_app


def _make_app_and_client(tmp_path, **overrides):
    settings = Settings(
        mode="mock",
        cache_dir=tmp_path / "cache",
        telemetry_file=tmp_path / "cache" / "telemetry.jsonl",
        **overrides,
    )
    app = create_app(settings)
    return app, TestClient(app)


def test_synthesize_stream_returns_200_sse_not_422(tmp_path):
    """Regression for PEP 563 closure-scoped Pydantic body breaking POST /api/synthesize/stream."""
    _, client = _make_app_and_client(tmp_path)
    r = client.post(
        "/api/synthesize/stream",
        json={"text": "hello world test", "mode": "flash_only", "direct_script": True},
    )
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    assert "turn_started" in r.text
    assert "turn_complete" in r.text


def test_whitespace_only_prompt_rejected(tmp_path):
    _, client = _make_app_and_client(tmp_path)
    r = client.post("/api/synthesize/stream", json={"text": "   \n\t  "})
    assert r.status_code == 422


def test_xff_cannot_bypass_rate_limit_by_default(tmp_path):
    _, client = _make_app_and_client(tmp_path, rate_limit_rpm=2)
    statuses = [
        client.post(
            "/api/transcribe",
            headers={"X-Forwarded-For": f"10.0.0.{i}"},
            files={"file": ("a.wav", b"1234", "audio/wav")},
        ).status_code
        for i in range(4)
    ]
    assert statuses == [200, 200, 429, 429]


def test_breaker_ignores_400_and_limits_half_open_to_single_probe():
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=2, cooldown_sec=10.0, clock=lambda: now[0])
    # Caller errors must never open the global circuit breaker
    cb.record_failure(status_code=400)
    cb.record_failure(status_code=403)
    cb.record_failure(status_code=422)
    assert cb.snapshot().state == "closed"
    assert cb.allow_request() is True

    # Real 429 opens breaker; after cooldown only 1 probe passes
    cb.record_failure(status_code=429, retry_after_sec=10.0)
    now[0] = 11.0
    assert [cb.allow_request() for _ in range(4)] == [True, False, False, False]
    cb.record_success()
    assert cb.snapshot().state == "closed"


def test_cache_refuses_empty_and_header_only_wav(tmp_path):
    cache = AudioCache(tmp_path / "c")
    spec = CacheKeySpec(model="bulbul:v4-pro", speaker="s", language_code="hi-IN", text="hi")
    assert cache.put(spec, b"") == ""
    assert cache.put(spec, b"RIFF" + b"\x00" * 40) == ""
    assert cache.get(spec) is None

    # Codec path traversal characters are stripped
    evil = CacheKeySpec(model="m", speaker="s", language_code="hi-IN", text="x", codec="wav/../../pwn")
    assert cache.put(evil, b"x" * 200)
    assert all(p.parent == tmp_path / "c" for p in (tmp_path / "c").iterdir())


def test_duplicate_active_turn_id_rejected_with_409(tmp_path):
    app, client = _make_app_and_client(tmp_path)
    orch = app.state.orchestrator
    orch.client.simulated_pro_ttfa_ms = 500

    async def run():
        async def consume():
            return [e["event"] async for e in orch.run_turn_events(
                TurnRequest(text="hi story!", mode="raw_pro", turn_id="dup-1")
            )]

        t1 = asyncio.create_task(consume())
        await asyncio.sleep(0.05)
        assert orch.is_turn_active("dup-1") is True
        r_dup = client.post(
            "/api/synthesize/stream",
            json={"text": "another prompt", "mode": "flash_only", "turn_id": "dup-1"},
        )
        assert r_dup.status_code == 409
        orch.cancel_turn("dup-1")
        await t1

    asyncio.run(run())


def test_compiler_handles_fraction_units_and_mismatched_tag_case():
    op, _ = split_flash_and_pro_beats("meet for 3/4 cup of chai")
    assert "3/4" in op.text
    assert "April" not in op.text

    _, pro = split_flash_and_pro_beats("<Angry>Stop it</ANGRY>")
    assert len(pro) == 1
    assert pro[0].text.count("</") == 1


def test_speaker_gender_inference_and_prompt_rule():
    from vanistream.sarvam_client import _gender_prompt_rule, infer_speaker_gender

    assert infer_speaker_gender("aparna_hi_customer") == "female"
    assert infer_speaker_gender("shubh_en_recovery") == "male"
    assert infer_speaker_gender("unknown_custom_voice") is None
    assert infer_speaker_gender("unknown_custom_voice", override="female") == "female"
    assert "FEMALE" in _gender_prompt_rule("female")
    assert "बता रही हूँ" in _gender_prompt_rule("female")
    assert "MALE" in _gender_prompt_rule("male")


def test_sarvam_client_uses_persistent_keepalive_limits():
    import asyncio
    from vanistream.sarvam_client import SarvamClient

    async def check():
        client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
        try:
            pool = client._client._transport._pool
            assert pool._max_connections == 20
            assert pool._max_keepalive_connections == 10
            assert pool._keepalive_expiry == 60.0
        finally:
            await client.aclose()

    asyncio.run(check())


def test_105b_alternate_keys_plaintext_retry_and_full_history():
    import json
    import httpx
    from vanistream.sarvam_client import SarvamClient, _parse_two_beat_json
    from vanistream.server import SynthesizePayload

    # Alternate JSON key + plain-text sentence split recovery
    assert _parse_two_beat_json('{"reply": "नमस्ते आप कैसे हैं। आज मौसम बढ़िया है।"}') == (
        "नमस्ते आप कैसे हैं।",
        "आज मौसम बढ़िया है।",
    )
    assert _parse_two_beat_json("Sure, here is the answer. It works smoothly.") == (
        "Sure, here is the answer.",
        "It works smoothly.",
    )

    # Full history (>12 messages = 10 full turns) accepted by API payload
    long_history = []
    for i in range(10):
        long_history.append({"role": "user", "content": f"user turn {i}"})
        long_history.append({"role": "assistant", "content": f"assistant turn {i}"})
    parsed_payload = SynthesizePayload(text="latest follow-up", history=long_history)
    assert len(parsed_payload.history) == 20

    async def check_retries():
        captured: list[dict] = []

        def recover_on_plain(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            if "response_format" in body:
                return httpx.Response(
                    200,
                    headers={"x-request-id": "req-empty"},
                    json={"choices": [{"finish_reason": "stop", "message": {"content": ""}}]},
                )
            return httpx.Response(
                200,
                headers={"x-request-id": "req-ok"},
                json={"choices": [{"finish_reason": "stop", "message": {"content": "Got it now. Here is your reply."}}]},
            )

        client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
        await client.aclose()
        client._client = httpx.AsyncClient(
            base_url="https://api.sarvam.ai",
            transport=httpx.MockTransport(recover_on_plain),
        )
        try:
            opener, beat2, _ = await client.compose_two_beat_reply(
                user_text="latest follow-up",
                emotion="neutral",
                language_code="en-IN",
                use_pro_tags=False,
                history=long_history,
            )
            assert len(captured) == 3
            assert "response_format" in captured[0] and "response_format" in captured[1]
            assert "response_format" not in captured[2]
            # system + 20 history messages + latest user message = 22
            assert len(captured[0]["messages"]) == 22
            assert "CURRENT-TURN ONLY RULE" in captured[0]["messages"][0]["content"]
            assert "Reply ONLY to this current user message" in captured[0]["messages"][-1]["content"]
            assert "Current message:\nlatest follow-up" in captured[0]["messages"][-1]["content"]
            assert opener == "Got it now." and beat2 == "Here is your reply."
            assert client.last_llm_attempts == 3
            assert client.last_llm_empty_diag is None

            # If all 3 attempts return empty, last_llm_empty_diag records non-PII clues
            def always_empty(request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    headers={"x-request-id": "req-dead"},
                    json={"choices": [{"finish_reason": "content_filter", "message": {"content": "{}"}}]},
                )

            await client.aclose()
            client._client = httpx.AsyncClient(
                base_url="https://api.sarvam.ai",
                transport=httpx.MockTransport(always_empty),
            )
            op2, b2, _ = await client.compose_two_beat_reply(
                user_text="test",
                emotion="neutral",
                language_code="en-IN",
                use_pro_tags=False,
            )
            assert op2 == "" and b2 == ""
            assert client.last_llm_empty_diag == {
                "request_id": "req-dead",
                "finish_reason": "content_filter",
                "content_len": 2,
                "keys": [],
                "attempts": 3,
            }
        finally:
            await client.aclose()

    asyncio.run(check_retries())


def test_parse_two_beat_json_strips_pseudo_dict_wrappers():
    from vanistream.sarvam_client import _parse_two_beat_json

    # Finding 36 replay (20261229_dee73862-ddca-49b4-aab7-3e4e8315ef54)
    raw = (
        "मैं आपको इस संख्या का सही बंगाली उच्चारण बता रही हूँ। "
        "'opener': बयासी नहीं, पचासी को बंगाली में পঁচাশি बोलते हैं।\n"
        "'beat2': इस शब्द का उच्चारण थोड़ा अलग होता है, इसलिए ध्यान से सुनना।"
    )
    op, b2 = _parse_two_beat_json(raw)
    assert "'opener':" not in op and "'opener':" not in b2
    assert "'beat2':" not in op and "'beat2':" not in b2
    assert "मैं आपको इस संख्या" in op
    assert "পঁচাশি" in b2 and "इस शब्द का उच्चारण" in b2

    # Single-quoted Python-style pseudo-dict
    op2, b2_2 = _parse_two_beat_json("{'opener': 'Hello there.', 'beat2': 'How can I help?'}")
    assert op2 == "Hello there." and b2_2 == "How can I help?"

    # JSON beat2 that embeds pseudo-dict labels
    op3, b2_3 = _parse_two_beat_json(
        '{"opener": "One moment.", "beat2": "\'opener\': First line. \'beat2\': Second line."}'
    )
    assert op3 == "One moment."
    assert "'opener':" not in b2_3 and "'beat2':" not in b2_3
    assert "First line." in b2_3 and "Second line." in b2_3

    # Normal English prose with unquoted 'opener:' must remain untouched
    op4, b2_4 = _parse_two_beat_json("The opener: a warm greeting. Enjoy your day.")
    assert op4 == "The opener: a warm greeting." and b2_4 == "Enjoy your day."
