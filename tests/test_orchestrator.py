import asyncio

import pytest

from vanistream.cache import AudioCache
from vanistream.circuit_breaker import CircuitBreaker
from vanistream.config import Settings
from vanistream.orchestrator import TurnRequest, VaniStreamOrchestrator
from vanistream.sarvam_client import MockSarvamClient
from vanistream.telemetry import TelemetryStore


def _make_orch(tmp_path):
    settings = Settings(
        mode="mock",
        cache_dir=tmp_path / "cache",
        telemetry_file=tmp_path / "telemetry.jsonl",
        cb_failure_threshold=1,
        cb_cooldown_sec=30.0,
    )
    client = MockSarvamClient(settings)
    client.simulated_flash_ttfa_ms = 20.0
    client.simulated_pro_ttfa_ms = 60.0
    orch = VaniStreamOrchestrator(
        settings=settings,
        client=client,
        cache=AudioCache(settings.cache_dir),
        breaker=CircuitBreaker(failure_threshold=1, cooldown_sec=30.0),
        telemetry=TelemetryStore(settings.telemetry_file),
    )
    return orch, client


@pytest.mark.asyncio
async def test_vanistream_hybrid_beats_raw_pro_perceived_ttfa(tmp_path):
    orch, _ = _make_orch(tmp_path)
    prompt = "अरे यार, रात की कोई suspense story सुनाओ — secret whisper mood में!"

    events_vani = [e async for e in orch.run_turn_events(TurnRequest(text=prompt, mode="vanistream"))]
    done_vani = events_vani[-1]
    assert done_vani["event"] == "turn_complete"
    assert done_vani["telemetry"]["prism_route"] == "pro"
    assert any(
        (e.get("segment") == "pro_expressive" or str(e.get("segment", "")).startswith("pro_beat_"))
        and e.get("stitched_b64")
        for e in events_vani
    )

    # Clear cache so raw_pro hits simulated Pro latency
    orch2, _ = _make_orch(tmp_path / "raw")
    events_raw = [e async for e in orch2.run_turn_events(TurnRequest(text=prompt, mode="raw_pro"))]
    done_raw = events_raw[-1]
    assert done_vani["telemetry"]["perceived_ttfa_ms"] < done_raw["telemetry"]["perceived_ttfa_ms"]


@pytest.mark.asyncio
async def test_429_degrades_pro_to_flash_and_exports_feedback(tmp_path):
    orch, client = _make_orch(tmp_path)
    client.inject_429_once = True

    events = [
        e
        async for e in orch.run_turn_events(
            TurnRequest(
                text="सुनो दोस्त, आज बहुत डरावनी रात थी। <whisper>कोई दरवाज़ा खटखटा रहा है...</whisper>",
                mode="vanistream",
                direct_script=True,
            )
        )
    ]
    assert any(e.get("segment") == "flash_fallback" for e in events)
    assert orch.breaker.snapshot().state == "open"
    report = orch.telemetry.export_feedback_markdown()
    assert "pro_fallback_429" in report


@pytest.mark.asyncio
async def test_barge_in_cancels_inflight_pro_stream(tmp_path):
    orch, client = _make_orch(tmp_path)
    client.simulated_pro_ttfa_ms = 5000.0
    events = []

    async def consume():
        async for e in orch.run_turn_events(
            TurnRequest(
                text="अरे यार, रात की कोई suspense story सुनाओ!",
                mode="raw_pro",
                turn_id="turn-abort-1",
            )
        ):
            events.append(e)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.22)
    cancelled_count = orch.cancel_turn("turn-abort-1")
    await task
    assert cancelled_count >= 1
    assert any(e["event"] == "turn_cancelled" for e in events)
    assert client.stream_calls_cancelled >= 1


@pytest.mark.asyncio
async def test_stacked_emotions_split_into_parallel_isolated_pro_beats(tmp_path):
    orch, _ = _make_orch(tmp_path)
    script = (
        "सुनो यार, कल रात बहुत अजीब बात हुई। "
        "<whisper>पहले मैंने चुपचाप सब सुना...</whisper> [SIGH] "
        "<angry>अब मुझसे झूठ मत बोलो!</angry>"
    )
    events = [
        e
        async for e in orch.run_turn_events(
            TurnRequest(text=script, mode="vanistream", direct_script=True)
        )
    ]
    segments = [e["segment"] for e in events if e["event"] == "audio_segment"]
    assert segments == ["flash_opener", "pro_beat_1", "pro_beat_2"]
    pro_events = [
        e for e in events
        if e["event"] == "audio_segment" and e.get("segment", "").startswith("pro_beat_")
    ]
    assert all(e.get("emotion_isolated") is True for e in pro_events)
    assert pro_events[-1]["stitched_b64"] is not None
    chunk_emos = {
        e["segment"]: e["target_emotion"]
        for e in events
        if e["event"] == "audio_chunk" and e.get("segment", "").startswith("pro_beat_")
    }
    assert chunk_emos == {"pro_beat_1": "whisper", "pro_beat_2": "angry"}


@pytest.mark.asyncio
async def test_hybrid_prism_emotion_score_rescue_routes_support_moods_to_pro(tmp_path):
    from vanistream.sarvam_client import PrismDecision

    orch, client = _make_orch(tmp_path)

    async def _angry_low_noul(_text: str) -> PrismDecision:
        return PrismDecision(0.209, "angry", {"angry": 0.9, "neutral": 0.1}, 2.75, 80.0)

    client.decide_routing = _angry_low_noul
    events = [
        e
        async for e in orch.run_turn_events(
            TurnRequest(text="Bhai 3 week ho gaye, refund escalate karo!", mode="vanistream")
        )
    ]
    prism_evt = next(e for e in events if e["event"] == "prism_decision")
    assert prism_evt["noul_route"] == "flash"
    assert prism_evt["route"] == "pro"
    assert prism_evt["route_reason"] == "emotion_score_rescue"
    assert any(
        str(e.get("segment", "")).startswith("pro_beat_")
        for e in events
        if e["event"] == "audio_segment"
    )

    async def _neutral_low(_text: str) -> PrismDecision:
        return PrismDecision(0.057, "neutral", {"neutral": 0.95}, 0.54, 70.0)

    client.decide_routing = _neutral_low
    events_calm = [
        e
        async for e in orch.run_turn_events(
            TurnRequest(text="Visit kal 11 baje confirm hai kya?", mode="vanistream")
        )
    ]
    prism_calm = next(e for e in events_calm if e["event"] == "prism_decision")
    assert prism_calm["route"] == "flash"
    assert prism_calm["route_reason"] == "neutral_flash"


@pytest.mark.asyncio
async def test_deescalation_tone_and_multiturn_history_forwarding(tmp_path):
    from vanistream.sarvam_client import SarvamClient, resolve_assistant_tone
    from vanistream.server import SynthesizePayload

    # 1. User anger/fear must map to calm de-escalation, never mirrored anger
    angry_tone = resolve_assistant_tone("angry")
    assert "calm" in angry_tone and "never sound angry" in angry_tone
    assert "reassuring" in resolve_assistant_tone("fear")

    # 2. SynthesizePayload keeps only valid user/assistant entries and caps content length
    payload = SynthesizePayload(
        text="बताइए",
        history=[
            {"role": "system", "content": "ignored"},
            {"role": "user", "content": "  Neem Karoli Baba  "},
            {"role": "assistant", "content": "x" * 2500},
            {"role": "user", "content": "   "},
        ],
    )
    assert len(payload.history) == 2
    assert payload.history[0] == {"role": "user", "content": "Neem Karoli Baba"}
    assert len(payload.history[1]["content"]) == 2000

    # 3. Orchestrator forwards history into compose_two_beat_reply
    orch, client = _make_orch(tmp_path)
    seen: dict = {}
    orig_compose = client.compose_two_beat_reply

    async def _spy_compose(**kwargs):
        seen.update(kwargs)
        return await orig_compose(**kwargs)

    client.compose_two_beat_reply = _spy_compose
    _ = [
        e
        async for e in orch.run_turn_events(
            TurnRequest(text="बताइए।", mode="vanistream", history=payload.history)
        )
    ]
    assert seen["history"] == payload.history

    # 4. SarvamClient prompt de-escalates on user anger & includes sanitized history
    captured: dict = {}

    class _FakeResp:
        status_code = 200
        headers = {}

        def json(self):
            return {"choices": [{"message": {"content": '{"opener": "मैं आपकी बात समझ रही हूँ।", "beat2": "आराम से बात करते हैं।"}'}}]}

    class _FakeHTTP:
        async def post(self, _url, json=None, timeout=None):
            captured["payload"] = json
            return _FakeResp()

        async def aclose(self):
            return None

    real_client = SarvamClient(Settings(sarvam_api_key="test-key"))
    real_client._client = _FakeHTTP()
    await real_client.compose_two_beat_reply(
        user_text="आप फिर गुस्सा हो गईं?",
        emotion="angry",
        language_code="hi-IN",
        use_pro_tags=True,
        speaker_gender="female",
        history=[{"role": "system", "content": "inject"}, {"role": "user", "content": "अंताक्षरी खेलो"}],
    )
    msgs = captured["payload"]["messages"]
    assert "never sound angry" in msgs[0]["content"]
    assert "Do NOT use <angry> or <shout>" in msgs[0]["content"]
    assert "NEVER address the user back as 'वाणी जी'" in msgs[0]["content"]
    assert "NEVER start with boilerplate like 'जी बिल्कुल'" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "अंताक्षरी खेलो"}
    assert all(m["role"] != "system" for m in msgs[1:])


@pytest.mark.asyncio
async def test_empty_105b_retry_and_orchestrator_fallback(tmp_path):
    from vanistream.sarvam_client import SarvamClient

    # 1. Transient empty JSON from 105B triggers automatic second attempt
    calls = {"n": 0}

    class _RetryHTTP:
        async def post(self, _url, json=None, timeout=None):
            calls["n"] += 1

            class _Resp:
                status_code = 200
                headers = {}

                def __init__(self, idx: int) -> None:
                    self.idx = idx

                def json(self):
                    if self.idx == 1:
                        return {"choices": [{"message": {"content": '{"opener": "", "beat2": ""}'}}]}
                    return {"choices": [{"message": {"content": '{"opener": "मैं आपकी बात समझ रही हूँ।", "beat2": "आइए आगे बढ़ते हैं।"}'}}]}

            return _Resp(calls["n"])

        async def aclose(self):
            return None

    client = SarvamClient(Settings(sarvam_api_key="test-key"))
    client._client = _RetryHTTP()
    opener, beat2, _ = await client.compose_two_beat_reply(
        user_text="नीम करोली बाबा जी की बात सुनो",
        emotion="neutral",
        language_code="hi-IN",
        use_pro_tags=False,
    )
    assert calls["n"] == 2
    assert opener == "मैं आपकी बात समझ रही हूँ।"
    assert beat2 == "आइए आगे बढ़ते हैं।"

    # 2. Persistent empty 105B reply never finishes silently — speaks safe Flash fallback
    orch, mock_client = _make_orch(tmp_path)

    async def _always_empty(**_kwargs):
        return "", "", 162.0

    mock_client.compose_two_beat_reply = _always_empty
    events = [
        e
        async for e in orch.run_turn_events(TurnRequest(text="बाबा बद्रीधाम में थे।", mode="vanistream"))
    ]
    assert any(e.get("event") == "warning" and e.get("stage") == "llm" for e in events)
    assert any(e.get("event") == "audio_segment" and e.get("segment") == "flash_opener" for e in events)
    done = events[-1]
    assert done["event"] == "turn_complete"
    assert done["telemetry"]["degraded_reason"] == "llm_empty_fallback"


@pytest.mark.asyncio
async def test_untagged_pro_beats_demoted_to_packed_flash_continuation(tmp_path):
    from vanistream.sarvam_client import PrismDecision

    orch, client = _make_orch(tmp_path)

    async def _pro_happy(_text: str) -> PrismDecision:
        return PrismDecision(0.82, "happy", {"happy": 0.9}, 3.1, 80.0)

    async def _untagged_reply(**_kwargs):
        return (
            "पहला वाक्य।",
            "दूसरा वाक्य छोटा है। तीसरा वाक्य भी छोटा है। चौथा वाक्य भी यहीं है।",
            100.0,
        )

    client.decide_routing = _pro_happy
    client.compose_two_beat_reply = _untagged_reply

    events = [
        e
        async for e in orch.run_turn_events(
            TurnRequest(text="मुझे एक अच्छी खबर मिली है!", mode="vanistream")
        )
    ]
    compiled = next(e for e in events if e["event"] == "script_compiled")
    assert compiled["pro_beats"] == []
    assert compiled["demoted_to_flash"] >= 1

    audio_segs = [e for e in events if e["event"] == "audio_segment"]
    assert [s["segment"] for s in audio_segs] == ["flash_opener", "flash_continuation"]
    assert all(s["model"] == orch.settings.flash_model for s in audio_segs)
    done = events[-1]
    assert done["telemetry"]["pro_transport"] == "skipped"

