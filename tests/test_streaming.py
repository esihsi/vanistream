import asyncio
import base64

import httpx

from tests.test_orchestrator import _make_orch
from vanistream.config import Settings
from vanistream.dsp import WavPCMStream, generate_demo_wav
from vanistream.orchestrator import TurnRequest
from vanistream.sarvam_client import SarvamAPIError, SarvamClient

SCRIPT = "नमस्ते दोस्तों। <happy>आज का दिन बहुत अच्छा है और मौसम भी कमाल का है!</happy>"


def test_pcm_stream_handles_any_chunk_boundary():
    wav = generate_demo_wav("one two three")
    for size in (1, 7, 44, 1000):
        parser = WavPCMStream()
        pcm = b"".join(parser.feed(wav[i : i + size]) for i in range(0, len(wav), size))
        assert pcm == wav[44:] and parser.sample_rate == 22050


async def test_real_client_hands_over_chunks(tmp_path):
    async def body():
        yield b"ab"
        yield b"cd"

    client = SarvamClient(Settings(sarvam_api_key="k"))
    client._client = httpx.AsyncClient(
        base_url="http://x", transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body()))
    )
    got = []
    res = await client.tts_stream(
        text="t", model="m", speaker="s", language_code="hi-IN", on_chunk=got.append
    )
    assert got == [b"ab", b"cd"] and res.audio_bytes == b"abcd"


async def test_chunks_arrive_before_segment_and_rebuild_it(tmp_path):
    orch, _ = _make_orch(tmp_path)
    events = [e async for e in orch.run_turn_events(TurnRequest(text=SCRIPT, direct_script=True))]
    for seg in (e for e in events if e["event"] == "audio_segment"):
        chunks = [e for e in events if e["event"] == "audio_chunk" and e["index"] == seg["index"]]
        assert seg["streamed"] and events.index(chunks[0]) < events.index(seg)
        pcm = b"".join(base64.b64decode(c["pcm_b64"]) for c in chunks)
        assert pcm == base64.b64decode(seg["audio_b64"])[44:]
    order = [e["index"] for e in events if e["event"] == "audio_chunk"]
    assert order == sorted(order) and set(order) == {0, 1}


async def test_failure_after_audio_started_does_not_replay(tmp_path):
    orch, client = _make_orch(tmp_path)
    real = client.tts_stream

    async def flaky(**kw):
        if "pro" not in kw["model"]:
            return await real(**kw)
        kw["on_chunk"](generate_demo_wav("a b c d")[:20000])
        raise SarvamAPIError("cut", status_code=503)

    client.tts_stream = flaky
    events = [e async for e in orch.run_turn_events(TurnRequest(text=SCRIPT, direct_script=True))]
    assert not any(e.get("segment") == "flash_fallback" for e in events)
    assert any(e["event"] == "error" for e in events) and events[-1]["event"] == "turn_complete"
