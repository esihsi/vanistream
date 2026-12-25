import asyncio

from tests.test_orchestrator import _make_orch
from vanistream.compiler import normalize_text, split_flash_and_pro_beats
from vanistream.orchestrator import TurnRequest


async def _events(orch, **kw):
    return [e async for e in orch.run_turn_events(TurnRequest(**kw))]


def test_fractions_are_not_dates():
    assert normalize_text("open 24/7, add 3/4 cup")[0] == "open 24/7, add 3/4 cup"
    assert normalize_text("₹5 lakh")[0] == "5 lakh rupees"


def test_tags_survive_splitting():
    opener, beats = split_flash_and_pro_beats("<whisper>एक। दो।</whisper>")
    assert opener.text == "एक।"
    assert [b.text for b in beats] == ["<whisper>दो।</whisper>"]
    opener, beats = split_flash_and_pro_beats("<whisper>कोई है</whisper>")
    assert (opener.text, [b.text for b in beats]) == ("", ["<whisper>कोई है</whisper>"])


async def test_raw_pro_speaks_whole_script(tmp_path):
    orch, _ = _make_orch(tmp_path)
    events = await _events(orch, text="One. Two. Three.", mode="raw_pro", direct_script=True)
    assert [e["text"] for e in events if e["event"] == "audio_segment"] == ["One. Two. Three."]


async def test_llm_failure_ends_stream_cleanly(tmp_path):
    orch, client = _make_orch(tmp_path)

    async def boom(**_):
        raise RuntimeError("network")

    client.compose_two_beat_reply = boom
    events = await _events(orch, text="hi")
    assert [e["event"] for e in events][-2:] == ["error", "turn_complete"]


async def test_barge_in_during_llm_stops_synthesis(tmp_path):
    orch, _ = _make_orch(tmp_path)
    run = asyncio.create_task(_events(orch, text="story secret!", turn_id="t"))
    await asyncio.sleep(0.08)
    assert orch.cancel_turn("t") == 1
    events = await run
    assert not any(e["event"] == "audio_segment" for e in events)
    assert events[-1]["telemetry"]["cancelled"]
