import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vanistream.compiler import normalize_text
from vanistream.config import Settings
from vanistream.languages import INDIC_LANGUAGE_CODES, SUPPORTED_LANGUAGES, normalize_language_code
from vanistream.server import create_app


def test_10_indic_languages_and_odia_alias():
    assert len(INDIC_LANGUAGE_CODES) == 10
    assert len(SUPPORTED_LANGUAGES) == 11
    assert "od-IN" in INDIC_LANGUAGE_CODES
    assert normalize_language_code("or-IN") == "od-IN"
    assert normalize_language_code("ta-in") == "ta-IN"
    with pytest.raises(ValueError, match="Unsupported language_code"):
        normalize_language_code("xx-ZZ")


def test_localized_currency_and_entity_normalization():
    hi, _ = normalize_text("On 3/11 in Varanasi ₹1,250", language_code="hi-IN", localized_currency=True)
    assert "वाराणसी" in hi and "1250 रुपये" in hi

    bn, _ = normalize_text("On 3/11 in Kolkata ₹1,250", language_code="bn-IN", localized_currency=True)
    assert "কলকাতা" in bn and "1250 টাকা" in bn

    ta, _ = normalize_text("On 3/11 in Chennai ₹1,250", language_code="ta-IN", localized_currency=True)
    assert "சென்னை" in ta and "1250 ரூபாய்" in ta

    od, _ = normalize_text("On 3/11 in Kolkata ₹1,250", language_code="od-IN", localized_currency=True)
    assert "କୋଲକାତା" in od and "1250 ଟଙ୍କା" in od


def test_languages_api_odia_alias_and_bug_report_bundle(tmp_path):
    settings = Settings(
        mode="mock",
        cache_dir=tmp_path / "cache",
        telemetry_file=tmp_path / "cache" / "telemetry.jsonl",
    )
    client = TestClient(create_app(settings))

    h = client.get("/api/health").json()
    assert len(h["supported_languages"]) == 11
    assert "od-IN" in h["supported_languages"]

    langs = client.get("/api/languages")
    assert langs.status_code == 200
    assert len(langs.json()["languages"]) == 11

    # Reject unknown language codes
    bad = client.post("/api/synthesize/stream", json={"text": "hello", "language_code": "xx-ZZ"})
    assert bad.status_code == 422

    # Accept or-IN alias and normalize to od-IN cleanly
    ok = client.post(
        "/api/synthesize/stream",
        json={"text": "<whisper>test</whisper>", "language_code": "or-IN", "direct_script": True},
    )
    assert ok.status_code == 200
    assert "data: " in ok.text

    bundle = client.get("/api/bug-report.json")
    assert bundle.status_code == 200
    data = bundle.json()
    assert data["schema"] == "vanistream.bug_report.v1"
    assert data["summary"]["total_turns"] >= 1
    assert "pro" in data["models"]


def test_multilang_probe_dry_run(tmp_path):
    out_dir = tmp_path / "probe"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/multilang_probe.py",
            "--dry-run",
            "--languages",
            "hi-IN,bn-IN,ta-IN,or-IN",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "od-IN" in proc.stdout
    results_file = next(out_dir.rglob("results.json"))
    report_file = next(out_dir.rglob("report.md"))
    payload = json.loads(results_file.read_text(encoding="utf-8"))
    assert payload["meta"]["languages"] == ["hi-IN", "bn-IN", "ta-IN", "od-IN"]
    assert payload["meta"]["errors"] == 0
    assert len(payload["rows"]) == 12  # 4 languages * 3 cases
    assert "10-Language Bulbul v4 Probe Report" in report_file.read_text(encoding="utf-8")


def test_localized_empty_fallbacks_and_script_mix_detector():
    from vanistream.languages import detect_mixed_indic_scripts, get_empty_fallback_text

    # Every supported language gets a non-empty localized fallback (Marathi must NOT fall back to English)
    for spec in SUPPORTED_LANGUAGES:
        fb = get_empty_fallback_text(spec.code)
        assert fb and isinstance(fb, str)
    assert "माफ" in get_empty_fallback_text("mr-IN")
    assert "ক্ষমা" not in get_empty_fallback_text("mr-IN")
    assert "କ୍ଷମା" in get_empty_fallback_text("or-IN")  # alias -> od-IN
    assert "Sorry" in get_empty_fallback_text("en-IN")

    # Clean single-script Indic sentences with shared Indic danda (।) must NOT trigger
    clean_pa, spliced_pa = detect_mixed_indic_scripts("ਤੁਹਾਡੀ ਗੱਲ ਸੁਣ ਕੇ ਖੁਸ਼ ਹੋਈ।")
    assert clean_pa == ["Gurmukhi"] and spliced_pa == []
    clean_bn, spliced_bn = detect_mixed_indic_scripts("আমি এখন বাংলা কথা বলছি।")
    assert clean_bn == ["Bengali"] and spliced_bn == []

    # Exact Dec 27 turn c5a34bcddd 4-script chimera + mid-word splice must be caught
    scripts, spliced = detect_mixed_indic_scripts(
        "আপনার এই স্বপ্ন সত্যি হওয়ার কথা শুনে મારું ହୃଦୟ আনন্দে ತುಂಬি উঠেছে।"
    )
    assert set(scripts) == {"Bengali", "Gujarati", "Odia", "Kannada"}
    assert "ತುಂಬি" in spliced

    scripts2, spliced2 = detect_mixed_indic_scripts("দিলওয়ালে दुल्हनিয়া লে जायेंगे এর গান।")
    assert set(scripts2) == {"Bengali", "Devanagari"}
    assert "दुल्हनিয়া" in spliced2


async def test_english_translation_override_prompt():
    import json
    import re
    import httpx
    from vanistream.sarvam_client import SarvamClient

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"opener": "Sure.", "beat2": "Here it is."}'}}]},
        )

    client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://api.sarvam.ai",
        transport=httpx.MockTransport(handler),
    )
    try:
        # Must use zero-Devanagari pure-English prompt on translate AND ASR synonym 'transfer'
        for prompt in (
            "आपको English में translate करना होगा। तुम कैसे हो?",
            "इन पूरे sentence को आप English में transfer कीजिए।",
            "Explain कीजिए English में।",
        ):
            await client.compose_two_beat_reply(
                user_text=prompt,
                emotion="neutral",
                language_code="hi-IN",
                use_pro_tags=False,
            )
            sys_msg_en = captured[-1]["messages"][0]["content"]
            assert "strictly in English" in sys_msg_en
            assert not re.search(r"[\u0900-\u097F]", sys_msg_en), f"Devanagari leaked into English override: {sys_msg_en}"

        await client.compose_two_beat_reply(
            user_text="आज मौसम अच्छा है।",
            emotion="neutral",
            language_code="bn-IN",
            use_pro_tags=False,
        )
        sys_msg_bn = captured[-1]["messages"][0]["content"]
        assert "ONLY Bengali script" in sys_msg_bn

        # Multi-language request (English + Hindi + Bengali) must NOT lock to Latin script ONLY
        await client.compose_two_beat_reply(
            user_text="आपको उसको English, हिंदी और बंगाली में explain करना है। Ferry me across the water.",
            emotion="neutral",
            language_code="hi-IN",
            use_pro_tags=False,
        )
        sys_msg_multi = captured[-1]["messages"][0]["content"]
        assert "MULTIPLE languages" in sys_msg_multi
        assert "Bengali" in sys_msg_multi and "Hindi" in sys_msg_multi and "English" in sys_msg_multi
        assert "Latin script ONLY" not in sys_msg_multi
    finally:
        await client.aclose()


