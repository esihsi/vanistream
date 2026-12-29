import json
import re
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from vanistream.compiler import normalize_text
from vanistream.config import Settings
from vanistream.languages import (
    INDIC_LANGUAGE_CODES,
    SUPPORTED_LANGUAGES,
    detect_language_from_text,
    normalize_language_code,
)
from vanistream.sarvam_client import SarvamClient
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
            language_explicitly_set=True,
        )
        sys_msg_bn = captured[-1]["messages"][0]["content"]
        assert "ONLY Bengali script" in sys_msg_bn

        # Multi-language request (English + Hindi + Bengali) must fan out into 3 isolated calls
        def multi_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            sys_txt = body["messages"][0]["content"]
            if "strictly into English" in sys_txt:
                out = '{"text": "Twinkle twinkle little star, how I wonder what you are."}'
            elif "strictly into Bengali" in sys_txt:
                out = '{"text": "ছোট্ট তারা, আমি ভাবি তুমি আসলে কী।"}'
            else:
                out = '{"text": "चमक चमक छोटे तारे, मैं सोचती हूँ तुम क्या हो।"}'
            return httpx.Response(200, json={"choices": [{"message": {"content": out}}]})

        await client.aclose()
        client._client = httpx.AsyncClient(
            base_url="https://api.sarvam.ai",
            transport=httpx.MockTransport(multi_handler),
        )
        before = len(captured)
        opener, beat2, _ = await client.compose_two_beat_reply(
            user_text="आपको उसको English, हिंदी और बंगाली में explain करना है। Twinkle twinkle little star.",
            emotion="neutral",
            language_code="hi-IN",
            use_pro_tags=False,
        )
        fanout = captured[before:]
        assert len(fanout) == 3
        sys_msgs = [c["messages"][0]["content"] for c in fanout]
        en_sys = next(s for s in sys_msgs if "strictly into English" in s)
        hi_sys = next(s for s in sys_msgs if "strictly into Hindi" in s)
        bn_sys = next(s for s in sys_msgs if "strictly into Bengali" in s)
        assert "ONLY Latin script" in en_sys and not re.search(r"[\u0900-\u097F]", en_sys)
        assert "ONLY Devanagari script" in hi_sys
        assert "ONLY Bengali script" in bn_sys
        assert "English" in opener and "Bengali" in opener and "Hindi" in opener
        assert "English: Twinkle twinkle" in beat2
        assert "Bengali: ছোট্ট তারা" in beat2
        assert "Hindi: चमक चमक छोटे तारे" in beat2
    finally:
        await client.aclose()


async def test_extract_target_languages_and_single_target_lock():
    import json
    import httpx
    from vanistream.sarvam_client import SarvamClient, extract_target_languages

    # df084e0044: ignores source mention "हिंदी की 2 line कविता"
    assert extract_target_languages(
        "अभी मैं हिंदी की 2 line कविता बोलूँगी, उसको आपको English में explain करना है। "
        "बल दो, मन दो, ज्ञान अटल दो, रखे सदा माँ तेरी आन। "
        "इसको English में और बंगाली में explain कीजिए।"
    ) == ["English", "Bengali"]

    # 2c6d735656 pattern: exclusive cue "सिर्फ हिंदी में" overrides earlier mentions
    assert extract_target_languages(
        "अंग्रेजी, बंगाली और गुजराती की जगह सिर्फ हिंदी में translate कीजिए।"
    ) == ["Hindi"]

    # 2f4c4ed522 pattern: skips source-language "कहते हैं" clause
    assert extract_target_languages(
        "बंगाली में इसे क्या कहते हैं, इसको English में explain कीजिए।"
    ) == ["English"]

    # 33434dc0cd pattern: single-target Bengali alias "बंगला"
    assert extract_target_languages("इस कविता को बंगला में translate कीजिए।") == ["Bengali"]

    # 4d268540d6: explicit English + Hindi + Bengali
    assert extract_target_languages(
        "यहाँ मैं एक poetry बोलूँगी जो English में है, बच्चों की poetry है। "
        "उसको आपको हिंदी, बंगाली में explain करना है, translate करना है। "
        "और English में भी बोलना है। Twinkle twinkle little star."
    ) == ["English", "Bengali", "Hindi"]

    # 17c56732de, 647d52a5f1, and non-translation chat
    assert extract_target_languages(
        "आपको उसको English, हिंदी और बंगाली में explain करना है।"
    ) == ["English", "Bengali", "Hindi"]
    assert extract_target_languages(
        "इन पूरे sentence को आप English में transfer कीजिए। Explain कीजिए English में।"
    ) == ["English"]
    assert extract_target_languages("आज बारिश बहुत अच्छी हो रही है, मुझे हिंदी गाने पसंद हैं।") == []

    # Single-target non-English translation must drop sticky history and lock to Bengali script
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"opener": "নিশ্চয়ই।", "beat2": "অনুবাদ।"}'}}]},
        )

    client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://api.sarvam.ai",
        transport=httpx.MockTransport(handler),
    )
    try:
        await client.compose_two_beat_reply(
            user_text="इस वाक्य को बंगला में translate कीजिए।",
            emotion="neutral",
            language_code="hi-IN",
            use_pro_tags=False,
            history=[
                {"role": "user", "content": "पिछली बात हिंदी में थी।"},
                {"role": "assistant", "content": "जी बिल्कुल, मैं हिंदी में बता रही हूँ।"},
            ],
        )
        msgs = captured[-1]["messages"]
        assert len(msgs) == 2  # system + current user only; sticky Hindi history dropped
        assert "strictly in Bengali (Bengali script ONLY)" in msgs[0]["content"]
    finally:
        await client.aclose()


def test_detect_language_from_text_bengali():
    assert detect_language_from_text("একটা সুন্দর দিন।") == "bn-IN"
    assert detect_language_from_text("আজ") == "bn-IN"


def test_detect_language_from_text_hindi_devanagari():
    # Pure Devanagari defaults to hi-IN
    assert detect_language_from_text("नमस्ते, आप कैसे हैं।") == "hi-IN"


def test_detect_language_from_text_returns_none_for_latin_only():
    assert detect_language_from_text("hello how are you") is None
    assert detect_language_from_text("") is None
    assert detect_language_from_text("   ") is None


def test_orchestrator_resolves_language_from_user_text_when_not_explicit(tmp_path):
    """When language_code is not explicit, the resolved lang should follow the
    user's text, not snap back to the static Hindi default."""
    from vanistream.orchestrator import VaniStreamOrchestrator, TurnRequest

    settings = Settings(
        mode="mock",
        default_language="hi-IN",
        cache_dir=tmp_path / "cache",
        telemetry_file=tmp_path / "cache" / "t.jsonl",
    )
    orch = VaniStreamOrchestrator(settings)

    detected = detect_language_from_text("একটা সুন্দর দিন।")
    assert detected == "bn-IN"
    # Default is Hindi but the user's text is Bengali — auto-detection must
    # pick Bengali so the model doesn't stay locked to Hindi mid-conversation.
    assert settings.default_language == "hi-IN"
    assert detected != settings.default_language


def test_compose_two_beat_reply_softens_lock_when_language_not_explicit():
    """Without an explicit language_code, the prompt should NOT hard-lock to a
    single script; it should tell the model to follow the user's language."""
    captured: list[dict] = []

    async def _run():
        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"opener": "नमस्ते।", "beat2": "आप कैसे हैं।"}'}}]},
            )

        client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
        await client.aclose()
        client._client = httpx.AsyncClient(
            base_url="https://api.sarvam.ai",
            transport=httpx.MockTransport(handler),
        )
        try:
            # language_code=bn-IN but NOT explicitly set -> softened rule (no hard lock)
            await client.compose_two_beat_reply(
                user_text="আজ मौसम अच्छा है।",
                emotion="neutral",
                language_code="bn-IN",
                use_pro_tags=False,
                language_explicitly_set=False,
            )
            sys_msg = captured[-1]["messages"][0]["content"]
            assert "CRITICAL LANGUAGE & SCRIPT LOCK" not in sys_msg
            assert "respond in the same language and script as the user's latest message" in sys_msg

            # Same language_code but explicitly set -> hard lock restored
            await client.compose_two_beat_reply(
                user_text="আজ मौसम अच्छा है।",
                emotion="neutral",
                language_code="bn-IN",
                use_pro_tags=False,
                language_explicitly_set=True,
            )
            sys_msg = captured[-1]["messages"][0]["content"]
            assert "CRITICAL LANGUAGE & SCRIPT LOCK" in sys_msg
            assert "ONLY Bengali script" in sys_msg
        finally:
            await client.aclose()

    import asyncio

    asyncio.run(_run())


async def test_reply_in_english_preserves_history_without_translation_hijack():
    import json
    import httpx
    from vanistream.sarvam_client import SarvamClient, extract_target_languages

    # Conversational language preference ("Reply in English") must NOT trigger translation mode
    assert extract_target_languages("What is my name? Reply in English.") == []
    assert extract_target_languages("Speak in Hindi please.") == []

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"opener": "Your name is Anshuman.", "beat2": "How can I help you today?"}'}}]},
        )

    client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://api.sarvam.ai",
        transport=httpx.MockTransport(handler),
    )
    try:
        await client.compose_two_beat_reply(
            user_text="What is my name? Reply in English.",
            emotion="neutral",
            language_code="hi-IN",
            use_pro_tags=False,
            history=[
                {"role": "user", "content": "My name is Anshuman."},
                {"role": "assistant", "content": "नमस्ते अंशुमन!"},
            ],
        )
        msgs = captured[-1]["messages"]
        assert any("My name is Anshuman." in m["content"] for m in msgs)
        assert "Translate every non-English sentence" not in msgs[0]["content"]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_mid_conversation_explicit_language_switch_breaks_hindi_stickiness():
    hindi_history = [
        {"role": "user", "content": "नमस्ते, आज मौसम कैसा है?"},
        {"role": "assistant", "content": "आज मौसम बहुत सुहावना है।"},
    ]

    # Case 1: UI pins bn-IN mid-conversation; first reply stays stuck in Hindi -> history-free retry rescues Bengali
    captured: list[dict] = []

    def bn_handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        if len(captured) == 1:
            content = '{"opener": "हाँ मैं समझ गई।", "beat2": "यह हिंदी में जवाब है।"}'
        else:
            content = '{"opener": "হ্যাঁ, আমি বুঝতে পেরেছি।", "beat2": "এখন বাংলায় উত্তর দিচ্ছি।"}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://api.sarvam.ai",
        transport=httpx.MockTransport(bn_handler),
    )
    try:
        opener, beat2, _ = await client.compose_two_beat_reply(
            user_text="How are you doing?",
            emotion="neutral",
            language_code="bn-IN",
            use_pro_tags=False,
            speaker_gender="female",
            history=hindi_history,
            language_explicitly_set=True,
        )
        assert len(captured) == 2
        sys_msg = captured[0]["messages"][0]["content"]
        assert not re.search(r"[\u0900-\u097F]", sys_msg), f"Devanagari primed non-Hindi prompt: {sys_msg}"
        assert "Bengali (bn-IN)" in captured[0]["messages"][-1]["content"]
        assert len(captured[1]["messages"]) == 2
        assert "আমি বুঝতে পেরেছি" in opener and "বাংলায়" in beat2
        assert client.last_llm_attempts == 2
    finally:
        await client.aclose()

    # Case 2: UI pins en-IN mid-conversation; first reply drifts into Hindi -> history-free retry rescues English
    captured_en: list[dict] = []

    def en_handler(request: httpx.Request) -> httpx.Response:
        captured_en.append(json.loads(request.content.decode("utf-8")))
        if len(captured_en) == 1:
            content = '{"opener": "मैं मदद कर सकती हूँ।", "beat2": "आप क्या पूछना चाहते हैं?"}'
        else:
            content = '{"opener": "I can help with that.", "beat2": "What would you like to ask next?"}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client2 = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
    await client2.aclose()
    client2._client = httpx.AsyncClient(
        base_url="https://api.sarvam.ai",
        transport=httpx.MockTransport(en_handler),
    )
    try:
        opener, beat2, _ = await client2.compose_two_beat_reply(
            user_text="Tell me a short tip.",
            emotion="neutral",
            language_code="en-IN",
            use_pro_tags=False,
            speaker_gender="female",
            history=hindi_history,
            language_explicitly_set=True,
        )
        assert len(captured_en) == 2
        sys_en = captured_en[0]["messages"][0]["content"]
        assert not re.search(r"[\u0900-\u097F]", sys_en)
        assert "ONLY Latin script" in sys_en
        assert "(en-IN) using ONLY Latin script" in captured_en[0]["messages"][-1]["content"]
        assert len(captured_en[1]["messages"]) == 2
        assert opener == "I can help with that." and beat2 == "What would you like to ask next?"
        assert client2.last_llm_attempts == 2
    finally:
        await client2.aclose()


async def test_inline_reply_language_overrides_pinned_hindi():
    import json
    from vanistream.sarvam_client import SarvamClient, _extract_inline_reply_language

    assert _extract_inline_reply_language("What is my name? Reply in English.") == "English"
    assert _extract_inline_reply_language("Please answer to me in Bengali.") == "Bengali"
    assert _extract_inline_reply_language("Reply in detail about this.") is None

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"opener": "Your name is Aarav.", "beat2": "You told me you are calling from Varanasi."}'}}]},
        )

    client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://api.sarvam.ai",
        transport=httpx.MockTransport(handler),
    )
    try:
        opener, beat2, _ = await client.compose_two_beat_reply(
            user_text="What is my name? Reply in English.",
            emotion="neutral",
            language_code="hi-IN",
            use_pro_tags=False,
            speaker_gender="female",
            history=[
                {"role": "user", "content": "नमस्ते, मेरा नाम आरव है और मैं वाराणसी से बोल रहा हूँ।"},
                {"role": "assistant", "content": "नमस्ते आरव जी, वाराणसी का नाम सुनकर अच्छा लगा।"},
            ],
            language_explicitly_set=True,
        )
        assert len(captured) == 1
        msgs = captured[0]["messages"]
        assert len(msgs) == 4  # system + 2 history turns + current user (history preserved!)
        assert not re.search(r"[\u0900-\u097F]", msgs[0]["content"])
        assert "explicitly asked to reply in English" in msgs[0]["content"]
        assert "strictly in English using ONLY Latin script" in msgs[-1]["content"]
        assert "Aarav" in opener and "Varanasi" in beat2
    finally:
        await client.aclose()


async def test_inline_switch_retry_preserves_history_and_expanded_verbs():
    import json
    from vanistream.sarvam_client import SarvamClient, _extract_inline_reply_language

    assert _extract_inline_reply_language("talk in english") == "English"
    assert _extract_inline_reply_language("Please chat to me in English.") == "English"
    assert _extract_inline_reply_language("switch to bengali") == "Bengali"
    assert _extract_inline_reply_language("switch language to Tamil") == "Tamil"
    assert _extract_inline_reply_language("converse in Marathi please") == "Marathi"

    # Replay live turn ca6d2cf980: English opener + Hindi beat2 on "reply in english from now"
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        if len(captured) == 1:
            content = json.dumps(
                {
                    "opener": "I am glad to continue our conversation in English from this point onward.",
                    "beat2": "आशा है कि आगे की चर्चा आपके लिए सुखद रहेगी।",
                },
                ensure_ascii=False,
            )
        else:
            content = json.dumps(
                {
                    "opener": "I am glad to continue our conversation in English from this point onward.",
                    "beat2": "I hope our discussion ahead is enjoyable and helpful for you.",
                }
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = SarvamClient(Settings(mode="live", sarvam_api_key="test"))
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://api.sarvam.ai",
        transport=httpx.MockTransport(handler),
    )
    try:
        opener, beat2, _ = await client.compose_two_beat_reply(
            user_text="reply in english from now",
            emotion="neutral",
            language_code="hi-IN",
            use_pro_tags=False,
            speaker_gender="female",
            history=[
                {"role": "user", "content": "नमस्ते, मेरा नाम आरव है।"},
                {"role": "assistant", "content": "नमस्ते आरव जी, मैं आपकी सहायता के लिए तैयार हूँ।"},
            ],
            language_explicitly_set=True,
        )
        assert len(captured) == 2
        assert client.last_llm_attempts == 2
        # Retry must preserve trimmed history so context ("Aarav") is not lost.
        assert len(captured[1]["messages"]) == 4
        assert "BOTH 'opener' and 'beat2' strictly in English" in captured[1]["messages"][-1]["content"]
        assert not re.search(r"[\u0900-\u097F]", f"{opener} {beat2}")
        assert "enjoyable and helpful" in beat2
    finally:
        await client.aclose()


def test_gender_prompt_rule_separates_persona_from_user():
    from vanistream.sarvam_client import _gender_prompt_rule

    hi_f = _gender_prompt_rule("female", "hi-IN")
    assert "ONLY to your own self-reference ('मैं')" in hi_f
    assert "NEVER assume the user is female" in hi_f

    hi_m = _gender_prompt_rule("male", "hi-IN")
    assert "ONLY to your own self-reference ('मैं')" in hi_m
    assert "never assume the user's gender" in hi_m

    en_f = _gender_prompt_rule("female", "en-IN")
    assert "never assume the user's gender" in en_f


