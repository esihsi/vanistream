import pytest

from vanistream.compiler import (
    compile_script,
    extract_tags,
    normalize_text,
    split_flash_and_pro_beats,
    split_sentences,
    strip_tags,
    validate_codec_sample_rate,
)


def test_normalize_dates_currency_and_entities():
    text = "Meeting on 3/11 in Varanasi for ₹1,250."
    out, changes = normalize_text(text, language_code="hi-IN")
    assert "3 November" in out
    assert "1250 rupees" in out
    assert "वाराणसी" in out
    assert len(changes) == 3


def test_split_sentences_supports_indic_danda():
    parts = split_sentences("नमस्ते दोस्त। आज क्या प्लान है? चलो चलते हैं!")
    assert len(parts) == 3
    assert parts[0].endswith("।")


def test_compile_script_respects_max_chars():
    long_text = " ".join(["यह एक लंबा वाक्य है जो परीक्षण के लिए बनाया गया है,"] * 20)
    chunks = compile_script(long_text, max_chars=180)
    assert len(chunks) > 1
    assert all(len(c.text) <= 180 for c in chunks)


def test_tag_extraction_and_strip():
    text = "<whisper>चुप रहो</whisper> [CRY] <unknown_tag>test</unknown_tag>"
    known, unknown = extract_tags(text)
    assert "whisper" in known
    assert "CRY" in known
    assert unknown == ["unknown_tag"]
    assert strip_tags(text) == "चुप रहो test"


def test_split_flash_and_pro_beats_strips_opener_tags():
    raw = "<happy>सुनो यार, आज एक कमाल की बात हुई!</happy> <whisper>किसी को बताना मत...</whisper> [LAUGH]"
    opener, pro_beats = split_flash_and_pro_beats(raw)
    assert "<" not in opener.text and "[" not in opener.text
    assert len(pro_beats) == 1
    assert "<whisper>" in pro_beats[0].text
    assert pro_beats[0].is_high_variance is True
    assert pro_beats[0].has_multi_emotion_shift is False

    stacked = compile_script("<whisper>धीरे बोलो</whisper> <angry>अब बहुत हो गया!</angry>")
    assert len(stacked) == 1
    assert stacked[0].has_multi_emotion_shift is True

    # Auto-isolation splits stacked whisper + angry into separate single-emotion Pro calls
    iso_opener, iso_pro = split_flash_and_pro_beats(
        "सुनो यार। <whisper>पहले मैंने चुपचाप सुना...</whisper> [SIGH] <angry>अब झूठ मत बोलो!</angry>"
    )
    assert "<" not in iso_opener.text
    assert len(iso_pro) == 2
    assert iso_pro[0].tags == ["whisper"]
    assert iso_pro[1].tags == ["SIGH", "angry"]
    assert all(not b.has_multi_emotion_shift for b in iso_pro)


def test_validate_codec_rejects_invalid_opus_rate():
    assert validate_codec_sample_rate("wav", 22050) == ("wav", 22050)
    assert validate_codec_sample_rate("opus", 24000) == ("opus", 24000)
    with pytest.raises(ValueError, match="opus"):
        validate_codec_sample_rate("opus", 22050)


def test_dominant_emotion_and_nested_conflict_lint():
    from vanistream.compiler import detect_nested_emotion_conflicts, dominant_emotion

    nested = "<whisper><fear>कोई देख रहा है।</fear></whisper>"
    assert dominant_emotion(nested) == "fear"
    conflicts = detect_nested_emotion_conflicts(nested)
    assert len(conflicts) == 1
    assert "<whisper>" in conflicts[0] and "<fear>" in conflicts[0]

    clean = "<whisper>चुप रहो</whisper> [SIGH]"
    assert dominant_emotion(clean) == "whisper"
    assert detect_nested_emotion_conflicts(clean) == []

    # Repeated already-open tags from LLM output collapse to a single balanced span
    spam = "<fear><whisper><fear><whisper>[SIGH] <whisper>मैं <whisper>वहां <whisper>जाती।</whisper></fear>"
    chunks = compile_script(spam)
    assert len(chunks) == 1
    assert chunks[0].text.count("<whisper>") == 1
    assert chunks[0].text.count("</whisper>") == 1
    assert chunks[0].text.count("<fear>") == 1
    assert chunks[0].text.count("</fear>") == 1

    # Malformed angle-bracket sound tags normalize to [TAG] and drop closing </tag>
    norm_chunks = compile_script("<whisper><sigh>उस पुराने मंदिर में आवाज़ें थीं।</sigh></whisper>")
    assert len(norm_chunks) == 1
    assert "[SIGH]" in norm_chunks[0].text
    assert "<sigh>" not in norm_chunks[0].text.lower()
    assert "</sigh>" not in norm_chunks[0].text.lower()
    assert "SIGH" in norm_chunks[0].tags


def test_flatten_conflicting_emotions_handles_findings_6_8_9():
    from vanistream.compiler import compile_script, flatten_conflicting_emotions

    # Finding 6: cleanly nested pair -> innermost wins
    f6, w6 = flatten_conflicting_emotions("<whisper><fear>कोई देख रहा है।</fear></whisper>")
    assert w6 == "fear"
    assert f6 == "<fear>कोई देख रहा है।</fear>"

    # Finding 8: angle-bracket <sigh> normalized + cross-closed tags flattened cleanly
    raw8 = "<whisper><fear><sigh>उस <happy>पुराने मंदिर में कुछ अजीब आवाज़ें आ रही थीं।</whisper> </happy></sigh></fear>"
    compiled8 = compile_script(raw8)[0].text
    f8, w8 = flatten_conflicting_emotions(compiled8)
    assert w8 == "happy"
    assert f8.startswith("<happy>") and f8.endswith("</happy>")
    assert "[SIGH]" in f8
    assert f8.count("<") == 2  # exactly one open and one close emotion tag

    # Finding 9: 4-way cross-closed tangle; <sad> only wrapped [SIGH], so <shout> wins spoken text
    raw9 = "<whisper>अचानक <fear>कोई <shout>चीखता हुआ <sad>[SIGH]</whisper> </sad></shout></fear>"
    f9, w9 = flatten_conflicting_emotions(raw9)
    assert w9 == "shout"
    assert f9 == "<shout>अचानक कोई चीखता हुआ [SIGH]</shout>"

    # Clean single-emotion line passes through untouched
    clean = "<angry>अब मुझसे झूठ मत बोलो!</angry>"
    fc, wc = flatten_conflicting_emotions(clean)
    assert wc is None and fc == clean


def test_split_sentences_preserves_abbreviations():
    hindi = "भोजपुरी साहित्य बहुत समृद्ध है, इसमें पद्मश्री डॉ. भिखारी ठाकुर और श्री. शर्मा का योगदान अद्भुत है। आगे बढ़िए।"
    assert split_sentences(hindi) == [
        "भोजपुरी साहित्य बहुत समृद्ध है, इसमें पद्मश्री डॉ. भिखारी ठाकुर और श्री. शर्मा का योगदान अद्भुत है।",
        "आगे बढ़िए।",
    ]
    english = "<happy>Dr. Rao met Ms. Iyer for Rs. 500.</happy> She said no. Let's celebrate!"
    assert split_sentences(english) == [
        "<happy>Dr. Rao met Ms. Iyer for Rs. 500.</happy>",
        "She said no.",
        "Let's celebrate!",
    ]


def test_empty_emotion_wrappers_stripped():
    out, changes = normalize_text("<happy></happy> उन मीठी यादों को संजोकर रखना बहुत सुकून भरा है।")
    assert out == "उन मीठी यादों को संजोकर रखना बहुत सुकून भरा है।"
    assert any("removed" in c for c in changes)

    nested, _ = normalize_text("  <fear><happy>   </happy></fear>  अब ठीक है।")
    assert nested == "अब ठीक है।"

    chunks = compile_script("  <happy></happy> अब आप खुद को सुरक्षित महसूस कर सकती हैं।")
    assert len(chunks) == 1
    assert chunks[0].text == "अब आप खुद को सुरक्षित महसूस कर सकती हैं।"
    assert chunks[0].tags == []


def test_split_sentences_supports_urdu_punctuation():
    urdu = "پیسہ درختوں پر نہیں اگتا، اس لیے خرچ میں احتیاط برتنا بہت ضروری ہے۔ میں آپ کی بجٹ سازی اور بچت میں مدد کرنے کے لیے حاضر ہوں۔ بتائیے آپ کو کس طرح کی رہنمائی چاہیے؟"
    parts = split_sentences(urdu)
    assert len(parts) == 3
    assert parts[0].endswith("۔")
    assert parts[1].endswith("۔")
    assert parts[2].endswith("؟")


def test_split_flash_and_pro_beats_packs_compatible_continuations():
    # Adjacent untagged sentences pack up to max_pro_chars instead of firing 1 TTS call per sentence
    many_plain = "पहला वाक्य है। दूसरा वाक्य छोटा है। तीसरा वाक्य भी छोटा है। चौथा वाक्य भी यहीं है।"
    opener, beats = split_flash_and_pro_beats(many_plain, max_pro_chars=480)
    assert opener.text == "पहला वाक्य है।"
    assert len(beats) == 1
    assert "दूसरा वाक्य" in beats[0].text and "चौथा वाक्य" in beats[0].text

    # Same-emotion adjacent sentences merge cleanly while distinct emotions stay isolated
    same_and_diff = (
        "सुनो यार। "
        "<whisper>धीरे बोलो।</whisper> "
        "<whisper>कोई सुन लेगा।</whisper> "
        "<angry>अब बस करो!</angry>"
    )
    opener2, beats2 = split_flash_and_pro_beats(same_and_diff, max_pro_chars=480)
    assert opener2.text == "सुनो यार।"
    assert len(beats2) == 2
    assert beats2[0].text == "<whisper>धीरे बोलो। कोई सुन लेगा।</whisper>"
    assert beats2[0].tags == ["whisper"]
    assert beats2[1].text == "<angry>अब बस करो!</angry>"
    assert beats2[1].tags == ["angry"]

    # Packing still respects max_pro_chars ceiling
    opener3, beats3 = split_flash_and_pro_beats(many_plain, max_pro_chars=55)
    assert opener3.text == "पहला वाक्य है।"
    assert len(beats3) >= 2
    assert all(len(b.text) <= 55 for b in beats3)


