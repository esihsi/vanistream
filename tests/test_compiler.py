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


def test_validate_codec_rejects_invalid_opus_rate():
    assert validate_codec_sample_rate("wav", 22050) == ("wav", 22050)
    assert validate_codec_sample_rate("opus", 24000) == ("opus", 24000)
    with pytest.raises(ValueError, match="opus"):
        validate_codec_sample_rate("opus", 22050)
