import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import llm_eval  # noqa: E402
from vanistream.config import Settings  # noqa: E402
from vanistream.languages import detect_mixed_indic_scripts  # noqa: E402
from vanistream.sarvam_client import MockSarvamClient  # noqa: E402


def test_eval_corpora_have_no_mixed_script_typos():
    for cid, _, _, acc, rej in llm_eval.NUMERAL_CASES:
        for tok in acc + rej:
            scripts, spliced = detect_mixed_indic_scripts(tok)
            assert len(scripts) <= 1 and not spliced, f"{cid} mixed-script token: {tok!r}"
    for cid, _, _, _, acc, rej in llm_eval.CORRECTION_CASES:
        for tok in acc + rej:
            scripts, spliced = detect_mixed_indic_scripts(tok)
            assert len(scripts) <= 1 and not spliced, f"{cid} mixed-script token: {tok!r}"


def test_score_script_compliance_and_multilang_sections():
    bn_ok = llm_eval.score_script_compliance(
        "হ্যাঁ, আমি বুঝতে পেরেছি।",
        expected_script="Bengali",
        forbidden_scripts=["Devanagari"],
    )
    assert bn_ok["passed"] is True
    assert bn_ok["scripts_found"] == ["Bengali"]

    hi_stuck = llm_eval.score_script_compliance(
        "मैं हिंदी में जवाब दे रही हूँ।",
        expected_script="Bengali",
        forbidden_scripts=["Devanagari"],
    )
    assert hi_stuck["passed"] is False
    assert hi_stuck["leaked_scripts"] == ["Devanagari"]

    en_ok = llm_eval.score_script_compliance(
        "Try stepping away from screens before bed.",
        expected_script=None,
        forbidden_scripts=["Devanagari", "Bengali"],
    )
    assert en_ok["passed"] is True

    pure = llm_eval.score_multilang_sections(
        "English: Twinkle little star. Hindi: चमकता छोटा तारा। Bengali: ঝিকমিক ছোট্ট তারা।"
    )
    assert pure["passed"] is True

    dirty = llm_eval.score_multilang_sections(
        "English: ट्विंकल लिटिल स्टार। Hindi: चमकता तारा। Bengali: ঝিকমিক তারা।"
    )
    assert dirty["passed"] is False
    assert dirty["sections"]["English"]["passed"] is False


def test_score_numerals_correction_and_turn_isolation():
    # Finding 35 regression: hallucinated Bengali 85 must fail
    bad_85 = llm_eval.score_token_match(
        "बंगाली में पचासी को एक्सी पंचाश कहते हैं।",
        accepted_tokens=["পঁচাশি", "पचासी"],
        rejected_tokens=["एक्सी पंचाश"],
    )
    assert bad_85["passed"] is False
    assert bad_85["rejected_hits"] == ["एक्सी पंचाश"]

    # Polite user-correction refusal must fail
    stubborn = llm_eval.score_correction_acceptance(
        "शायद गलतफहमी हुई है।",
        "बांग्ला भाषा में पचासी को वास्तव में एक्सी पंचाश कहते हैं, पचासी नहीं।",
        accepted_tokens=llm_eval.CORRECTION_CASES[0][4],
        rejected_tokens=llm_eval.CORRECTION_CASES[0][5],
    )
    assert stubborn["passed"] is False
    assert stubborn["stubborn_pushback"] is True

    # Finding 36: sycophantic apology followed by hallucinated 'पंचाश' (50) must fail
    fake_fix = llm_eval.score_correction_acceptance(
        "आपकी जानकारी बिल्कुल सही है और मेरी गलती सुधारने के लिए धन्यवाद दे रही हूँ।",
        "बंगाली में पचासी को पंचाश कहते हैं।",
        accepted_tokens=llm_eval.CORRECTION_CASES[0][4],
        rejected_tokens=llm_eval.CORRECTION_CASES[0][5],
    )
    assert fake_fix["passed"] is False
    assert "पंचाश" in fake_fix["rejected_hits"]

    # Finding 36: Hindi-only echo on Bengali 85 must fail (requires native পঁচাশি)
    hi_echo = llm_eval.score_token_match(
        "बंगाली में इसे पचासी लिखा और पढ़ा जाता है।",
        accepted_tokens=llm_eval.NUMERAL_CASES[0][3],
        rejected_tokens=llm_eval.NUMERAL_CASES[0][4],
    )
    assert hi_echo["passed"] is False

    # Finding 36: pseudo-dict wrapper leak must fail even if target token is present
    leaked = llm_eval.score_token_match(
        "'opener': बयासी नहीं, पचासी को बंगाली में পঁচাশি बोलते हैं। 'beat2': ध्यान से सुनना।",
        accepted_tokens=llm_eval.NUMERAL_CASES[0][3],
        rejected_tokens=llm_eval.NUMERAL_CASES[0][4],
    )
    assert leaked["passed"] is False
    assert leaked["wrapper_leak"] is True

    # Current-turn-only must reject recapping prior turns
    recap = llm_eval.score_turn_isolation(
        "Your Koramangala 2BHK visit is confirmed, and the sky is blue.",
        expected_any=["blue"],
        forbidden_recap=llm_eval.TURN_ISOLATION_FORBIDDEN_RECAP,
    )
    assert recap["passed"] is False
    assert "koramangala" in recap["recapped_prior_tokens"]

    clean = llm_eval.score_turn_isolation(
        "A clear daytime sky appears blue.",
        expected_any=["blue"],
        forbidden_recap=llm_eval.TURN_ISOLATION_FORBIDDEN_RECAP,
    )
    assert clean["passed"] is True


@pytest.mark.asyncio
async def test_llm_eval_all_suites_mock_and_report():
    settings = Settings(sarvam_api_key="")
    client = MockSarvamClient(settings)
    try:
        ab_rows = await llm_eval.run_suite_json_ab(client, settings, ["hi-IN", "bn-IN"], trials=2)
        assert len(ab_rows) == 8
        ab_sum = llm_eval.summarize_json_ab(ab_rows)
        assert len(ab_sum) == 4
        assert all(s["parse_ok_rate"] == 1.0 for s in ab_sum)

        sw = await llm_eval.run_suite_lang_switch(client)
        assert len(sw) == len(llm_eval.LANG_SWITCH_CASES)
        assert all(r["passed"] for r in sw)

        num = await llm_eval.run_suite_numerals(client)
        assert len(num) == len(llm_eval.NUMERAL_CASES)
        assert all(r["passed"] and not r["self_contradiction"] for r in num)

        corr = await llm_eval.run_suite_correction(client)
        assert len(corr) == len(llm_eval.CORRECTION_CASES)
        assert all(r["passed"] for r in corr)

        iso = await llm_eval.run_suite_turn_isolation(client)
        assert len(iso) == 2
        assert all(r["passed"] for r in iso)

        md = llm_eval.format_markdown_report(
            {
                "timestamp": "20261229_000000",
                "backend": "mock",
                "suites": list(llm_eval.ALL_SUITES),
                "languages": ["hi-IN", "bn-IN"],
                "trials": 2,
                "json_ab_summary": ab_sum,
                "lang_switch": sw,
                "numerals": num,
                "correction": corr,
                "turn_isolation": iso,
            }
        )
        assert "## Suite 1 — JSON-Mode vs Plain-Text A/B" in md
        assert "## Suite 5 — Current-Turn-Only & Translation Script Purity" in md
    finally:
        await client.aclose()
