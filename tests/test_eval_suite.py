import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import eval_suite  # noqa: E402
from vanistream.config import Settings  # noqa: E402
from vanistream.sarvam_client import MockSarvamClient  # noqa: E402


def test_percentile_and_chunk_gaps():
    assert eval_suite.percentile([], 95) == 0.0
    assert eval_suite.percentile([42.0], 50) == 42.0
    assert eval_suite.percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert eval_suite.percentile([10.0, 20.0, 30.0, 40.0], 95) == 38.5

    p95, mx = eval_suite.compute_chunk_gaps_ms([1.0, 1.05, 1.15, 1.18])
    assert mx == 100.0
    assert 90.0 <= p95 <= 100.0
    assert eval_suite.compute_chunk_gaps_ms([1.0]) == (0.0, 0.0)


def test_stt_fidelity_detects_leaked_tags_and_respects_whisper_floor():
    # Spoken tag leak caught when 'laugh' appears in transcript but not source text
    leak = eval_suite.check_stt_fidelity(
        "<happy>तुमने कमाल कर दिया! [LAUGH]</happy>",
        "तुमने कमाल कर दिया laugh",
        tags=["happy", "LAUGH"],
    )
    assert leak["leaked_tags"] == ["laugh"]

    # Source legitimately containing 'happy' should NOT be flagged as a leak
    clean = eval_suite.check_stt_fidelity(
        "<happy>I am happy today</happy>",
        "I am happy today",
        tags=["happy"],
    )
    assert clean["leaked_tags"] == []
    assert clean["low_recall"] is False
    assert clean["token_recall"] == 1.0

    # Whisper relaxes recall floor (0.25) so hushed ASR drops don't false-alarm
    whisper = eval_suite.check_stt_fidelity(
        "<whisper>एक दो तीन चार पाँच छह</whisper>",
        "एक दो",
        tags=["whisper"],
    )
    assert whisper["recall_floor"] == 0.25
    assert whisper["low_recall"] is False  # 2/6 = 0.333 >= 0.25

    normal = eval_suite.check_stt_fidelity(
        "एक दो तीन चार पाँच छह",
        "एक दो",
        tags=[],
    )
    assert normal["recall_floor"] == 0.45
    assert normal["low_recall"] is True

    xscript = eval_suite.check_stt_fidelity(
        "On 3 November we paid 1250 rupees in Varanasi for the ticket.",
        "ऑन 3 नवंबर वी पेड 1250 रुपीज़ इन वाराणसी फॉर द टिकट",
        tags=[],
    )
    assert xscript["cross_script"] is True
    assert xscript["low_recall"] is False


async def test_eval_suite_runtime_and_report_with_fast_mock():
    settings = Settings(sarvam_api_key="")
    client = MockSarvamClient(settings)
    client.simulated_flash_ttfa_ms = 15.0
    client.simulated_pro_ttfa_ms = 60.0
    try:
        suite_a = await eval_suite.run_suite_a_latency(
            client, settings, "aparna_hi_customer", "hi-IN", trials=2
        )
        assert suite_a["flash_summary"]["count"] == 2
        assert suite_a["pro_summary"]["count"] == 2
        assert suite_a["samples"][0]["variant"] == "flash_first"
        assert suite_a["samples"][1]["variant"] == "pro_first"
        assert suite_a["samples"][2]["variant"] == "flash_first"
        assert suite_a["samples"][3]["variant"] == "pro_first"

        suite_b = await eval_suite.run_suite_b_matrix(
            client, settings, "aparna_hi_customer", "hi-IN", "quick", True, None
        )
        assert len(suite_b) == 5
        assert all(r["stt"] is not None for r in suite_b)

        suite_c = await eval_suite.run_suite_c_adversarial_ab(
            client, settings, "aparna_hi_customer", "hi-IN", "quick", None
        )
        assert len(suite_c) == 2
        assert all("raw" in p and "sanitized" in p for p in suite_c)

        suite_e = await eval_suite.run_suite_e_runtime(client, settings, "aparna_hi_customer", "hi-IN")
        for name, check in suite_e.items():
            assert check["ok"] is True, f"{name} failed: {check}"

        md = eval_suite.render_markdown_report(
            {
                "meta": {
                    "timestamp_utc": "20261225_000000",
                    "mode": "quick",
                    "backend": "mock",
                    "verify_stt": True,
                    "speakers": ["aparna_hi_customer"],
                    "languages": ["hi-IN"],
                    "flash_model": settings.flash_model,
                    "pro_model": settings.pro_model,
                    "stt_model": settings.stt_model,
                },
                "suite_a_latency": [suite_a],
                "suite_b_matrix": suite_b,
                "suite_c_adversarial_ab": suite_c,
                "suite_e_runtime": suite_e,
            }
        )
        assert "Suite A — Unbiased Alternating Streaming Latency" in md
        assert "Suite B — Acoustic & Tag Reliability Matrix" in md
        assert "Suite C — Adversarial Tag Sanitization A/B" in md
        assert "Suite E — VaniStream Runtime E2E Checks" in md
    finally:
        await client.aclose()
