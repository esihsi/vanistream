import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import nobroker_conversation as nb  # noqa: E402
from vanistream.config import Settings  # noqa: E402
from vanistream.sarvam_client import MockSarvamClient  # noqa: E402


def test_gender_agreement_catches_first_person_slips_without_third_person_false_positives():
    # Female voice speaking masculine first-person verbs -> caught
    assert nb.check_gender_agreement("जी बिल्कुल, मैं अभी आपका ticket चेक कर रहा हूँ।", "female")
    assert nb.check_gender_agreement("मैं कल भी देख रहा था।", "female")
    # Male voice speaking feminine first-person verbs -> caught
    assert nb.check_gender_agreement("मैं आपको अभी बताती हूँ।", "male")
    # Correct inflections -> clean
    assert nb.check_gender_agreement("मैं अभी चेक कर रही हूँ।", "female") == []
    assert nb.check_gender_agreement("मैं अभी चेक कर रहा हूँ।", "male") == []
    # Third-person ("owner फोन नहीं उठा रहा") must NOT false-alarm on female voice
    assert nb.check_gender_agreement("मैं समझ रही हूँ, owner फोन नहीं उठा रहा है।", "female") == []


def test_resolve_route_rescues_finding_10_support_moods():
    # Exact live scores from Finding 10 (20261226_073718)
    assert nb.resolve_route(
        route_mode="noul", pro_prob=0.209, emotion="angry", acting_score=2.75, threshold=0.55, expected_route="pro"
    ) == "flash"
    assert nb.resolve_route(
        route_mode="hybrid", pro_prob=0.209, emotion="angry", acting_score=2.75, threshold=0.55, expected_route="pro"
    ) == "pro"
    assert nb.resolve_route(
        route_mode="hybrid", pro_prob=0.158, emotion="whisper", acting_score=1.28, threshold=0.55, expected_route="pro"
    ) == "pro"
    # Neutral transactional turns stay on Flash in hybrid mode
    assert nb.resolve_route(
        route_mode="hybrid", pro_prob=0.057, emotion="neutral", acting_score=0.54, threshold=0.55, expected_route="flash"
    ) == "flash"



async def test_nobroker_conversation_dry_run_writes_all_logs_and_audio():
    settings = Settings(sarvam_api_key="")
    client = MockSarvamClient(settings)
    client.simulated_flash_ttfa_ms = 10.0
    client.simulated_pro_ttfa_ms = 25.0
    turns_spec = [t for t in nb.NOBROKER_SCENARIO if t.quick]
    with tempfile.TemporaryDirectory(prefix="nb_test_") as tmp:
        run_dir = Path(tmp) / "run"
        logger = nb.RunLogger(run_dir)
        try:
            turns, summary = await nb.run_conversation(
                client,
                settings,
                speaker="aparna_hi_customer",
                language="hi-IN",
                turns_spec=turns_spec,
                scripted=False,
                sanitize_tags=True,
                isolate_emotions=True,
                verify_stt=True,
                save_audio=True,
                logger=logger,
            )
            meta = {
                "timestamp_utc": "20261226_000000",
                "backend": "mock",
                "mode": "quick",
                "scripted": False,
                "sanitize_tags": True,
                "verify_stt": True,
                "speakers": ["aparna_hi_customer"],
                "language": "hi-IN",
                "flash_model": settings.flash_model,
                "pro_model": settings.pro_model,
                "llm_model": settings.llm_model,
                "prism_model": settings.prism_model,
                "stt_model": settings.stt_model,
            }
            report_md = nb.render_report(meta, [summary], turns)
            (run_dir / "report.md").write_text(report_md, encoding="utf-8")
        finally:
            logger.close()
            await client.aclose()

        assert len(turns) == 4
        assert summary["speaker_gender"] == "female"
        assert (run_dir / "run.log").exists()
        assert (run_dir / "events.jsonl").exists()
        assert (run_dir / "turns.jsonl").exists()
        assert (run_dir / "report.md").exists()
        full_wav = run_dir / "audio" / "aparna_hi_customer" / "full_conversation.wav"
        assert full_wav.exists() and full_wav.stat().st_size > 1000

        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        stages = {e["stage"] for e in events}
        assert {"prism", "llm_105b", "tts", "stt"}.issubset(stages)
        assert "NoBroker Multi-Mood Conversation — Beta Findings Report" in report_md
        assert "Mood Contrast Profile" in report_md
