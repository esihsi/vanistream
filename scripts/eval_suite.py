#!/usr/bin/env python3
"""Sarvam-Engineer-Grade Live Evaluation & Runtime Verification Suite for VaniStream.

Runs 5 complementary suites against bulbul:v4-flash / bulbul:v4-pro / saaras:v4
and VaniStream's own orchestration runtime:

  Suite A — Unbiased Alternating Streaming Latency
      Warms sockets, then alternates Flash->Pro and Pro->Flash trials.
      Reports p50/p95/max for header first_byte_ms, true post-header pcm_ttfa_ms,
      total_ms, RTF, inter-chunk arrival jitter, Flash-to-Pro runway margin,
      and baseline RMS loudness gap.

  Suite B — Acoustic & Tag Reliability Matrix
      Tests clean emotions, clipping triggers (<happy>+[LAUGH], <angry>, <shout>),
      and Indic preprocessing traps (dates, fractions, INR currency, Varanasi,
      Hinglish/UPI acronyms). Flags silent peak clipping (clipped > 0 & warn=[]).

  Suite C — Adversarial Tag Sanitization A/B
      Replays nested/repeated/cross-closed tag patterns from BETA_FEEDBACK_NOTES
      raw vs after VaniStream's flatten_conflicting_emotions(), proving whether
      sanitization rescues collapsed cadence and missing EOS warnings.

  Suite D — Closed-Loop Saaras v4 STT Verifier (opt-in --verify-stt or --mode full)
      Transcribes generated Pro clips with saaras:v4 (mode=verbatim) to catch
      spoken tag leaks ("laugh", "whisper", "sigh") and severe word drops
      (with relaxed recall threshold for whisper/cry clips).

  Suite E — VaniStream Runtime End-to-End Checks
      Exercises live/mock VaniStreamOrchestrator: hybrid vs raw_pro perceived
      TTFA, -1.0 dBTP client limiter verification, cache-hit short-circuit,
      and real mid-stream barge-in cancellation.

Usage:
    # Offline smoke test (no API key needed)
    python scripts/eval_suite.py --dry-run

    # Fast live check (~15 TTS calls)
    python scripts/eval_suite.py --mode quick --speakers aparna_hi_customer

    # Standard multi-dimension eval (saves audio for inspection)
    python scripts/eval_suite.py --mode standard --speakers aparna_hi_customer --save-audio

    # Multi-voice + closed-loop Saaras STT check
    python scripts/eval_suite.py --mode full --speakers aparna_hi_customer,mukul_hi_suspense --languages hi-IN
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vanistream.cache import AudioCache
from vanistream.compiler import (
    VALID_EMOTION_TAGS,
    VALID_SOUND_TAGS,
    compile_script,
    flatten_conflicting_emotions,
    strip_tags,
    validate_codec_sample_rate,
)
from vanistream.config import Settings
from vanistream.dsp import analyze_wav, wav_bytes_to_array
from vanistream.orchestrator import TurnRequest, VaniStreamOrchestrator
from vanistream.sarvam_client import (
    MockSarvamClient,
    SarvamAPIError,
    SarvamClient,
    TTSResult,
)
from vanistream.telemetry import TelemetryStore

# ---------------------------------------------------------------------------
# Test Corpora (aligned with Findings 1–9 and real Indic edge cases)
# ---------------------------------------------------------------------------

LATENCY_FLASH_TEXT = "सुनो यार, कल रात वाराणसी वाली ट्रेन में एक बहुत अजीब बात हुई।"
LATENCY_PRO_TEXT = "<whisper>जब अचानक लाइट बंद हुई, तो दरवाज़े के बाहर कोई धीमे से मेरा नाम ले रहा था...</whisper>"

# (case_id, category, text, compile_first)
MATRIX_CASES: list[tuple[str, str, str, bool]] = [
    ("neutral_hi", "emotion_clean", "यह आखिरी बार बता रही हूँ, अब मुझसे झूठ मत बोलो।", False),
    ("happy_laugh_clip", "clipping_probe", "<happy>तुमने अपना side project ship कर दिया और 1250 rupees save भी किए। [LAUGH]</happy>", False),
    ("angry_isolated", "clipping_probe", "<angry>यह आखिरी बार बता रही हूँ, अब मुझसे झूठ मत बोलो!</angry>", False),
    ("shout_isolated", "clipping_probe", "<shout>यह आखिरी बार बता रही हूँ, अब मुझसे झूठ मत बोलो!</shout>", False),
    ("whisper_isolated", "emotion_clean", "<whisper>दरवाज़े के बाहर कोई धीमे से मेरा नाम ले रहा था।</whisper>", False),
    ("sad_sigh", "emotion_clean", "<sad>कभी-कभी सब कुछ प्लान के हिसाब से नहीं चलता... [SIGH]</sad>", False),
    ("fear_isolated", "emotion_clean", "<fear>कोई पीछे से हमें देख रहा है, जल्दी चलो!</fear>", False),
    ("prep_date_inr_raw", "preprocessing_raw", "On 3/11 we paid ₹1,250 in Varanasi for the ticket.", False),
    ("prep_date_inr_compiled", "preprocessing_compiled", "On 3/11 we paid ₹1,250 in Varanasi for the ticket.", True),
    ("prep_fraction_compiled", "preprocessing_compiled", "Add 3/4 cup of chai masala and wait 5 minutes.", True),
    ("acronyms_hinglish", "hinglish_jargon", "आपका UPI और KYC verification pending है, EMI कल debit होगी।", True),
]

# (case_id, raw_text) — mirrors Findings 6, 7, 8, 9
ADVERSARIAL_CASES: list[tuple[str, str]] = [
    ("f6_nested_whisper_fear", "<whisper><fear>कोई देख रहा है।</fear></whisper>"),
    (
        "f7_repeated_nested",
        "<fear><whisper><fear><whisper><whisper>[SIGH] <whisper>मैं <whisper>वहां कभी नहीं जाती।</whisper> <happy>[LAUGH]</happy></whisper></whisper></whisper></whisper></fear>",
    ),
    (
        "f8_cross_closed_3way",
        "<whisper><fear><sigh>उस <happy>पुराने मंदिर में कुछ अजीब आवाज़ें आ रही थीं।</whisper> </happy></sigh></fear>",
    ),
    (
        "f9_cross_closed_4way",
        "<whisper>अचानक <fear>कोई <shout>चीखता हुआ <sad>[SIGH]</whisper> </sad></shout></fear>",
    ),
]

QUICK_MATRIX_IDS = frozenset(
    {"neutral_hi", "happy_laugh_clip", "angry_isolated", "whisper_isolated", "prep_fraction_compiled"}
)
QUICK_ADV_IDS = frozenset({"f6_nested_whisper_fear", "f9_cross_closed_4way"})

TAG_LEAK_WORDS = frozenset(
    {t.lower() for t in VALID_EMOTION_TAGS} | {t.lower() for t in VALID_SOUND_TAGS}
)
SPLIT_TOKEN_RE = re.compile(r"[\s.,!?;:\"'।“”‘’\-—()\[\]<>/]+")


# ---------------------------------------------------------------------------
# Pure Metric Helpers (unit-tested in tests/test_eval_suite.py)
# ---------------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (0..100). Returns 0.0 for empty input."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return round(xs[0], 2)
    rank = (p / 100.0) * (len(xs) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return round(xs[lo] + frac * (xs[hi] - xs[lo]), 2)


def peak_to_dbfs(peak_amp: float) -> float:
    return round(20.0 * math.log10(max(peak_amp, 1e-6)), 2)


def compute_chunk_gaps_ms(timestamps_sec: list[float]) -> tuple[float, float]:
    """Return (p95_gap_ms, max_gap_ms) between consecutive non-empty stream chunks."""
    if len(timestamps_sec) < 2:
        return 0.0, 0.0
    gaps = [(timestamps_sec[i] - timestamps_sec[i - 1]) * 1000.0 for i in range(1, len(timestamps_sec))]
    return percentile(gaps, 95), round(max(gaps), 2)


def tokenize_multilingual(text: str) -> list[str]:
    """Split on whitespace and punctuation while keeping Indic combining marks intact."""
    cleaned = strip_tags(text).lower()
    return [tok for tok in SPLIT_TOKEN_RE.split(cleaned) if tok]


def _is_mostly_latin(tokens: list[str]) -> bool:
    if not tokens:
        return False
    joined = "".join(tokens)
    latin = sum(1 for ch in joined if "a" <= ch <= "z")
    return (latin / max(len(joined), 1)) >= 0.7


def _is_mostly_indic(tokens: list[str]) -> bool:
    if not tokens:
        return False
    joined = "".join(tokens)
    indic = sum(1 for ch in joined if "\u0900" <= ch <= "\u0dff")
    return (indic / max(len(joined), 1)) >= 0.5


def check_stt_fidelity(source_text: str, transcript: str, tags: list[str] | None = None) -> dict[str, Any]:
    """Detect spoken tag leaks and severe word drops from a Saaras verbatim transcript."""
    src_tokens = tokenize_multilingual(source_text)
    hyp_tokens = tokenize_multilingual(transcript)
    src_set = set(src_tokens)
    hyp_set = set(hyp_tokens)

    # A tag leaked if the literal English tag word appears in STT output without being in source text.
    tag_words_in_case = {t.lower() for t in (tags or []) if t.lower() in TAG_LEAK_WORDS}
    check_vocab = tag_words_in_case or TAG_LEAK_WORDS
    leaked_tags = sorted(w for w in check_vocab if w in hyp_set and w not in src_set)

    cross_script = _is_mostly_latin(src_tokens) and _is_mostly_indic(hyp_tokens)
    # Exact token overlap recall (soft signal for cross-script/Hinglish transcripts).
    recall = (len(src_set & hyp_set) / len(src_set)) if src_set else 1.0
    is_quiet_or_fx = bool({"whisper", "cry", "cough"} & {t.lower() for t in (tags or [])})
    # Relax threshold for whispers/non-verbal FX because ASR naturally misses hushed syllables.
    recall_floor = 0.25 if is_quiet_or_fx else 0.45

    return {
        "token_recall": round(recall, 3),
        "recall_floor": recall_floor,
        "cross_script": cross_script,
        "low_recall": (not cross_script) and recall < recall_floor and len(src_set) >= 3,
        "leaked_tags": leaked_tags,
    }


def _extract_tags_simple(text: str) -> list[str]:
    found = re.findall(r"<([a-zA-Z_]+)>|\[([A-Z_]+)\]", text)
    return [a or b for a, b in found if (a or b)]


def summarize_latency_samples(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if not r.get("error")]
    if not ok:
        return {"count": 0}
    first_byte = [r["first_byte_ms"] for r in ok]
    pcm_ttfa = [r["pcm_ttfa_ms"] for r in ok]
    total = [r["total_ms"] for r in ok]
    rtf = [r["rtf"] for r in ok]
    gap_p95 = [r["chunk_gap_p95_ms"] for r in ok]
    gap_max = [r["chunk_gap_max_ms"] for r in ok]
    rms = [r["rms_dbfs"] for r in ok]
    clipped = sum(1 for r in ok if r["clipped_samples"] > 0)
    silent_clipped = sum(1 for r in ok if r["silent_clip"])
    return {
        "count": len(ok),
        "first_byte_ms": {"p50": percentile(first_byte, 50), "p95": percentile(first_byte, 95), "max": round(max(first_byte), 1)},
        "pcm_ttfa_ms": {"p50": percentile(pcm_ttfa, 50), "p95": percentile(pcm_ttfa, 95), "max": round(max(pcm_ttfa), 1)},
        "total_ms": {"p50": percentile(total, 50), "p95": percentile(total, 95), "max": round(max(total), 1)},
        "rtf": {"p50": percentile(rtf, 50), "p95": percentile(rtf, 95), "max": round(max(rtf), 3)},
        "chunk_gap_p95_ms": percentile(gap_p95, 95),
        "chunk_gap_max_ms": round(max(gap_max), 1),
        "avg_rms_dbfs": round(float(np.mean(rms)), 2),
        "clipped_rate": round(clipped / len(ok), 3),
        "silent_clip_count": silent_clipped,
    }


# ---------------------------------------------------------------------------
# Timed Streaming Helper
# ---------------------------------------------------------------------------


async def timed_tts_stream(
    client: SarvamClient | MockSarvamClient,
    *,
    text: str,
    model: str,
    speaker: str,
    language_code: str,
    codec: str = "wav",
    sample_rate: int = 22050,
) -> tuple[TTSResult, float, float]:
    """Run tts_stream while recording inter-chunk arrival gaps (p95, max) in ms."""
    timestamps: list[float] = []

    def on_chunk(data: bytes) -> None:
        if data:
            timestamps.append(time.perf_counter())

    res = await client.tts_stream(
        text=text,
        model=model,
        speaker=speaker,
        language_code=language_code,
        codec=codec,
        sample_rate=sample_rate,
        on_chunk=on_chunk,
    )
    gap_p95, gap_max = compute_chunk_gaps_ms(timestamps)
    return res, gap_p95, gap_max


def build_clip_record(
    *,
    case_id: str,
    category: str,
    variant: str,
    speaker: str,
    language: str,
    model: str,
    input_text: str,
    res: TTSResult,
    gap_p95_ms: float,
    gap_max_ms: float,
    save_path: Path | None = None,
) -> dict[str, Any]:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(res.audio_bytes)
    dsp = analyze_wav(res.audio_bytes, input_text)
    dur_ms = max(dsp.duration_sec * 1000.0, 1.0)
    rtf = round(res.total_ms / dur_ms, 3)
    pcm_ttfa = res.pcm_ttfa_ms if res.pcm_ttfa_ms is not None else res.ttfa_ms
    silent_clip = bool(dsp.is_clipped and not res.warnings)
    return {
        "case_id": case_id,
        "category": category,
        "variant": variant,
        "speaker": speaker,
        "language": language,
        "model": model,
        "input_text": input_text,
        "request_id": res.request_id,
        "warnings": res.warnings,
        "first_byte_ms": res.ttfa_ms,
        "pcm_ttfa_ms": pcm_ttfa,
        "total_ms": res.total_ms,
        "rtf": rtf,
        "chunk_count": res.chunk_count,
        "first_chunk_bytes": res.first_chunk_bytes,
        "chunk_gap_p95_ms": gap_p95_ms,
        "chunk_gap_max_ms": gap_max_ms,
        "duration_sec": round(dsp.duration_sec, 2),
        "chars_per_sec": round(dsp.chars_per_sec, 2),
        "rms_dbfs": round(dsp.rms_dbfs, 2),
        "peak_amplitude": round(dsp.peak_amplitude, 4),
        "peak_dbfs": peak_to_dbfs(dsp.peak_amplitude),
        "crest_factor_db": round(dsp.crest_factor_db, 2),
        "clipped_samples": dsp.clipped_samples,
        "silent_clip": silent_clip,
        "trailing_silence_sec": round(dsp.trailing_silence_sec, 2),
        "anomalies": dsp.anomalies,
        "saved_audio": str(save_path) if save_path else None,
        "error": None,
    }


def error_record(
    *,
    case_id: str,
    category: str,
    variant: str,
    speaker: str,
    language: str,
    model: str,
    input_text: str,
    exc: Exception,
) -> dict[str, Any]:
    status = getattr(exc, "status_code", None)
    req_id = getattr(exc, "request_id", None)
    return {
        "case_id": case_id,
        "category": category,
        "variant": variant,
        "speaker": speaker,
        "language": language,
        "model": model,
        "input_text": input_text,
        "request_id": req_id,
        "error": f"HTTP {status}: {exc}" if status else str(exc),
    }


# ---------------------------------------------------------------------------
# Suites A–E
# ---------------------------------------------------------------------------


async def run_suite_a_latency(
    client: SarvamClient | MockSarvamClient,
    settings: Settings,
    speaker: str,
    language: str,
    trials: int,
) -> dict[str, Any]:
    print(f"  [Suite A] Warm-up + {trials} alternating Flash<->Pro trials ({speaker}, {language})...")
    # Warm-up discards cold TLS / DNS setup so Flash vs Pro stays unbiased.
    for model, text in ((settings.flash_model, LATENCY_FLASH_TEXT), (settings.pro_model, LATENCY_PRO_TEXT)):
        try:
            await timed_tts_stream(client, text=text, model=model, speaker=speaker, language_code=language)
        except Exception as exc:
            print(f"    (warm-up warning on {model}: {exc})")

    flash_rows: list[dict[str, Any]] = []
    pro_rows: list[dict[str, Any]] = []
    runways_ms: list[float] = []
    loudness_gaps_db: list[float] = []

    for i in range(trials):
        order = (
            [("flash", settings.flash_model, LATENCY_FLASH_TEXT), ("pro", settings.pro_model, LATENCY_PRO_TEXT)]
            if i % 2 == 0
            else [("pro", settings.pro_model, LATENCY_PRO_TEXT), ("flash", settings.flash_model, LATENCY_FLASH_TEXT)]
        )
        pair: dict[str, dict[str, Any]] = {}
        for role, model, text in order:
            try:
                res, g95, gmax = await timed_tts_stream(
                    client, text=text, model=model, speaker=speaker, language_code=language
                )
                rec = build_clip_record(
                    case_id=f"trial_{i + 1}_{role}",
                    category="latency_alternating",
                    variant="flash_first" if i % 2 == 0 else "pro_first",
                    speaker=speaker,
                    language=language,
                    model=model,
                    input_text=text,
                    res=res,
                    gap_p95_ms=g95,
                    gap_max_ms=gmax,
                )
            except Exception as exc:
                rec = error_record(
                    case_id=f"trial_{i + 1}_{role}",
                    category="latency_alternating",
                    variant="flash_first" if i % 2 == 0 else "pro_first",
                    speaker=speaker,
                    language=language,
                    model=model,
                    input_text=text,
                    exc=exc,
                )
            pair[role] = rec
            (flash_rows if role == "flash" else pro_rows).append(rec)

        if not pair["flash"].get("error") and not pair["pro"].get("error"):
            runway = pair["flash"]["duration_sec"] * 1000.0 - pair["pro"]["pcm_ttfa_ms"]
            gap_db = pair["flash"]["rms_dbfs"] - pair["pro"]["rms_dbfs"]
            runways_ms.append(round(runway, 1))
            loudness_gaps_db.append(round(gap_db, 2))

    return {
        "speaker": speaker,
        "language": language,
        "trials": trials,
        "flash_summary": summarize_latency_samples(flash_rows),
        "pro_summary": summarize_latency_samples(pro_rows),
        "runway_margin_ms": {
            "p50": percentile(runways_ms, 50),
            "min": round(min(runways_ms), 1) if runways_ms else 0.0,
        },
        "flash_minus_pro_db": {
            "avg": round(float(np.mean(loudness_gaps_db)), 2) if loudness_gaps_db else 0.0,
            "samples": loudness_gaps_db,
        },
        "samples": flash_rows + pro_rows,
    }


async def run_suite_b_matrix(
    client: SarvamClient | MockSarvamClient,
    settings: Settings,
    speaker: str,
    language: str,
    mode: str,
    verify_stt: bool,
    audio_dir: Path | None,
) -> list[dict[str, Any]]:
    cases = [c for c in MATRIX_CASES if mode != "quick" or c[0] in QUICK_MATRIX_IDS]
    print(f"  [Suite B] Acoustic & Tag Matrix ({len(cases)} cases, verify_stt={verify_stt})...")
    rows: list[dict[str, Any]] = []
    for case_id, category, raw_text, compile_first in cases:
        input_text = raw_text
        norm_changes: list[str] = []
        if compile_first:
            sanitized, _ = flatten_conflicting_emotions(raw_text)
            chunks = compile_script(sanitized, language_code=language)
            input_text = " ".join(c.text for c in chunks)
            norm_changes = [chg for c in chunks for chg in c.normalized_changes]
        save_path = (audio_dir / speaker / f"B_{case_id}.wav") if audio_dir else None
        try:
            res, g95, gmax = await timed_tts_stream(
                client,
                text=input_text,
                model=settings.pro_model,
                speaker=speaker,
                language_code=language,
            )
            rec = build_clip_record(
                case_id=case_id,
                category=category,
                variant="compiled" if compile_first else "raw",
                speaker=speaker,
                language=language,
                model=settings.pro_model,
                input_text=input_text,
                res=res,
                gap_p95_ms=g95,
                gap_max_ms=gmax,
                save_path=save_path,
            )
            rec["normalized_changes"] = norm_changes
            if verify_stt:
                try:
                    stt = await client.transcribe(
                        res.audio_bytes,
                        filename=f"{case_id}.wav",
                        language_code=language,
                        mode="verbatim",
                    )
                    fidelity = check_stt_fidelity(
                        input_text, stt.transcript, tags=_extract_tags_simple(input_text)
                    )
                    rec["stt"] = {
                        "transcript": stt.transcript,
                        "latency_ms": stt.latency_ms,
                        "request_id": stt.request_id,
                        **fidelity,
                    }
                except Exception as stt_exc:
                    rec["stt"] = {"error": str(stt_exc)}
        except Exception as exc:
            rec = error_record(
                case_id=case_id,
                category=category,
                variant="compiled" if compile_first else "raw",
                speaker=speaker,
                language=language,
                model=settings.pro_model,
                input_text=input_text,
                exc=exc,
            )
        rows.append(rec)
    return rows


async def run_suite_c_adversarial_ab(
    client: SarvamClient | MockSarvamClient,
    settings: Settings,
    speaker: str,
    language: str,
    mode: str,
    audio_dir: Path | None,
) -> list[dict[str, Any]]:
    cases = [c for c in ADVERSARIAL_CASES if mode != "quick" or c[0] in QUICK_ADV_IDS]
    print(f"  [Suite C] Adversarial Tag Sanitization A/B ({len(cases)} pairs = {len(cases) * 2} calls)...")
    pairs: list[dict[str, Any]] = []
    for case_id, raw_text in cases:
        sanitized_text, _ = flatten_conflicting_emotions(raw_text)
        pair: dict[str, Any] = {"case_id": case_id, "speaker": speaker, "language": language}
        for variant, text in (("raw", raw_text), ("sanitized", sanitized_text)):
            save_path = (audio_dir / speaker / f"C_{case_id}_{variant}.wav") if audio_dir else None
            try:
                res, g95, gmax = await timed_tts_stream(
                    client,
                    text=text,
                    model=settings.pro_model,
                    speaker=speaker,
                    language_code=language,
                )
                pair[variant] = build_clip_record(
                    case_id=case_id,
                    category="adversarial_tag_ab",
                    variant=variant,
                    speaker=speaker,
                    language=language,
                    model=settings.pro_model,
                    input_text=text,
                    res=res,
                    gap_p95_ms=g95,
                    gap_max_ms=gmax,
                    save_path=save_path,
                )
            except Exception as exc:
                pair[variant] = error_record(
                    case_id=case_id,
                    category="adversarial_tag_ab",
                    variant=variant,
                    speaker=speaker,
                    language=language,
                    model=settings.pro_model,
                    input_text=text,
                    exc=exc,
                )
        pairs.append(pair)
    return pairs


async def run_suite_e_runtime(
    client: SarvamClient | MockSarvamClient,
    settings: Settings,
    speaker: str,
    language: str,
) -> dict[str, Any]:
    print("  [Suite E] VaniStream Runtime E2E Checks (hybrid vs raw, -1 dBTP, cache, barge-in)...")
    checks: dict[str, Any] = {}

    # 0. Local codec guard invariant (zero API cost)
    try:
        validate_codec_sample_rate("opus", 22050)
        checks["codec_guard_opus_22050"] = {"ok": False, "detail": "Did not reject invalid opus/22050"}
    except ValueError:
        checks["codec_guard_opus_22050"] = {"ok": True, "detail": "Rejected opus/22050 locally"}

    # 0b. Long-script chunking invariant (>500 chars splits <=480 chars)
    long_line = (LATENCY_FLASH_TEXT + " ") * 12
    compiled_long = compile_script(long_line, language_code=language, max_chars=480)
    max_len = max((len(c.text) for c in compiled_long), default=0)
    checks["chunk_cap_480"] = {
        "ok": len(compiled_long) >= 2 and max_len <= 480,
        "chunks": len(compiled_long),
        "max_chunk_len": max_len,
    }

    with tempfile.TemporaryDirectory(prefix="vanistream_eval_") as tmp:
        cache = AudioCache(Path(tmp) / "cache", max_entries=64, max_bytes=16 * 1024 * 1024)
        telemetry = TelemetryStore(Path(tmp) / "telemetry.jsonl")
        orch = VaniStreamOrchestrator(settings, client=client, cache=cache, telemetry=telemetry)
        script = f"{LATENCY_FLASH_TEXT} <happy>तुमने कमाल कर दिया! [LAUGH]</happy>"

        # 1. Hybrid vs Raw Pro perceived TTFA + client -1.0 dBTP ceiling check
        ttfa_by_mode: dict[str, float] = {}
        playback_peaks_db: list[float] = []
        client_fixed_hits = 0
        for mode_name in ("vanistream", "raw_pro"):
            events: list[dict[str, Any]] = []
            async for evt in orch.run_turn_events(
                TurnRequest(
                    text=script,
                    mode=mode_name,
                    language_code=language,
                    direct_script=True,
                    flash_speaker=speaker,
                    pro_speaker=speaker,
                )
            ):
                events.append(evt)
            done = next((e for e in events if e.get("event") == "turn_complete"), {})
            tel = done.get("telemetry") or {}
            ttfa_by_mode[mode_name] = float(tel.get("perceived_ttfa_ms", 0.0))
            for e in events:
                if e.get("event") == "audio_segment":
                    if e.get("client_fixed"):
                        client_fixed_hits += 1
                    b64 = e.get("audio_b64")
                    if b64:
                        samples, _ = wav_bytes_to_array(base64.b64decode(b64))
                        if len(samples):
                            playback_peaks_db.append(peak_to_dbfs(float(np.max(np.abs(samples)))))

        checks["hybrid_vs_raw_pro"] = {
            "ok": ttfa_by_mode["vanistream"] > 0 and ttfa_by_mode["raw_pro"] > 0,
            "vanistream_perceived_ttfa_ms": round(ttfa_by_mode["vanistream"], 1),
            "raw_pro_perceived_ttfa_ms": round(ttfa_by_mode["raw_pro"], 1),
            "speedup_ms": round(ttfa_by_mode["raw_pro"] - ttfa_by_mode["vanistream"], 1),
            "max_playback_peak_dbfs": round(max(playback_peaks_db), 2) if playback_peaks_db else None,
            "client_fixed_segments": client_fixed_hits,
            "limiter_within_ceiling": all(p <= -0.8 for p in playback_peaks_db) if playback_peaks_db else True,
        }

        # 2. Content-addressable cache hit check
        cache_text = "नमस्ते, यह कैश टेस्ट लाइन है।"
        for attempt in range(2):
            evs = [
                e
                async for e in orch.run_turn_events(
                    TurnRequest(
                        text=cache_text,
                        mode="flash_only",
                        language_code=language,
                        direct_script=True,
                        flash_speaker=speaker,
                        pro_speaker=speaker,
                    )
                )
            ]
            if attempt == 1:
                segs = [e for e in evs if e.get("event") == "audio_segment"]
                done = next((e for e in evs if e.get("event") == "turn_complete"), {})
                tel = done.get("telemetry") or {}
                checks["cache_hit"] = {
                    "ok": bool(segs and all(s.get("cache_hit") for s in segs)),
                    "repeat_perceived_ttfa_ms": round(float(tel.get("perceived_ttfa_ms", 0.0)), 1),
                }

        # 3. Real barge-in cancellation check (uses a fresh uncached script so it cannot race cache hits)
        turn_id = "eval-barge-in-001"
        barge_script = (
            "यह एक अलग अनकैश्ड लाइन है जो बीच में कैंसिल होगी। "
            "<whisper>दरवाज़े के बाहर अभी भी कोई खड़ा है।</whisper>"
        )
        cancelled_seen = False
        cancel_sent = False
        async for evt in orch.run_turn_events(
            TurnRequest(
                text=barge_script,
                mode="vanistream",
                language_code=language,
                direct_script=True,
                flash_speaker=speaker,
                pro_speaker=speaker,
                turn_id=turn_id,
            )
        ):
            if not cancel_sent and evt.get("event") in ("plan", "audio_chunk", "audio_segment", "turn_started"):
                orch.cancel_turn(turn_id)
                cancel_sent = True
            if evt.get("event") == "turn_cancelled":
                cancelled_seen = True
        checks["barge_in_cancel"] = {
            "ok": cancelled_seen and orch.active_turns == 0,
            "cancelled_event_seen": cancelled_seen,
            "leaked_active_turns": orch.active_turns,
        }

    return checks


# ---------------------------------------------------------------------------
# Report Generator (Markdown + Paste-Ready BETA_FEEDBACK_NOTES Snippet)
# ---------------------------------------------------------------------------


def render_markdown_report(data: dict[str, Any]) -> str:
    meta = data["meta"]
    lines = [
        "# VaniStream Live Evaluation Report",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Mode:** `{meta['mode']}` | **Backend:** `{meta['backend']}` | **Verify STT:** `{meta['verify_stt']}`",
        f"- **Speakers:** {', '.join(f'`{s}`' for s in meta['speakers'])} | **Languages:** {', '.join(f'`{l}`' for l in meta['languages'])}",
        f"- **Models:** Flash=`{meta['flash_model']}`, Pro=`{meta['pro_model']}`, STT=`{meta['stt_model']}`",
        "",
    ]

    # Suite A
    lines += ["## Suite A — Unbiased Alternating Streaming Latency", ""]
    lines += [
        "| Speaker | Lang | Model | n | Header p50/p95 | PCM TTFA p50/p95 | Total p50 | RTF p50 | Jitter p95/max | Loudness Gap (F−P) | Runway p50/min | Silent Clips |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lat in data["suite_a_latency"]:
        fs = lat["flash_summary"]
        ps = lat["pro_summary"]
        gap = lat["flash_minus_pro_db"]["avg"]
        rw = lat["runway_margin_ms"]
        if fs.get("count"):
            lines.append(
                f"| `{lat['speaker']}` | `{lat['language']}` | flash | {fs['count']} "
                f"| {fs['first_byte_ms']['p50']}/{fs['first_byte_ms']['p95']} ms "
                f"| {fs['pcm_ttfa_ms']['p50']}/{fs['pcm_ttfa_ms']['p95']} ms "
                f"| {fs['total_ms']['p50']} ms | {fs['rtf']['p50']} "
                f"| {fs['chunk_gap_p95_ms']}/{fs['chunk_gap_max_ms']} ms "
                f"| {gap:+.2f} dB | {rw['p50']:+.0f}/{rw['min']:+.0f} ms | {fs['silent_clip_count']} |"
            )
        if ps.get("count"):
            lines.append(
                f"| `{lat['speaker']}` | `{lat['language']}` | pro | {ps['count']} "
                f"| {ps['first_byte_ms']['p50']}/{ps['first_byte_ms']['p95']} ms "
                f"| {ps['pcm_ttfa_ms']['p50']}/{ps['pcm_ttfa_ms']['p95']} ms "
                f"| {ps['total_ms']['p50']} ms | {ps['rtf']['p50']} "
                f"| {ps['chunk_gap_p95_ms']}/{ps['chunk_gap_max_ms']} ms "
                f"| — | — | {ps['silent_clip_count']} |"
            )
    lines.append("")

    # Suite B
    lines += ["## Suite B — Acoustic & Tag Reliability Matrix", ""]
    lines += [
        "| Speaker | Case | Category | dur (s) | ch/s | RMS (dBFS) | Peak (dBFS) | Clipped | warn | Anomalies | STT | `request_id` |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    feedback_candidates: list[dict[str, Any]] = []
    for r in data["suite_b_matrix"]:
        if r.get("error"):
            lines.append(f"| `{r['speaker']}` | `{r['case_id']}` | {r['category']} | — | — | — | — | — | — | ERROR: {r['error']} | — | `{r.get('request_id')}` |")
            feedback_candidates.append(r)
            continue
        stt_col = "—"
        stt = r.get("stt")
        if stt:
            if stt.get("error"):
                stt_col = f"ERR: {stt['error'][:30]}"
            else:
                flags = []
                if stt.get("leaked_tags"):
                    flags.append(f"LEAK:{','.join(stt['leaked_tags'])}")
                if stt.get("low_recall"):
                    flags.append(f"LOW_RECALL:{stt['token_recall']}")
                if flags:
                    stt_col = " ".join(flags)
                    feedback_candidates.append(r)
                elif stt.get("cross_script"):
                    stt_col = "x-script (ok)"
                else:
                    stt_col = f"ok ({stt['token_recall']})"
        if r.get("silent_clip") or r.get("anomalies"):
            feedback_candidates.append(r)
        warn_str = ", ".join(r["warnings"]) if r["warnings"] else "[]"
        anom_str = ", ".join(r["anomalies"]) if r["anomalies"] else "ok"
        lines.append(
            f"| `{r['speaker']}` | `{r['case_id']}` | {r['category']} | {r['duration_sec']:.2f} "
            f"| {r['chars_per_sec']:.2f} | {r['rms_dbfs']:.1f} | {r['peak_dbfs']:.1f} "
            f"| {r['clipped_samples']}{' (silent)' if r['silent_clip'] else ''} "
            f"| {warn_str} | {anom_str} | {stt_col} | `{r.get('request_id')}` |"
        )
    lines.append("")

    # Suite C
    lines += ["## Suite C — Adversarial Tag Sanitization A/B (Raw vs VaniStream)", ""]
    lines += [
        "| Speaker | Case | Raw dur / ch/s / clip / warn | Sanitized dur / ch/s / clip / warn | Raw `request_id` | Sanitized `request_id` |",
        "|---|---|---|---|---|---|",
    ]
    for p in data["suite_c_adversarial_ab"]:
        def _fmt(rec: dict[str, Any]) -> str:
            if rec.get("error"):
                return f"ERR: {rec['error'][:40]}"
            w = len(rec.get("warnings") or [])
            return f"{rec['duration_sec']:.2f}s / {rec['chars_per_sec']:.2f} / {rec['clipped_samples']} / w={w}"

        raw, san = p["raw"], p["sanitized"]
        lines.append(
            f"| `{p['speaker']}` | `{p['case_id']}` | {_fmt(raw)} | {_fmt(san)} "
            f"| `{raw.get('request_id')}` | `{san.get('request_id')}` |"
        )
        if not raw.get("error") and (raw.get("anomalies") or raw.get("silent_clip")):
            feedback_candidates.append(raw)
    lines.append("")

    # Suite E
    lines += ["## Suite E — VaniStream Runtime E2E Checks", ""]
    for name, val in data["suite_e_runtime"].items():
        status = "PASS" if val.get("ok") else "FAIL"
        details = ", ".join(f"{k}={v}" for k, v in val.items() if k != "ok")
        lines.append(f"- **[{status}] `{name}`** — {details}")
    lines.append("")

    # Paste-ready Beta Feedback snippet
    seen_ids: set[str] = set()
    unique_fb = []
    for rec in feedback_candidates:
        rid = str(rec.get("request_id") or rec.get("case_id"))
        if rid not in seen_ids:
            seen_ids.add(rid)
            unique_fb.append(rec)

    if unique_fb:
        lines += ["## Paste-Ready `BETA_FEEDBACK_NOTES.md` Snippet", ""]
        for rec in unique_fb[:20]:
            if rec.get("error"):
                lines.append(
                    f"- `{rec.get('request_id')}` (`{rec['speaker']}`, `{rec['case_id']}`): **{rec['error']}**"
                )
            else:
                extra = ""
                stt = rec.get("stt") or {}
                if stt.get("leaked_tags"):
                    extra += f", `leaked_tags={stt['leaked_tags']}`"
                if stt.get("low_recall"):
                    extra += f", `token_recall={stt['token_recall']}`"
                lines.append(
                    f"- `{rec.get('request_id')}` (`{rec['speaker']}`, `{rec['language']}`, `{rec['case_id']}`): "
                    f"`dur={rec['duration_sec']:.2f}s`, `rms={rec['rms_dbfs']:.2f} dBFS`, "
                    f"`peak={rec['peak_dbfs']:.2f} dBFS`, `ch/s={rec['chars_per_sec']:.2f}`, "
                    f"`clipped={rec['clipped_samples']}`, `warn={rec['warnings']}`, "
                    f"`anomalies={rec['anomalies']}`{extra}"
                )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


async def run_suite(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    dry_run = args.dry_run or not settings.sarvam_api_key
    if not args.dry_run and not settings.sarvam_api_key:
        print("ERROR: Set SARVAM_API_KEY in .env/environment, or pass --dry-run for offline mock testing.")
        return 1

    speakers = [s.strip() for s in (args.speakers or settings.pro_speaker).split(",") if s.strip()]
    languages = [l.strip() for l in (args.languages or settings.default_language).split(",") if l.strip()]
    trials = args.trials if args.trials is not None else {"quick": 2, "standard": 4, "full": 6}[args.mode]
    verify_stt = args.verify_stt or args.mode == "full"

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = (run_dir / "audio") if args.save_audio else None

    client: SarvamClient | MockSarvamClient = (
        MockSarvamClient(settings) if dry_run else SarvamClient(settings)
    )
    print(f"VaniStream Eval Suite | mode={args.mode} | backend={'mock' if dry_run else 'live'} | out={run_dir}")
    print(f"Speakers={speakers} | Languages={languages} | Trials={trials} | verify_stt={verify_stt}")
    print("-" * 76)

    suite_a_results: list[dict[str, Any]] = []
    suite_b_results: list[dict[str, Any]] = []
    suite_c_results: list[dict[str, Any]] = []
    suite_e_results: dict[str, Any] = {}

    try:
        for speaker in speakers:
            for language in languages:
                suite_a_results.append(
                    await run_suite_a_latency(client, settings, speaker, language, trials=trials)
                )
                suite_b_results.extend(
                    await run_suite_b_matrix(client, settings, speaker, language, args.mode, verify_stt, audio_dir)
                )
                suite_c_results.extend(
                    await run_suite_c_adversarial_ab(client, settings, speaker, language, args.mode, audio_dir)
                )
        if not args.skip_runtime:
            suite_e_results = await run_suite_e_runtime(client, settings, speakers[0], languages[0])
    finally:
        await client.aclose()

    payload = {
        "meta": {
            "timestamp_utc": ts,
            "mode": args.mode,
            "backend": "mock" if dry_run else "live",
            "verify_stt": verify_stt,
            "speakers": speakers,
            "languages": languages,
            "trials": trials,
            "flash_model": settings.flash_model,
            "pro_model": settings.pro_model,
            "stt_model": settings.stt_model,
        },
        "suite_a_latency": suite_a_results,
        "suite_b_matrix": suite_b_results,
        "suite_c_adversarial_ab": suite_c_results,
        "suite_e_runtime": suite_e_results,
    }

    json_path = run_dir / "results.json"
    md_path = run_dir / "report.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(payload)
    md_path.write_text(md_text, encoding="utf-8")

    print("-" * 76)
    print(f"Saved JSON:     {json_path}")
    print(f"Saved Markdown: {md_path}")
    if audio_dir:
        print(f"Saved Audio:    {audio_dir}")
    print()
    print(md_text)

    failed_runtime = [k for k, v in suite_e_results.items() if not v.get("ok")]
    if failed_runtime:
        print(f"FAIL: Runtime checks failed: {failed_runtime}")
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sarvam-engineer-grade eval suite for VaniStream & bulbul:v4-pro")
    p.add_argument("--mode", choices=("quick", "standard", "full"), default="standard")
    p.add_argument("--speakers", default=None, help="Comma-separated speaker personas (default: config pro_speaker)")
    p.add_argument("--languages", default=None, help="Comma-separated language codes (default: config default_language)")
    p.add_argument("--trials", type=int, default=None, help="Override alternating latency trial count")
    p.add_argument("--verify-stt", action="store_true", help="Run saaras:v4 verbatim check on Suite B clips")
    p.add_argument("--save-audio", action="store_true", help="Save synthesized WAV files under <out>/audio/")
    p.add_argument("--skip-runtime", action="store_true", help="Skip Suite E orchestrator E2E checks")
    p.add_argument("--dry-run", action="store_true", help="Use offline MockSarvamClient (no API key needed)")
    p.add_argument("--out-dir", default="outputs/eval_suite")
    return p


def main() -> int:
    return asyncio.run(run_suite(build_parser().parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
