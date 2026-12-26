#!/usr/bin/env python3
"""Multi-Mood NoBroker Conversation Harness & Full Beta Telemetry Logger.

Simulates an end-to-end NoBroker rental / home-support call flowing across
distinct mood levels (calm -> jargon -> happy -> whisper -> sad -> angry ->
fear/urgent -> calm resolution), exercising the full Sarvam stack:

    User Turn -> Sarvam Prism (routing & mood) -> Sarvam 105B (multi-turn reply)
              -> Indic Pre-TTS Compiler & Tag Sanitizer
              -> Bulbul v4 Flash (Beat 1 runway) + Bulbul v4 Pro (/stream Beat 2+)
              -> Zero-LLM DSP Sanity Checks + -1.0 dBTP Leveling
              -> Optional Saaras v4 Verbatim STT (spoken tag-leak check)

Every API call, header, warning, request_id, transcript, acoustic metric,
gender/tag lint, and stitched WAV is saved under:

    outputs/nobroker_conv/<YYYYMMDD_HHMMSS>/
        run.log              # Full human-readable console transcript
        events.jsonl         # One JSON record per API call (Prism, 105B, Flash, Pro, STT)
        turns.jsonl          # One rich JSON record per conversation turn
        results.json         # Full structured summary + turns + mood contrast stats
        report.md            # Markdown report + paste-ready BETA_FEEDBACK_NOTES snippet
        audio/               # Per-segment WAVs, stitched turn WAVs, full_conversation.wav

Usage:
    # Offline dry-run (no API key needed)
    python scripts/nobroker_conversation.py --dry-run

    # Live full-stack 8-turn NoBroker conversation (default: saves audio + full logs)
    python scripts/nobroker_conversation.py --speakers aparna_hi_customer

    # Include Saaras v4 verbatim STT verification on every synthesized clip
    python scripts/nobroker_conversation.py --speakers aparna_hi_customer --verify-stt

    # Deterministic scripted agent lines (bypasses 105B to isolate TTS mood & jargon)
    python scripts/nobroker_conversation.py --scripted --speakers aparna_hi_customer --verify-stt

    # Fast 4-mood smoke conversation (calm, happy, whisper, angry)
    python scripts/nobroker_conversation.py --mode quick --speakers aparna_hi_customer
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vanistream.compiler import (
    VALID_EMOTION_TAGS,
    VALID_SOUND_TAGS,
    compile_script,
    detect_nested_emotion_conflicts,
    extract_tags,
    flatten_conflicting_emotions,
    split_emotion_beats,
    strip_tags,
)
from vanistream.config import Settings
from vanistream.dsp import (
    analyze_wav,
    array_to_wav_bytes,
    level_wav_dynamics,
    match_rms_and_crossfade,
    wav_bytes_to_array,
)
from vanistream.sarvam_client import (
    MockSarvamClient,
    SarvamClient,
    TTSResult,
    _gender_prompt_rule,
    infer_speaker_gender,
)

# ---------------------------------------------------------------------------
# NoBroker Multi-Mood Conversation Scenario (8 turns across mood arc)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConversationTurnSpec:
    turn_index: int
    mood_id: str
    expected_route: str  # "flash" | "pro"
    expected_emotion: str
    user_text: str
    scripted_opener: str
    scripted_beat2: str
    quick: bool = False


NOBROKER_SCENARIO: list[ConversationTurnSpec] = [
    ConversationTurnSpec(
        turn_index=1,
        mood_id="calm_transactional",
        expected_route="flash",
        expected_emotion="neutral",
        user_text=(
            "Hi, calling NoBroker support. Mera kal subah 11 baje Koramangala 2BHK ka "
            "visit confirm hai kya on 5/1? Covered parking included hai?"
        ),
        scripted_opener="जी बिल्कुल, मैं आपका Koramangala वाला visit अभी system में चेक करके confirm कर रही हूँ।",
        scripted_beat2="on 5/1 सुबह 11 बजे का slot booked है और एक covered parking spot भी included है।",
        quick=True,
    ),
    ConversationTurnSpec(
        turn_index=2,
        mood_id="neutral_jargon",
        expected_route="flash",
        expected_emotion="neutral",
        user_text=(
            "Rent ₹35,000 aur deposit ₹1.5 lakh hai, flat 1150 sq.ft ka hai. "
            "KYC, UPI payment, EMI option aur society NOC ka process kya hoga?"
        ),
        scripted_opener="अच्छा सवाल है, मैं आपको rent, deposit और paperwork का पूरा breakup साफ़-साफ़ बताती हूँ।",
        scripted_beat2="Rent ₹35,000 और deposit ₹1.5 lakh है 1150 sq.ft flat के लिए; KYC और UPI से EMI option लेकर society NOC तुरंत मिल जाएगा।",
        quick=False,
    ),
    ConversationTurnSpec(
        turn_index=3,
        mood_id="happy_excited",
        expected_route="pro",
        expected_emotion="happy",
        user_text=(
            "Arre waah! Owner ne सच में brokerage zero कर दिया और ₹35,000 rent में "
            "maintenance include कर दिया! So happy yaar!"
        ),
        scripted_opener="अरे वाह, ये सुनकर सच में बहुत खुशी हुई कि आपकी deal इतनी बढ़िया बन गई!",
        scripted_beat2="<happy>₹35,000 में maintenance included और zero brokerage — ये तो वाकई jackpot deal है! [LAUGH]</happy>",
        quick=True,
    ),
    ConversationTurnSpec(
        turn_index=4,
        mood_id="whisper_secretive",
        expected_route="pro",
        expected_emotion="whisper",
        user_text=(
            "Wait, keep this secret — Indiranagar mein koi unlisted direct-owner flat hai kya "
            "₹25,000 budget mein jo broker ke bina jaldi mil jaye?"
        ),
        scripted_opener="देखिए system में अभी आपके ₹25,000 budget के आसपास सिर्फ तीन verified listings दिख रही हैं।",
        scripted_beat2="<whisper>एक छोटा tip धीरे से दे रही हूँ — Indiranagar वाला flat आज ही lock कर लो, दो और tenants line में हैं।</whisper>",
        quick=True,
    ),
    ConversationTurnSpec(
        turn_index=5,
        mood_id="sad_disappointed",
        expected_route="pro",
        expected_emotion="sad",
        user_text=(
            "Yaar bada bura lag raha hai, flat mein bathroom leakage nikla aur painting bhi "
            "abhi tak complete nahi hui. Move-in delay ho jayega."
        ),
        scripted_opener="मैं समझ रही हूँ, shifting के ठीक पहले ऐसा होना सच में बहुत disappointing होता है।",
        scripted_beat2="<sad>owner ने अभी तक painting और leakage repair का final update नहीं दिया है... [SIGH]</sad>",
        quick=False,
    ),
    ConversationTurnSpec(
        turn_index=6,
        mood_id="angry_escalated",
        expected_route="pro",
        expected_emotion="angry",
        user_text=(
            "Bhai 3 week ho gaye! Mera ₹45,000 security deposit refund abhi tak nahi aaya "
            "aur owner phone hi nahi utha raha! This is ridiculous, escalate right now!"
        ),
        scripted_opener="आपकी नाराज़गी बिल्कुल जायज़ है, तीन हफ्ते तक refund अटका रहना किसी भी हालत में ठीक नहीं है।",
        scripted_beat2="<angry>यह देरी बिल्कुल unacceptable है — मैं अभी ₹45,000 refund के लिए senior escalation ticket raise कर रही हूँ!</angry>",
        quick=True,
    ),
    ConversationTurnSpec(
        turn_index=7,
        mood_id="fear_urgent",
        expected_route="pro",
        expected_emotion="fear",
        user_text=(
            "Urgent! Shifting truck gate pe khada hai Bengaluru mein on 5/1, UPI se ₹1,250 "
            "gate-pass fee kat gayi par SMS nahi aaya! Guard andar nahi jaane de raha!"
        ),
        scripted_opener="घबराइए मत, मैं तुरंत आपका shifting ticket और gate-pass payment live चेक कर रही हूँ।",
        scripted_beat2="<fear>जल्दी कीजिए — gate-pass ₹1,250 UPI receipt अभी मुझे बोल दीजिए ताकि guard को तुरंत approval भेजा जा सके!</fear>",
        quick=False,
    ),
    ConversationTurnSpec(
        turn_index=8,
        mood_id="calm_resolution",
        expected_route="flash",
        expected_emotion="neutral",
        user_text=(
            "Okay, gate pass mil gaya aur refund ticket bhi ban gaya. Thank you! "
            "Please give me a short wrap-up summary."
        ),
        scripted_opener="बहुत बढ़िया, सुनकर अच्छा लगा कि gate pass मिल गया और आपका issue solve हो गया।",
        scripted_beat2="आपका ₹45,000 refund escalation और Koramangala follow-up दोनों SMS पर भेज दिए गए हैं। NoBroker call करने के लिए धन्यवाद!",
        quick=False,
    ),
]

# First-person Hindi grammatical gender heuristics (Finding 5 regression detector)
_CLAUSE_BLOCK = r"(?:(?![।!?,;\n]|\b(?:आप|वो|वह|owner|मालिक|tenant|guard|उन्होंने|उसने|यह)\b).){0,35}?"
MASC_SELF_REF_RE = re.compile(
    rf"मैं{_CLAUSE_BLOCK}(?:रहा\s+हूँ|(?:कर|बता|देख|सुन|समझ|बोल|जा|आ|रख|भेज|दे|ले|पा|सक)ता\s+हूँ|रहा\s+था|गया\s+था)"
)
FEM_SELF_REF_RE = re.compile(
    rf"मैं{_CLAUSE_BLOCK}(?:रही\s+हूँ|(?:कर|बता|देख|सुन|समझ|बोल|जा|आ|रख|भेज|दे|ले|पा|सक)ती\s+हूँ|रही\s+थी|गई\s+थी)"
)
TAG_LEAK_WORDS = frozenset({t.lower() for t in VALID_EMOTION_TAGS} | {t.lower() for t in VALID_SOUND_TAGS})
SPLIT_TOKEN_RE = re.compile(r"[\s.,!?;:\"'।“”‘’\-—()\[\]<>/]+")


# ---------------------------------------------------------------------------
# Pure Helpers (unit-tested in tests/test_nobroker_conversation.py)
# ---------------------------------------------------------------------------


def peak_to_dbfs(peak_amp: float) -> float:
    return round(20.0 * math.log10(max(peak_amp, 1e-6)), 2)


def compute_chunk_gaps_ms(timestamps_sec: list[float]) -> tuple[float, float]:
    if len(timestamps_sec) < 2:
        return 0.0, 0.0
    gaps = sorted((timestamps_sec[i] - timestamps_sec[i - 1]) * 1000.0 for i in range(1, len(timestamps_sec)))
    rank = 0.95 * (len(gaps) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(gaps) - 1)
    p95 = gaps[lo] + (rank - lo) * (gaps[hi] - gaps[lo])
    return round(p95, 2), round(gaps[-1], 2)


def check_gender_agreement(text: str, expected_gender: str | None) -> list[str]:
    """Flag first-person Hindi verb slips that contradict the speaker persona's gender."""
    if not expected_gender or not text:
        return []
    plain = strip_tags(text)
    if expected_gender == "female":
        return [f"masc_self_ref:{m.group(0)}" for m in MASC_SELF_REF_RE.finditer(plain)]
    if expected_gender == "male":
        return [f"fem_self_ref:{m.group(0)}" for m in FEM_SELF_REF_RE.finditer(plain)]
    return []


def check_stt_fidelity(source_text: str, transcript: str, tags: list[str] | None = None) -> dict[str, Any]:
    src_tokens = [t for t in SPLIT_TOKEN_RE.split(strip_tags(source_text).lower()) if t]
    hyp_tokens = [t for t in SPLIT_TOKEN_RE.split(strip_tags(transcript).lower()) if t]
    src_set, hyp_set = set(src_tokens), set(hyp_tokens)

    tag_vocab = {t.lower() for t in (tags or []) if t.lower() in TAG_LEAK_WORDS} or TAG_LEAK_WORDS
    leaked_tags = sorted(w for w in tag_vocab if w in hyp_set and w not in src_set)

    joined_src, joined_hyp = "".join(src_tokens), "".join(hyp_tokens)
    latin_ratio = sum(1 for c in joined_src if "a" <= c <= "z") / max(len(joined_src), 1)
    indic_ratio = sum(1 for c in joined_hyp if "\u0900" <= c <= "\u0dff") / max(len(joined_hyp), 1)
    cross_script = latin_ratio >= 0.7 and indic_ratio >= 0.5

    recall = (len(src_set & hyp_set) / len(src_set)) if src_set else 1.0
    is_quiet = bool({"whisper", "cry", "cough"} & {t.lower() for t in (tags or [])})
    floor = 0.25 if is_quiet else 0.45
    return {
        "token_recall": round(recall, 3),
        "recall_floor": floor,
        "cross_script": cross_script,
        "low_recall": (not cross_script) and recall < floor and len(src_set) >= 3,
        "leaked_tags": leaked_tags,
    }


def build_nobroker_system_prompt(
    language_code: str,
    target_emotion: str,
    use_pro_tags: bool,
    speaker_gender: str | None,
) -> str:
    gender_rule = _gender_prompt_rule(speaker_gender)
    tag_rule = (
        "Write 'beat2' (under 300 chars) reflecting the customer's mood using AT MOST ONE emotion span "
        "from <happy>, <sad>, <angry>, <fear>, <whisper>, <shout> (close it properly, never nest or cross-close tags), "
        "plus at most one sound tag [LAUGH] or [SIGH] if natural."
        if use_pro_tags
        else "Write 'beat2' (under 220 chars) in a crisp, helpful tone with NO emotion or sound tags."
    )
    return (
        "You are Ananya, a helpful NoBroker rental & home-services voice support specialist in India. "
        f"{gender_rule}"
        f"Respond in natural Hinglish / code-mixed style matching language_code='{language_code}' "
        "(keep Hindi words in Devanagari, keep acronyms like 2BHK, KYC, UPI, EMI, NOC and rent numbers accurate). "
        "Address ONLY the user's current message; refer back to prior turns only when directly relevant, "
        "and do NOT repeat previously confirmed visits or amounts unless the user asks for a summary. "
        "Return STRICT JSON with exactly two string keys: 'opener' and 'beat2'. "
        "'opener' MUST be a full natural setup sentence (8-16 words, NO tags) giving audio runway. "
        f"Target mood: {target_emotion}. {tag_rule}"
    )


def compute_mood_contrast(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize average RMS dBFS, duration, and ch/s across Pro beats grouped by target mood."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for t in turns:
        mood = t.get("expected_emotion", "neutral")
        for seg in t.get("segments", []):
            if seg.get("role", "").startswith("pro") and not seg.get("error"):
                buckets.setdefault(mood, []).append(seg)
    summary: dict[str, Any] = {}
    for mood, segs in buckets.items():
        summary[mood] = {
            "count": len(segs),
            "avg_rms_dbfs": round(float(np.mean([s["rms_dbfs"] for s in segs])), 2),
            "avg_peak_dbfs": round(float(np.mean([s["peak_dbfs"] for s in segs])), 2),
            "avg_chars_per_sec": round(float(np.mean([s["chars_per_sec"] for s in segs])), 2),
            "clipped_count": sum(1 for s in segs if s["clipped_samples"] > 0),
            "silent_clip_count": sum(1 for s in segs if s["silent_clip"]),
        }
    return summary


# ---------------------------------------------------------------------------
# Logger Helper (console + run.log + JSONL append-only)
# ---------------------------------------------------------------------------


class RunLogger:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log_fh = (run_dir / "run.log").open("a", encoding="utf-8")
        self._events_fh = (run_dir / "events.jsonl").open("a", encoding="utf-8")
        self._turns_fh = (run_dir / "turns.jsonl").open("a", encoding="utf-8")

    def log(self, line: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
        formatted = f"[{ts}] {line}"
        print(formatted, flush=True)
        self._log_fh.write(formatted + "\n")
        self._log_fh.flush()

    def event(self, payload: dict[str, Any]) -> None:
        rec = {"ts_utc": datetime.now(timezone.utc).isoformat(), **payload}
        self._events_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._events_fh.flush()

    def turn(self, payload: dict[str, Any]) -> None:
        self._turns_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._turns_fh.flush()

    def close(self) -> None:
        self._log_fh.close()
        self._events_fh.close()
        self._turns_fh.close()


# ---------------------------------------------------------------------------
# Audio & Conversation Runner
# ---------------------------------------------------------------------------


async def timed_stream_tts(
    client: SarvamClient | MockSarvamClient,
    *,
    text: str,
    model: str,
    speaker: str,
    language_code: str,
    sample_rate: int,
) -> tuple[TTSResult, float, float]:
    timestamps: list[float] = []

    def on_chunk(data: bytes) -> None:
        if data:
            timestamps.append(time.perf_counter())

    res = await client.tts_stream(
        text=text,
        model=model,
        speaker=speaker,
        language_code=language_code,
        codec="wav",
        sample_rate=sample_rate,
        on_chunk=on_chunk,
    )
    g95, gmax = compute_chunk_gaps_ms(timestamps)
    return res, g95, gmax


def append_silence_wav(wav_bytes: bytes, pause_ms: int = 350) -> bytes:
    samples, sr = wav_bytes_to_array(wav_bytes)
    pad = np.zeros(int(sr * pause_ms / 1000.0), dtype=np.float32)
    return array_to_wav_bytes(np.concatenate([samples, pad]), sr)


def resolve_route(
    *,
    route_mode: str,
    pro_prob: float,
    emotion: str,
    acting_score: float,
    threshold: float,
    expected_route: str,
) -> str:
    """Resolve Flash vs Pro route.

    Finding 10 showed sarvam-prism's `choice` + `score` hit 8/8 customer-support moods
    while binary `noul` stayed under 0.55 on all 5 emotional turns. `hybrid` mode uses
    both signals so emotional support turns actually escalate to bulbul:v4-pro.
    """
    if route_mode == "noul":
        return "pro" if pro_prob >= threshold else "flash"
    if route_mode == "force_pro":
        return "pro" if expected_route == "pro" else "flash"
    # Default: hybrid
    if pro_prob >= threshold:
        return "pro"
    if emotion != "neutral" and acting_score >= 1.2:
        return "pro"
    return "flash"


async def run_conversation(
    client: SarvamClient | MockSarvamClient,
    settings: Settings,
    *,
    speaker: str,
    language: str,
    turns_spec: list[ConversationTurnSpec],
    scripted: bool,
    sanitize_tags: bool,
    isolate_emotions: bool,
    verify_stt: bool,
    save_audio: bool,
    logger: RunLogger,
    route_mode: str = "hybrid",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gender = infer_speaker_gender(speaker, settings.speaker_gender)
    audio_dir = (logger.run_dir / "audio" / speaker) if save_audio else None
    if audio_dir:
        audio_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, str]] = []
    turn_records: list[dict[str, Any]] = []
    stitched_all_turns: list[bytes] = []

    logger.log(
        f"Starting NoBroker conversation | speaker={speaker} (gender={gender}) | lang={language} "
        f"| turns={len(turns_spec)} | scripted={scripted} | sanitize={sanitize_tags} | verify_stt={verify_stt}"
    )

    for pos, spec in enumerate(turns_spec, start=1):
        logger.log("-" * 76)
        logger.log(
            f"Turn {pos}/{len(turns_spec)} (scenario #{spec.turn_index}) [{spec.mood_id}] "
            f"expected={spec.expected_route}/{spec.expected_emotion}"
        )
        logger.log(f"  USER: {spec.user_text}")
        turn_rec: dict[str, Any] = {
            "turn_index": spec.turn_index,
            "mood_id": spec.mood_id,
            "expected_route": spec.expected_route,
            "expected_emotion": spec.expected_emotion,
            "speaker": speaker,
            "speaker_gender": gender,
            "language": language,
            "user_text": spec.user_text,
            "scripted": scripted,
            "flags": [],
            "segments": [],
        }

        # 1. Sarvam Prism routing decision
        prism_route = spec.expected_route
        noul_route = spec.expected_route
        prism_emotion = spec.expected_emotion
        prism_prob = 0.0
        prism_score = 0.0
        prism_ms = 0.0
        prism_req_id = None
        try:
            prism = await client.decide_routing(spec.user_text)
            prism_req_id = getattr(client, "last_prism_request_id", None)
            prism_emotion = prism.emotion
            prism_prob = prism.route_to_pro_prob
            prism_score = prism.acting_score
            prism_ms = prism.latency_ms
            noul_route = "pro" if prism_prob >= settings.prism_pro_threshold else "flash"
            prism_route = resolve_route(
                route_mode=route_mode,
                pro_prob=prism_prob,
                emotion=prism_emotion,
                acting_score=prism_score,
                threshold=settings.prism_pro_threshold,
                expected_route=spec.expected_route,
            )
            logger.event({
                "turn_index": spec.turn_index, "mood_id": spec.mood_id, "stage": "prism",
                "request_id": prism_req_id, "latency_ms": prism_ms,
                "pro_prob": prism_prob, "noul_route": noul_route, "route": prism_route,
                "route_mode": route_mode, "emotion": prism_emotion,
                "acting_score": prism_score, "probabilities": prism.emotion_probabilities,
            })
            logger.log(
                f"  PRISM: route={prism_route} (mode={route_mode} noul={noul_route} prob={prism_prob:.3f}) "
                f"emotion={prism_emotion} score={prism_score:.2f} latency={prism_ms:.1f}ms req={prism_req_id}"
            )
            if prism_route != spec.expected_route:
                turn_rec["flags"].append(f"prism_route_mismatch:{prism_route}!=expected_{spec.expected_route}")
            elif noul_route != prism_route:
                turn_rec["flags"].append(f"noul_under_routed:{noul_route}->rescued_by_{route_mode}")
        except Exception as exc:
            turn_rec["flags"].append(f"prism_error:{exc}")
            logger.event({"turn_index": spec.turn_index, "stage": "prism", "error": str(exc)})
            logger.log(f"  PRISM ERROR: {exc}")

        turn_rec["prism"] = {
            "route": prism_route,
            "noul_route": noul_route,
            "route_mode": route_mode,
            "pro_prob": prism_prob,
            "emotion": prism_emotion,
            "acting_score": prism_score,
            "latency_ms": prism_ms,
            "request_id": prism_req_id,
        }

        # 2. Sarvam 105B multi-turn reply (or curated scripted agent reply)
        use_pro_tags = (spec.expected_route == "pro") if scripted else (prism_route == "pro")
        raw_opener = ""
        raw_beat2 = ""
        llm_ms = 0.0
        llm_req_id = None
        if scripted:
            raw_opener = spec.scripted_opener
            raw_beat2 = spec.scripted_beat2
            logger.log(f"  SCRIPTED AGENT opener={raw_opener}")
            logger.log(f"  SCRIPTED AGENT beat2 ={raw_beat2}")
        else:
            sys_prompt = build_nobroker_system_prompt(
                language_code=language,
                target_emotion=spec.expected_emotion if use_pro_tags else "neutral",
                use_pro_tags=use_pro_tags,
                speaker_gender=gender,
            )
            try:
                raw_opener, raw_beat2, llm_ms = await client.compose_two_beat_reply(
                    user_text=spec.user_text,
                    emotion=prism_emotion,
                    language_code=language,
                    use_pro_tags=use_pro_tags,
                    speaker_gender=gender,
                    history=history[-8:],  # Last 4 turns of continuity
                    system_prompt_override=sys_prompt,
                )
                llm_req_id = getattr(client, "last_llm_request_id", None)
                logger.event({
                    "turn_index": spec.turn_index, "mood_id": spec.mood_id, "stage": "llm_105b",
                    "request_id": llm_req_id, "latency_ms": llm_ms,
                    "raw_opener": raw_opener, "raw_beat2": raw_beat2,
                    "history_len": len(history[-8:]),
                })
                logger.log(f"  105B ({llm_ms:.1f}ms req={llm_req_id}):")
                logger.log(f"    opener: {raw_opener}")
                logger.log(f"    beat2 : {raw_beat2}")
            except Exception as exc:
                turn_rec["flags"].append(f"llm_error:{exc}")
                logger.event({"turn_index": spec.turn_index, "stage": "llm_105b", "error": str(exc)})
                logger.log(f"  105B ERROR: {exc}")
                raw_opener = spec.scripted_opener
                raw_beat2 = spec.scripted_beat2

        # Keep multi-turn memory clean (plain spoken text, no tags)
        history.append({"role": "user", "content": spec.user_text})
        history.append({
            "role": "assistant",
            "content": json.dumps(
                {"opener": strip_tags(raw_opener), "beat2": strip_tags(raw_beat2)},
                ensure_ascii=False,
            ),
        })

        # 3. Compiler normalization, tag linting & gender check
        nested_conflicts = detect_nested_emotion_conflicts(raw_beat2)
        if nested_conflicts:
            turn_rec["flags"].append(f"llm_nested_tag_conflict:{nested_conflicts}")
        gender_slips = check_gender_agreement(f"{raw_opener} {raw_beat2}", gender)
        if gender_slips:
            turn_rec["flags"].append(f"gender_slip:{gender_slips}")
            logger.log(f"  ⚠ GENDER SLIP DETECTED: {gender_slips}")

        sanitized_beat2 = raw_beat2
        sanitized_winners: list[str] = []
        if sanitize_tags and raw_beat2:
            sanitized_beat2, sanitized_winners = flatten_conflicting_emotions(raw_beat2)
            if sanitized_winners:
                logger.log(f"  SANITIZED tags -> {sanitized_winners}")

        opener_chunks = compile_script(strip_tags(raw_opener), language_code=language, max_chars=settings.max_pro_chunk_chars)
        beat2_chunks = compile_script(sanitized_beat2, language_code=language, max_chars=settings.max_pro_chunk_chars)
        opener_text = " ".join(c.text for c in opener_chunks).strip()
        pro_inputs: list[str] = []
        norm_changes: list[str] = [chg for c in opener_chunks + beat2_chunks for chg in c.normalized_changes]
        unknown_tags: list[str] = [u for c in beat2_chunks for u in c.unknown_tags]
        if unknown_tags:
            turn_rec["flags"].append(f"unknown_tags:{unknown_tags}")

        for c in beat2_chunks:
            if use_pro_tags and isolate_emotions and c.has_multi_emotion_shift:
                pro_inputs.extend(split_emotion_beats(c.text, max_chars=settings.max_pro_chunk_chars))
            elif c.text.strip():
                pro_inputs.append(c.text.strip())

        turn_rec["llm"] = {
            "latency_ms": llm_ms,
            "request_id": llm_req_id,
            "raw_opener": raw_opener,
            "raw_beat2": raw_beat2,
            "compiled_opener": opener_text,
            "sanitized_beat2": sanitized_beat2,
            "sanitized_winners": sanitized_winners,
            "nested_conflicts": nested_conflicts,
            "unknown_tags": unknown_tags,
            "normalized_changes": norm_changes,
            "gender_slips": gender_slips,
        }

        # 4. Synthesize Beat 1 (Flash) and Beat 2+ (Pro when routed to Pro, else Flash)
        seg_jobs: list[tuple[str, str, str]] = []
        if opener_text:
            seg_jobs.append(("flash_opener", settings.flash_model, opener_text))
        for bi, btext in enumerate(pro_inputs, start=1):
            role = f"pro_beat_{bi}" if use_pro_tags else f"flash_beat_{bi}"
            model = settings.pro_model if use_pro_tags else settings.flash_model
            seg_jobs.append((role, model, btext))

        turn_wavs: list[bytes] = []
        flash_dur_ms = 0.0
        first_pro_pcm_ttfa_ms: float | None = None

        for role, model, seg_text in seg_jobs:
            tags_in_seg, _ = extract_tags(seg_text)
            try:
                res, g95, gmax = await timed_stream_tts(
                    client,
                    text=seg_text,
                    model=model,
                    speaker=speaker,
                    language_code=language,
                    sample_rate=settings.sample_rate,
                )
                dsp = analyze_wav(res.audio_bytes, seg_text)
                pcm_ttfa = res.pcm_ttfa_ms if res.pcm_ttfa_ms is not None else res.ttfa_ms
                silent_clip = bool(dsp.is_clipped and not res.warnings)
                rtf = round(res.total_ms / max(dsp.duration_sec * 1000.0, 1.0), 3)

                if role == "flash_opener":
                    flash_dur_ms = dsp.duration_sec * 1000.0
                elif role.startswith("pro") and first_pro_pcm_ttfa_ms is None:
                    first_pro_pcm_ttfa_ms = pcm_ttfa

                seg_path = None
                if audio_dir:
                    seg_path = audio_dir / f"turn_{spec.turn_index:02d}_{spec.mood_id}_{role}.wav"
                    seg_path.write_bytes(res.audio_bytes)
                turn_wavs.append(res.audio_bytes)

                stt_info = None
                if verify_stt:
                    try:
                        stt = await client.transcribe(
                            res.audio_bytes,
                            filename=f"turn_{spec.turn_index:02d}_{role}.wav",
                            language_code=language,
                            mode="verbatim",
                        )
                        fidelity = check_stt_fidelity(seg_text, stt.transcript, tags=tags_in_seg)
                        stt_info = {
                            "transcript": stt.transcript,
                            "latency_ms": stt.latency_ms,
                            "request_id": stt.request_id,
                            **fidelity,
                        }
                        logger.event({
                            "turn_index": spec.turn_index, "mood_id": spec.mood_id, "stage": "stt",
                            "role": role, **stt_info,
                        })
                        if fidelity["leaked_tags"]:
                            turn_rec["flags"].append(f"tag_leak({role}):{fidelity['leaked_tags']}")
                        if fidelity["low_recall"]:
                            turn_rec["flags"].append(f"low_stt_recall({role}):{fidelity['token_recall']}")
                    except Exception as stt_exc:
                        stt_info = {"error": str(stt_exc)}
                        logger.event({"turn_index": spec.turn_index, "stage": "stt", "role": role, "error": str(stt_exc)})

                if silent_clip:
                    turn_rec["flags"].append(f"silent_clip({role})")
                if "too_slow_possible_babble_or_silence" in dsp.anomalies:
                    turn_rec["flags"].append(f"slow_cadence({role}):{dsp.chars_per_sec:.2f}ch/s")
                if res.warnings:
                    turn_rec["flags"].append(f"tts_warn({role}):{res.warnings}")

                seg_rec = {
                    "role": role,
                    "model": model,
                    "text": seg_text,
                    "tags": tags_in_seg,
                    "request_id": res.request_id,
                    "warnings": res.warnings,
                    "first_byte_ms": res.ttfa_ms,
                    "pcm_ttfa_ms": pcm_ttfa,
                    "total_ms": res.total_ms,
                    "rtf": rtf,
                    "chunk_count": res.chunk_count,
                    "first_chunk_bytes": res.first_chunk_bytes,
                    "chunk_gap_p95_ms": g95,
                    "chunk_gap_max_ms": gmax,
                    "duration_sec": round(dsp.duration_sec, 2),
                    "chars_per_sec": round(dsp.chars_per_sec, 2),
                    "rms_dbfs": round(dsp.rms_dbfs, 2),
                    "peak_dbfs": peak_to_dbfs(dsp.peak_amplitude),
                    "crest_factor_db": round(dsp.crest_factor_db, 2),
                    "clipped_samples": dsp.clipped_samples,
                    "silent_clip": silent_clip,
                    "trailing_silence_sec": round(dsp.trailing_silence_sec, 2),
                    "anomalies": dsp.anomalies,
                    "stt": stt_info,
                    "saved_audio": str(seg_path) if seg_path else None,
                    "error": None,
                }
                turn_rec["segments"].append(seg_rec)
                logger.event({
                    "turn_index": spec.turn_index, "mood_id": spec.mood_id, "stage": "tts",
                    **{k: v for k, v in seg_rec.items() if k != "saved_audio"},
                })
                logger.log(
                    f"  TTS [{role:12s}] model={model} dur={dsp.duration_sec:.2f}s ch/s={dsp.chars_per_sec:.1f} "
                    f"rms={dsp.rms_dbfs:.1f}dB peak={peak_to_dbfs(dsp.peak_amplitude):.1f}dB "
                    f"clip={dsp.clipped_samples} pcm_ttfa={pcm_ttfa:.1f}ms jitter95={g95:.1f}ms "
                    f"warn={res.warnings} req={res.request_id}"
                )
                if stt_info and not stt_info.get("error"):
                    logger.log(
                        f"    STT verbatim ({stt_info['latency_ms']:.1f}ms recall={stt_info['token_recall']} "
                        f"leaks={stt_info['leaked_tags']}): {stt_info['transcript']}"
                    )
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                req_id = getattr(exc, "request_id", None)
                err_str = f"HTTP {status}: {exc}" if status else str(exc)
                turn_rec["flags"].append(f"tts_error({role}):{err_str}")
                turn_rec["segments"].append({
                    "role": role, "model": model, "text": seg_text, "request_id": req_id, "error": err_str,
                })
                logger.event({
                    "turn_index": spec.turn_index, "mood_id": spec.mood_id, "stage": "tts",
                    "role": role, "model": model, "request_id": req_id, "error": err_str,
                })
                logger.log(f"  TTS ERROR [{role}]: {err_str}")

        runway_ms = (
            round(flash_dur_ms - first_pro_pcm_ttfa_ms, 1)
            if flash_dur_ms > 0 and first_pro_pcm_ttfa_ms is not None
            else None
        )
        turn_rec["runway_margin_ms"] = runway_ms
        if runway_ms is not None and runway_ms < 0:
            turn_rec["flags"].append(f"negative_runway:{runway_ms}ms")

        # Stitch full turn WAV (dynamic-leveled crossfade) for easy ear review
        if audio_dir and turn_wavs:
            stitched = turn_wavs[0]
            for next_wav in turn_wavs[1:]:
                stitched = match_rms_and_crossfade(stitched, next_wav, crossfade_ms=settings.crossfade_ms)
            stitched = level_wav_dynamics(stitched, ceiling=0.891)
            turn_wav_path = audio_dir / f"turn_{spec.turn_index:02d}_{spec.mood_id}_FULL.wav"
            turn_wav_path.write_bytes(stitched)
            turn_rec["stitched_turn_audio"] = str(turn_wav_path)
            stitched_all_turns.append(stitched)

        turn_records.append(turn_rec)
        logger.turn(turn_rec)

    full_conv_path = None
    if audio_dir and stitched_all_turns:
        combo = stitched_all_turns[0]
        for nxt in stitched_all_turns[1:]:
            combo = append_silence_wav(combo, pause_ms=420)
            s1, sr1 = wav_bytes_to_array(combo)
            s2, _ = wav_bytes_to_array(nxt)
            combo = array_to_wav_bytes(np.concatenate([s1, s2]), sr1)
        full_conv_path = audio_dir / "full_conversation.wav"
        full_conv_path.write_bytes(combo)
        logger.log(f"Saved full stitched conversation: {full_conv_path}")

    summary = {
        "speaker": speaker,
        "speaker_gender": gender,
        "language": language,
        "total_turns": len(turn_records),
        "prism_route_accuracy": round(
            sum(1 for t in turn_records if t["prism"]["route"] == t["expected_route"]) / max(len(turn_records), 1),
            3,
        ),
        "flagged_turns": sum(1 for t in turn_records if t["flags"]),
        "silent_clips": sum(
            1 for t in turn_records for s in t["segments"] if not s.get("error") and s.get("silent_clip")
        ),
        "warnings_count": sum(
            len(s.get("warnings") or []) for t in turn_records for s in t["segments"] if not s.get("error")
        ),
        "gender_slips": sum(len(t["llm"]["gender_slips"]) for t in turn_records),
        "mood_contrast": compute_mood_contrast(turn_records),
        "full_conversation_audio": str(full_conv_path) if full_conv_path else None,
    }
    return turn_records, summary


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------


def render_report(meta: dict[str, Any], summaries: list[dict[str, Any]], turns: list[dict[str, Any]]) -> str:
    lines = [
        "# NoBroker Multi-Mood Conversation — Beta Findings Report",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Backend:** `{meta['backend']}` | **Mode:** `{meta['mode']}` | **Scripted:** `{meta['scripted']}` | **Sanitize Tags:** `{meta['sanitize_tags']}` | **Verify STT:** `{meta['verify_stt']}`",
        f"- **Speakers:** {', '.join(f'`{s}`' for s in meta['speakers'])} | **Language:** `{meta['language']}`",
        f"- **Models:** Flash=`{meta['flash_model']}`, Pro=`{meta['pro_model']}`, LLM=`{meta['llm_model']}`, Prism=`{meta['prism_model']}`, STT=`{meta['stt_model']}`",
        "- **Raw Logs:** `run.log`, `events.jsonl` (every API call), `turns.jsonl` (per-turn trace), `results.json`",
        "",
        "## 1 · Per-Speaker Summary",
        "",
        "| Speaker | Gender | Turns | Prism Route Acc | Flagged Turns | Silent Clips | TTS Warnings | Gender Slips |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['speaker']}` | `{s['speaker_gender']}` | {s['total_turns']} "
            f"| {s['prism_route_accuracy'] * 100:.0f}% | {s['flagged_turns']} "
            f"| {s['silent_clips']} | {s['warnings_count']} | {s['gender_slips']} |"
        )
    lines.append("")

    lines += ["## 2 · Turn-by-Turn Mood & Routing Arc", ""]
    lines += [
        "| # | Speaker | Mood | Expected | Prism Route (P) | Prism Emotion | Runway (ms) | Flags |",
        "|---:|---|---|---|---|---|---:|---|",
    ]
    for t in turns:
        p = t["prism"]
        rw = f"{t['runway_margin_ms']:+.0f}" if t.get("runway_margin_ms") is not None else "—"
        flags_str = ", ".join(t["flags"]) if t["flags"] else "ok"
        lines.append(
            f"| {t['turn_index']} | `{t['speaker']}` | `{t['mood_id']}` "
            f"| `{t['expected_route']}/{t['expected_emotion']}` "
            f"| `{p['route']}` ({p['pro_prob']:.2f}) | `{p['emotion']}` ({p['acting_score']:.1f}) "
            f"| {rw} | {flags_str} |"
        )
    lines.append("")

    lines += ["## 3 · Segment Acoustic, Warning & STT Log", ""]
    lines += [
        "| Turn | Speaker | Role | Model | dur (s) | ch/s | RMS | Peak | Clip | warn | Anomalies | STT | `request_id` |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    findings: list[str] = []
    for t in turns:
        for s in t["segments"]:
            if s.get("error"):
                lines.append(f"| {t['turn_index']} | `{t['speaker']}` | `{s['role']}` | `{s['model']}` | — | — | — | — | — | — | ERROR: {s['error']} | — | `{s.get('request_id')}` |")
                findings.append(f"- `{s.get('request_id')}` (Turn {t['turn_index']} `{t['mood_id']}`, `{s['role']}`): **{s['error']}**")
                continue
            stt_col = "—"
            stt = s.get("stt")
            if stt:
                if stt.get("error"):
                    stt_col = f"ERR:{stt['error'][:20]}"
                elif stt.get("leaked_tags"):
                    stt_col = f"LEAK:{','.join(stt['leaked_tags'])}"
                elif stt.get("low_recall"):
                    stt_col = f"LOW_RECALL:{stt['token_recall']}"
                elif stt.get("cross_script"):
                    stt_col = "x-script (ok)"
                else:
                    stt_col = f"ok ({stt['token_recall']})"
            warn_s = ", ".join(s["warnings"]) if s["warnings"] else "[]"
            anom_s = ", ".join(s["anomalies"]) if s["anomalies"] else "ok"
            lines.append(
                f"| {t['turn_index']} | `{t['speaker']}` | `{s['role']}` | `{s['model']}` "
                f"| {s['duration_sec']:.2f} | {s['chars_per_sec']:.2f} | {s['rms_dbfs']:.1f} | {s['peak_dbfs']:.1f} "
                f"| {s['clipped_samples']}{' (silent)' if s['silent_clip'] else ''} | {warn_s} | {anom_s} | {stt_col} | `{s['request_id']}` |"
            )
            if s["silent_clip"] or s["anomalies"] or s["warnings"] or (stt and (stt.get("leaked_tags") or stt.get("low_recall"))):
                findings.append(
                    f"- `{s['request_id']}` (`{t['speaker']}`, Turn {t['turn_index']} `{t['mood_id']}`, `{s['role']}`): "
                    f"`dur={s['duration_sec']:.2f}s`, `ch/s={s['chars_per_sec']:.2f}`, `rms={s['rms_dbfs']:.1f} dBFS`, "
                    f"`peak={s['peak_dbfs']:.1f} dBFS`, `clip={s['clipped_samples']}`, `warn={s['warnings']}`, `anomalies={s['anomalies']}`"
                )
        if t["llm"]["gender_slips"]:
            findings.append(
                f"- `{t['llm'].get('request_id')}` (`{t['speaker']}`, Turn {t['turn_index']} `{t['mood_id']}`, 105B): "
                f"gender grammar slip `{t['llm']['gender_slips']}`"
            )
        if t["llm"]["nested_conflicts"]:
            findings.append(
                f"- `{t['llm'].get('request_id')}` (`{t['speaker']}`, Turn {t['turn_index']} `{t['mood_id']}`, 105B): "
                f"nested/conflicting tags emitted `{t['llm']['nested_conflicts']}`"
            )
    lines.append("")

    lines += ["## 4 · Mood Contrast Profile (Pro Beats)", ""]
    lines += [
        "| Speaker | Mood | n | Avg RMS (dBFS) | Avg Peak (dBFS) | Avg ch/s | Clipped | Silent Clips |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        for mood, m in s["mood_contrast"].items():
            lines.append(
                f"| `{s['speaker']}` | `{mood}` | {m['count']} | {m['avg_rms_dbfs']:.1f} "
                f"| {m['avg_peak_dbfs']:.1f} | {m['avg_chars_per_sec']:.2f} | {m['clipped_count']} | {m['silent_clip_count']} |"
            )
    lines.append("")

    lines += ["## 5 · Conversation Transcript (with Compiler Changes)", ""]
    for t in turns:
        lines.append(f"### Turn {t['turn_index']} — `{t['mood_id']}` (`{t['speaker']}`)")
        lines.append(f"- **User:** {t['user_text']}")
        lines.append(f"- **Agent opener (`Flash`):** {t['llm']['raw_opener']}")
        lines.append(f"- **Agent beat2 (raw):** {t['llm']['raw_beat2']}")
        if t["llm"]["sanitized_beat2"] != t["llm"]["raw_beat2"]:
            lines.append(f"- **Agent beat2 (sanitized):** {t['llm']['sanitized_beat2']}")
        if t["llm"]["normalized_changes"]:
            lines.append(f"- **Compiler changes:** `{t['llm']['normalized_changes']}`")
        if t["flags"]:
            lines.append(f"- **Flags:** `{t['flags']}`")
        lines.append("")

    if findings:
        lines += ["## 6 · Paste-Ready `BETA_FEEDBACK_NOTES.md` Snippet", ""]
        lines.extend(findings)
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a multi-mood NoBroker conversation and log all beta findings")
    p.add_argument("--mode", choices=("quick", "full"), default="full", help="quick=4 moods, full=8 moods")
    p.add_argument("--speakers", default=None, help="Comma-separated speaker personas (default: config pro_speaker)")
    p.add_argument("--language", default=None, help="Language code (default: config default_language)")
    p.add_argument(
        "--route-mode",
        choices=("hybrid", "noul", "force_pro"),
        default="hybrid",
        help="hybrid uses Prism choice+score to rescue under-routed support moods; noul uses raw noul>=threshold; force_pro routes all emotional turns to Pro",
    )
    p.add_argument("--scripted", action="store_true", help="Bypass 105B and use curated NoBroker agent lines")
    p.add_argument("--no-sanitize", action="store_true", help="Send raw 105B tags without flatten_conflicting_emotions")
    p.add_argument("--no-isolate", action="store_true", help="Keep stacked emotions in one Pro request")
    p.add_argument("--verify-stt", action="store_true", help="Transcribe every clip with saaras:v4 (verbatim)")
    p.add_argument("--no-save-audio", action="store_true", help="Skip saving WAV files")
    p.add_argument("--dry-run", action="store_true", help="Run offline using MockSarvamClient")
    p.add_argument("--out-dir", default="outputs/nobroker_conv")
    return p


async def run_cli(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    dry_run = args.dry_run or not settings.sarvam_api_key
    if not args.dry_run and not settings.sarvam_api_key:
        print("ERROR: Set SARVAM_API_KEY in .env/environment, or pass --dry-run for offline testing.")
        return 1

    speakers = [s.strip() for s in (args.speakers or settings.pro_speaker).split(",") if s.strip()]
    language = args.language or settings.default_language
    turns_spec = [t for t in NOBROKER_SCENARIO if args.mode == "full" or t.quick]
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) / ts
    logger = RunLogger(run_dir)
    client: SarvamClient | MockSarvamClient = MockSarvamClient(settings) if dry_run else SarvamClient(settings)
    if dry_run:
        client.simulated_flash_ttfa_ms = 20.0
        client.simulated_pro_ttfa_ms = 60.0

    all_summaries: list[dict[str, Any]] = []
    all_turns: list[dict[str, Any]] = []
    try:
        for speaker in speakers:
            t_recs, summ = await run_conversation(
                client,
                settings,
                speaker=speaker,
                language=language,
                turns_spec=turns_spec,
                scripted=args.scripted,
                sanitize_tags=not args.no_sanitize,
                isolate_emotions=not args.no_isolate,
                verify_stt=args.verify_stt,
                save_audio=not args.no_save_audio,
                logger=logger,
                route_mode=args.route_mode,
            )
            all_summaries.append(summ)
            all_turns.extend(t_recs)

        meta = {
            "timestamp_utc": ts,
            "backend": "mock" if dry_run else "live",
            "mode": args.mode,
            "route_mode": args.route_mode,
            "scripted": args.scripted,
            "sanitize_tags": not args.no_sanitize,
            "isolate_emotions": not args.no_isolate,
            "verify_stt": args.verify_stt,
            "speakers": speakers,
            "language": language,
            "flash_model": settings.flash_model,
            "pro_model": settings.pro_model,
            "llm_model": settings.llm_model,
            "prism_model": settings.prism_model,
            "stt_model": settings.stt_model,
        }
        (run_dir / "results.json").write_text(
            json.dumps({"meta": meta, "summaries": all_summaries, "turns": all_turns}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report_md = render_report(meta, all_summaries, all_turns)
        (run_dir / "report.md").write_text(report_md, encoding="utf-8")

        logger.log("=" * 76)
        logger.log(f"Saved report : {run_dir / 'report.md'}")
        logger.log(f"Saved logs   : {run_dir / 'run.log'}, {run_dir / 'events.jsonl'}, {run_dir / 'turns.jsonl'}")
        logger.log(f"Saved JSON   : {run_dir / 'results.json'}")
        if not args.no_save_audio:
            logger.log(f"Saved audio  : {run_dir / 'audio'}")
        return 0
    finally:
        logger.close()
        await client.aclose()


def main() -> int:
    return asyncio.run(run_cli(build_parser().parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
