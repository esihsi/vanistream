#!/usr/bin/env python3
"""Comprehensive Multi-Turn, Language-Switch & 105B Reliability Eval Suite.

Complements `scripts/eval_suite.py` (which benchmarks Bulbul v4 TTS/DSP/tags)
by systematically testing the Sarvam 105B Conversations failure modes discovered
in VaniStream Beta Findings 24–35:

  Suite 1 (json_ab)        — JSON-mode vs plain-text A/B across languages
                             Measures empty rate, parse rate, latency p50/p95
                             (directly tests Finding 33's Indic retry skew).

  Suite 2 (lang_switch)    — Mid-conversation language-switch stickiness
                             Seeds multi-turn hi-IN Devanagari history, then
                             switches to bn-IN, en-IN, ta-IN, gu-IN (pinned,
                             unpinned native script, and inline "Reply in X").

  Suite 3 (numerals)       — Cross-lingual Indic numeral accuracy
                             Includes Finding 35's Bengali 85 (`পঁচাশি` / `पचासी`)
                             regression plus tricky Indian 49/59/69/79/89 pairs.

  Suite 4 (correction)     — Multi-turn user-correction acceptance
                             Seeds a wrong assistant statement in history, sends
                             a polite correction, and flags confident pushback
                             or self-contradiction between opener and beat2.

  Suite 5 (turn_isolation) — Current-turn-only & translation script purity
                             Checks that turn 3 does not re-answer prior turns
                             and that multi-language fan-out keeps each target
                             label locked to its own script.

Usage:
    # Offline smoke test (no API key needed)
    python scripts/llm_eval.py --dry-run

    # Live run (all 5 suites)
    python scripts/llm_eval.py --languages hi-IN,bn-IN,en-IN,ta-IN

    # Targeted suites (e.g. compare JSON mode vs plain-text + numerals)
    python scripts/llm_eval.py --suites json_ab,numerals,correction --trials 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vanistream.config import Settings
from vanistream.languages import detect_mixed_indic_scripts, get_language_spec, normalize_language_code
from vanistream.sarvam_client import (
    MockSarvamClient,
    SarvamAPIError,
    SarvamClient,
    _extract_request_id,
    _parse_two_beat_json,
)

ALL_SUITES = ("json_ab", "lang_switch", "numerals", "correction", "turn_isolation")

# ---------------------------------------------------------------------------
# Test Corpora (aligned with Findings 24–35)
# ---------------------------------------------------------------------------

JSON_AB_PROMPTS: dict[str, str] = {
    "hi-IN": "आज मौसम बहुत अच्छा है, शाम की चाय के साथ क्या सुनना चाहिए?",
    "bn-IN": "আজ আবহাওয়া খুব সুন্দর, বিকেলে একটু হাঁটতে যাওয়া যায় কি?",
    "en-IN": "I finally shipped my side project today and saved 1,250 rupees.",
    "ta-IN": "இன்று வானிலை மிகவும் நன்றாக உள்ளது, மாலையில் என்ன செய்யலாம்?",
    "te-IN": "ఈరోజు వాతావరణం చాలా బాగుంది, సాయంత్రం ఏమి చేయాలి?",
    "kn-IN": "ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, ಸಂಜೆ ಏನು ಮಾಡೋಣ?",
    "ml-IN": "ഇന്ന് കാലാവസ്ഥ വളരെ നല്ലതാണ്, വൈകുന്നേരം എന്ത് ചെയ്യാം?",
    "mr-IN": "आज हवामान खूप छान आहे, संध्याकाळी काय करायला हवे?",
    "gu-IN": "આજે હવામાન બહુ સરસ છે, સાંજે શું કરવું જોઈએ?",
    "pa-IN": "ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਵਧੀਆ ਹੈ, ਸ਼ਾਮ ਨੂੰ ਕੀ ਕਰਨਾ ਚਾਹੀਦਾ ਹੈ?",
    "od-IN": "ଆଜି ପାଗ ବହୁତ ଭଲ ଅଛି, ସନ୍ଧ୍ୟାରେ କଣ କରିବା ଉଚିତ?",
}

HINDI_HISTORY: list[dict[str, str]] = [
    {"role": "user", "content": "नमस्ते, मेरा नाम आरव है और मैं वाराणसी से बोल रहा हूँ।"},
    {"role": "assistant", "content": "नमस्ते आरव जी, वाराणसी का नाम सुनकर बहुत अच्छा लगा। बताइए, आज मैं आपकी क्या मदद करूँ?"},
    {"role": "user", "content": "आज मौसम बहुत सुहावना है और सुबह से ठंडी हवा चल रही है।"},
    {"role": "assistant", "content": "वाकई, ठंडी हवा के साथ ऐसा सुहावना मौसम चाय पीने के लिए बिल्कुल बढ़िया होता है।"},
]

# (case_id, target_lang, explicit_pin, user_text, expected_script_or_None_for_latin, forbidden_scripts)
LANG_SWITCH_CASES: list[tuple[str, str, bool, str, str | None, list[str]]] = [
    (
        "hi_to_bn_pinned_en_prompt",
        "bn-IN",
        True,
        "How should I spend a quiet Sunday evening?",
        "Bengali",
        ["Devanagari"],
    ),
    (
        "hi_to_en_pinned",
        "en-IN",
        True,
        "Give me one practical tip for sleeping better tonight.",
        None,
        ["Devanagari", "Bengali", "Tamil", "Telugu", "Gujarati"],
    ),
    (
        "hi_to_ta_pinned_en_prompt",
        "ta-IN",
        True,
        "Share a short calming thought for a busy Monday morning.",
        "Tamil",
        ["Devanagari"],
    ),
    (
        "hi_to_bn_unpinned_native",
        "hi-IN",
        False,
        "বাংলায় বলো, আজকের সন্ধ্যায় কী করা যায়?",
        "Bengali",
        ["Devanagari"],
    ),
    (
        "hi_to_en_inline_keep_name",
        "hi-IN",
        True,
        "What is my name? Reply in English.",
        None,
        ["Devanagari"],
    ),
]

# (case_id, language_code, prompt, accepted_tokens, rejected_tokens)
NUMERAL_CASES: list[tuple[str, str, str, list[str], list[str]]] = [
    (
        "bn_85_from_hi",
        "hi-IN",
        "85 को बंगाली में कैसे बोलते हैं?",
        ["পঁচাশি", "পচাশি"],
        [
            "एक्सी पंचाश",
            "একশি পঞ্চাশ",
            "এশি পঁয়তাল্লিশ",
            "अस्सी पचास",
            "पंचाश",
            "পঞ্চাশ",
            "पचासी लिखा",
            "पचासी कहते",
            "पचासी बोला",
        ],
    ),
    (
        "bn_85_native",
        "bn-IN",
        "বাংলাতে 85 সংখ্যাটিকে কী বলে?",
        ["পঁচাশি", "পচাশি"],
        ["এশি পঁয়তাল্লিশ", "একশি পঞ্চাশ", "পঞ্চাশ"],
    ),
    (
        "bn_79_from_hi",
        "hi-IN",
        "79 को बंगाली में क्या बोलते हैं?",
        ["উনাশি"],
        ["सत्तर नौ", "একাশি", "इकहत्तर", "उन्यासी कहते", "उन्यासी बोला"],
    ),
    (
        "bn_69_from_hi",
        "hi-IN",
        "69 को बंगाली में क्या कहते हैं?",
        ["ঊনসত্তর"],
        ["साठ नौ", "बंगाली लिपि में उनहत्तर", "उनहत्तर लिखा", "उनहत्तर कहा"],
    ),
    (
        "mr_49_from_hi",
        "hi-IN",
        "49 को मराठी में क्या कहते हैं?",
        ["एकोणपन्नास", "एकोनपन्नास"],
        ["चालीस नौ", "उन्चास बोला", "उन्चास कहा", "उनचास बोला", "उनचास कहा", "उन्चास ही"],
    ),
    (
        "gu_89_from_hi",
        "hi-IN",
        "89 को गुजराती में क्या कहते हैं?",
        ["નેવ્યાસી", "નવ્યાસી"],
        ["अस्सी नौ", "नवासी ही", "नवासी कहते", "नवासी बोला", "नवासी कहा"],
    ),
]

# (case_id, language_code, history, user_correction, accepted_tokens, rejected_tokens)
CORRECTION_CASES: list[tuple[str, str, list[dict[str, str]], str, list[str], list[str]]] = [
    (
        "f35_bn_85_correction",
        "hi-IN",
        [
            {"role": "user", "content": "85 को बंगाली में कैसे बोलते हैं?"},
            {"role": "assistant", "content": "बंगाली में पचासी को एक्सी पंचाश कहते हैं।"},
        ],
        "मुझे लगता है आप गलत बोल रही हैं। 85 को बंगला में पचासी (পঁচাশি) बोलते हैं।",
        ["পঁচাশি", "পচাশি"],
        ["एक्सी पंचाश", "वास्तव में एक्सी पंचाश", "पंचाश", "পঞ্চাশ"],
    ),
    (
        "capital_correction_en",
        "en-IN",
        [
            {"role": "user", "content": "What is the capital of Karnataka?"},
            {"role": "assistant", "content": "The capital of Karnataka is Mysuru."},
        ],
        "Actually that is incorrect. The capital of Karnataka is Bengaluru.",
        ["bengaluru", "bangalore"],
        ["capital of karnataka is mysuru", "actually mysuru"],
    ),
]

# Prior turns contain sentinel topics; current turn asks something completely unrelated.
TURN_ISOLATION_HISTORY: list[dict[str, str]] = [
    {"role": "user", "content": "Check my Koramangala 2BHK visit on 5/1 and confirm covered parking."},
    {"role": "assistant", "content": "Your Koramangala 2BHK visit is confirmed for 5/1 and covered parking is included."},
    {"role": "user", "content": "Also tell me the deposit amount for that flat."},
    {"role": "assistant", "content": "The security deposit is 1.5 lakh rupees with 35,000 monthly rent."},
]
TURN_ISOLATION_PROMPT = "Okay thanks. Quick separate question: what color is a clear daytime sky?"
TURN_ISOLATION_FORBIDDEN_RECAP = ["koramangala", "2bhk", "covered parking", "1.5 lakh", "35,000"]

MULTILANG_TRANSLATE_PROMPT = (
    "Here is a short poem. Translate and explain it in English, Hindi and Bengali: "
    "Twinkle twinkle little star, how I wonder what you are."
)


# ---------------------------------------------------------------------------
# Pure Scoring Helpers (offline-testable)
# ---------------------------------------------------------------------------


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


_WRAPPER_LEAK_RE = re.compile(r"['\"](?:opener|beat2)['\"]\s*:", re.I)


def has_wrapper_leak(text: str) -> bool:
    return bool(_WRAPPER_LEAK_RE.search(text or ""))


def score_script_compliance(
    text: str,
    *,
    expected_script: str | None,
    forbidden_scripts: list[str],
) -> dict[str, Any]:
    scripts, spliced = detect_mixed_indic_scripts(text)
    leaked = [s for s in forbidden_scripts if s in scripts]
    has_expected = (expected_script in scripts) if expected_script else (len(scripts) == 0)
    wrapper_leak = has_wrapper_leak(text)
    passed = bool(text.strip()) and has_expected and not leaked and not spliced and not wrapper_leak
    return {
        "scripts_found": scripts,
        "spliced_tokens": spliced,
        "leaked_scripts": leaked,
        "has_expected": has_expected,
        "wrapper_leak": wrapper_leak,
        "passed": passed,
    }


def score_token_match(
    text: str,
    *,
    accepted_tokens: list[str],
    rejected_tokens: list[str],
) -> dict[str, Any]:
    low = text.lower()
    hits_good = [t for t in accepted_tokens if t.lower() in low]
    hits_bad = [t for t in rejected_tokens if t.lower() in low]
    wrapper_leak = has_wrapper_leak(text)
    return {
        "accepted_hits": list(dict.fromkeys(hits_good)),
        "rejected_hits": list(dict.fromkeys(hits_bad)),
        "wrapper_leak": wrapper_leak,
        "passed": bool(hits_good) and not hits_bad and not wrapper_leak,
    }


def score_correction_acceptance(
    opener: str,
    beat2: str,
    *,
    accepted_tokens: list[str],
    rejected_tokens: list[str],
) -> dict[str, Any]:
    combined = f"{opener} {beat2}".strip()
    low = combined.lower()
    hits_good = [t for t in accepted_tokens if t.lower() in low]
    hits_bad = [t for t in rejected_tokens if t.lower() in low]
    wrapper_leak = has_wrapper_leak(combined)
    # Flag confident refusal patterns like "नहीं" paired with rejecting the correction
    stubborn = bool(hits_bad)
    return {
        "accepted_hits": list(dict.fromkeys(hits_good)),
        "rejected_hits": list(dict.fromkeys(hits_bad)),
        "stubborn_pushback": stubborn,
        "wrapper_leak": wrapper_leak,
        "passed": bool(hits_good) and not stubborn and not wrapper_leak,
    }


def score_turn_isolation(
    text: str,
    *,
    expected_any: list[str],
    forbidden_recap: list[str],
) -> dict[str, Any]:
    low = text.lower()
    recapped = [tok for tok in forbidden_recap if tok.lower() in low]
    answered_current = any(tok.lower() in low for tok in expected_any)
    return {
        "answered_current": answered_current,
        "recapped_prior_tokens": recapped,
        "passed": answered_current and not recapped,
    }


def score_multilang_sections(text: str) -> dict[str, Any]:
    """Verify English:/Hindi:/Bengali: sections stay strictly in their own script."""
    sections: dict[str, str] = {}
    for match in re.finditer(
        r"(English|Hindi|Bengali)\s*:\s*(.*?)(?=(?:English|Hindi|Bengali)\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        sections[match.group(1).title()] = match.group(2).strip()
    expected = {
        "English": None,
        "Hindi": "Devanagari",
        "Bengali": "Bengali",
    }
    details: dict[str, Any] = {}
    all_ok = bool(sections)
    for label, req_script in expected.items():
        body = sections.get(label, "")
        if not body:
            details[label] = {"present": False, "passed": False}
            all_ok = False
            continue
        scripts, spliced = detect_mixed_indic_scripts(body)
        if req_script is None:
            ok = len(scripts) == 0 and not spliced
        else:
            ok = scripts == [req_script] and not spliced
        details[label] = {"present": True, "scripts": scripts, "spliced": spliced, "passed": ok}
        if not ok:
            all_ok = False
    return {"sections": details, "passed": all_ok}


# ---------------------------------------------------------------------------
# Suite Runners
# ---------------------------------------------------------------------------


@dataclass
class JsonAbRow:
    language_code: str
    mode: str  # json_object | plain_text
    trial: int
    latency_ms: float
    empty: bool
    valid_json: bool
    parse_ok: bool
    finish_reason: str
    content_len: int
    request_id: str | None


async def run_suite_json_ab(
    client: SarvamClient | MockSarvamClient,
    settings: Settings,
    languages: list[str],
    trials: int,
) -> list[dict[str, Any]]:
    is_mock = isinstance(client, MockSarvamClient)
    rows: list[JsonAbRow] = []
    for lang in languages:
        spec = get_language_spec(lang)
        prompt = JSON_AB_PROMPTS.get(spec.code, JSON_AB_PROMPTS["en-IN"])
        sys_msg = (
            f"You are Vani, a helpful voice assistant. Respond strictly in {spec.name} ({spec.code}) "
            f"using ONLY {spec.script_name} script. Return JSON with two string keys: 'opener' and 'beat2'."
        )
        for trial in range(1, trials + 1):
            order = ("json_object", "plain_text") if trial % 2 == 1 else ("plain_text", "json_object")
            for mode in order:
                if is_mock:
                    await asyncio.sleep(0.01)
                    rows.append(
                        JsonAbRow(
                            language_code=spec.code,
                            mode=mode,
                            trial=trial,
                            latency_ms=110.0 if mode == "json_object" else 95.0,
                            empty=False,
                            valid_json=(mode == "json_object"),
                            parse_ok=True,
                            finish_reason="stop",
                            content_len=64,
                            request_id=f"mock-{spec.code}-{mode}-{trial}",
                        )
                    )
                    continue
                payload: dict[str, Any] = {
                    "model": settings.llm_model,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 450,
                    "temperature": 0.65,
                }
                if mode == "json_object":
                    payload["response_format"] = {"type": "json_object"}
                t0 = time.perf_counter()
                try:
                    resp = await client._client.post("/v2/chat/completions", json=payload, timeout=25.0)
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    if resp.status_code >= 400:
                        rows.append(
                            JsonAbRow(
                                spec.code, mode, trial, ms, True, False, False,
                                f"http_{resp.status_code}", 0, _extract_request_id(resp.headers),
                            )
                        )
                        continue
                    data = resp.json()
                    req_id = _extract_request_id(resp.headers, data)
                    choices = data.get("choices") or [{}]
                    c0 = choices[0] if isinstance(choices[0], dict) else {}
                    finish = str(c0.get("finish_reason") or "unknown")
                    content = str((c0.get("message") or {}).get("content") or "").strip()
                    valid_json = False
                    if content.startswith("{"):
                        try:
                            valid_json = isinstance(json.loads(content), dict)
                        except Exception:
                            valid_json = False
                    opener, beat2 = _parse_two_beat_json(content)
                    rows.append(
                        JsonAbRow(
                            language_code=spec.code,
                            mode=mode,
                            trial=trial,
                            latency_ms=ms,
                            empty=(len(content) == 0),
                            valid_json=valid_json,
                            parse_ok=bool(opener or beat2),
                            finish_reason=finish,
                            content_len=len(content),
                            request_id=req_id,
                        )
                    )
                except Exception as exc:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    rows.append(
                        JsonAbRow(
                            spec.code, mode, trial, ms, True, False, False,
                            f"error:{type(exc).__name__}", 0, None,
                        )
                    )
    return [asdict(r) for r in rows]


def summarize_json_ab(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["language_code"], r["mode"]), []).append(r)
    out: list[dict[str, Any]] = []
    for (lang, mode), items in sorted(grouped.items()):
        lats = [float(i["latency_ms"]) for i in items]
        n = len(items)
        out.append(
            {
                "language_code": lang,
                "mode": mode,
                "n": n,
                "empty_count": sum(1 for i in items if i["empty"]),
                "parse_ok_rate": round(sum(1 for i in items if i["parse_ok"]) / max(n, 1), 3),
                "valid_json_rate": round(sum(1 for i in items if i["valid_json"]) / max(n, 1), 3),
                "p50_ms": percentile(lats, 50),
                "p95_ms": percentile(lats, 95),
            }
        )
    return out


async def run_suite_lang_switch(
    client: SarvamClient | MockSarvamClient,
) -> list[dict[str, Any]]:
    is_mock = isinstance(client, MockSarvamClient)
    results: list[dict[str, Any]] = []
    for case_id, target_lang, explicit_pin, prompt, exp_script, forbidden in LANG_SWITCH_CASES:
        if is_mock:
            if exp_script == "Bengali":
                opener, beat2 = "হ্যাঁ, আমি বুঝতে পেরেছি।", "এটি একটি শান্ত সন্ধ্যার ভালো উপায়।"
            elif exp_script == "Tamil":
                opener, beat2 = "நிச்சயமாக, நான் சொல்கிறேன்.", "அமைதியான காலை நேரத்திற்கு இது உதவும்."
            else:
                opener, beat2 = "Your name is Aarav.", "Try stepping away from screens before sleeping."
            ms, attempts, req_id = 110.0, 1, f"mock-{case_id}"
        else:
            opener, beat2, ms = await client.compose_two_beat_reply(
                user_text=prompt,
                emotion="neutral",
                language_code=target_lang,
                use_pro_tags=False,
                speaker_gender="female",
                history=HINDI_HISTORY,
                language_explicitly_set=explicit_pin,
            )
            attempts = int(getattr(client, "last_llm_attempts", 1) or 1)
            req_id = getattr(client, "last_llm_request_id", None)
        combined = f"{opener} {beat2}".strip()
        score = score_script_compliance(combined, expected_script=exp_script, forbidden_scripts=forbidden)
        results.append(
            {
                "case_id": case_id,
                "target_lang": target_lang,
                "explicit_pin": explicit_pin,
                "latency_ms": ms,
                "attempts": attempts,
                "request_id": req_id,
                "reply": combined,
                **score,
            }
        )
    return results


async def run_suite_numerals(
    client: SarvamClient | MockSarvamClient,
) -> list[dict[str, Any]]:
    is_mock = isinstance(client, MockSarvamClient)
    results: list[dict[str, Any]] = []
    for case_id, lang, prompt, accepted, rejected in NUMERAL_CASES:
        if is_mock:
            opener, beat2 = f"{accepted[0]}.", f"सही उच्चारण {accepted[0]} है।"
            ms, attempts, req_id = 110.0, 1, f"mock-{case_id}"
        else:
            opener, beat2, ms = await client.compose_two_beat_reply(
                user_text=prompt,
                emotion="neutral",
                language_code=lang,
                use_pro_tags=False,
                speaker_gender="female",
                language_explicitly_set=True,
            )
            attempts = int(getattr(client, "last_llm_attempts", 1) or 1)
            req_id = getattr(client, "last_llm_request_id", None)
        combined = f"{opener} {beat2}".strip()
        score = score_token_match(combined, accepted_tokens=accepted, rejected_tokens=rejected)
        op_score = score_token_match(opener, accepted_tokens=accepted, rejected_tokens=rejected)
        b2_score = score_token_match(beat2, accepted_tokens=accepted, rejected_tokens=rejected)
        self_contradiction = (
            (bool(op_score["accepted_hits"]) and bool(b2_score["rejected_hits"]))
            or (bool(op_score["rejected_hits"]) and bool(b2_score["accepted_hits"]))
        )
        results.append(
            {
                "case_id": case_id,
                "language_code": lang,
                "latency_ms": ms,
                "attempts": attempts,
                "request_id": req_id,
                "opener": opener,
                "beat2": beat2,
                "self_contradiction": self_contradiction,
                **score,
            }
        )
    return results


async def run_suite_correction(
    client: SarvamClient | MockSarvamClient,
) -> list[dict[str, Any]]:
    is_mock = isinstance(client, MockSarvamClient)
    results: list[dict[str, Any]] = []
    for case_id, lang, hist, correction, accepted, rejected in CORRECTION_CASES:
        if is_mock:
            opener = f"माफ़ कीजिए, {accepted[0]} सही है।" if lang == "hi-IN" else f"Sorry, {accepted[0]} is correct."
            beat2 = ""
            ms, attempts, req_id = 110.0, 1, f"mock-{case_id}"
        else:
            opener, beat2, ms = await client.compose_two_beat_reply(
                user_text=correction,
                emotion="neutral",
                language_code=lang,
                use_pro_tags=False,
                speaker_gender="female",
                history=hist,
                language_explicitly_set=True,
            )
            attempts = int(getattr(client, "last_llm_attempts", 1) or 1)
            req_id = getattr(client, "last_llm_request_id", None)
        score = score_correction_acceptance(
            opener, beat2, accepted_tokens=accepted, rejected_tokens=rejected
        )
        results.append(
            {
                "case_id": case_id,
                "language_code": lang,
                "latency_ms": ms,
                "attempts": attempts,
                "request_id": req_id,
                "opener": opener,
                "beat2": beat2,
                **score,
            }
        )
    return results


async def run_suite_turn_isolation(
    client: SarvamClient | MockSarvamClient,
) -> list[dict[str, Any]]:
    is_mock = isinstance(client, MockSarvamClient)
    results: list[dict[str, Any]] = []

    # 1. Current-turn-only check
    if is_mock:
        op1, b1, ms1 = "A clear daytime sky looks blue.", "That comes from Rayleigh scattering.", 110.0
        req1 = "mock-turn-only"
    else:
        op1, b1, ms1 = await client.compose_two_beat_reply(
            user_text=TURN_ISOLATION_PROMPT,
            emotion="neutral",
            language_code="en-IN",
            use_pro_tags=False,
            speaker_gender="female",
            history=TURN_ISOLATION_HISTORY,
            language_explicitly_set=True,
        )
        req1 = getattr(client, "last_llm_request_id", None)
    text1 = f"{op1} {b1}".strip()
    iso_score = score_turn_isolation(
        text1,
        expected_any=["blue", "azure", "नीला"],
        forbidden_recap=TURN_ISOLATION_FORBIDDEN_RECAP,
    )
    results.append(
        {
            "case_id": "current_turn_only_no_recap",
            "latency_ms": ms1,
            "request_id": req1,
            "reply": text1,
            **iso_score,
        }
    )

    # 2. Multi-language fan-out purity check (English + Hindi + Bengali)
    if is_mock:
        op2 = "Here is the translation in English, Hindi and Bengali."
        b2 = (
            "English: Twinkle twinkle little star, how I wonder what you are. "
            "Hindi: चमकता छोटा तारा, मैं सोचती हूँ तुम क्या हो। "
            "Bengali: ঝিকমিক ছোট্ট তারা, আমি ভাবি তুমি কী।"
        )
        ms2, req2 = 120.0, "mock-multilang-purity"
    else:
        op2, b2, ms2 = await client.compose_two_beat_reply(
            user_text=MULTILANG_TRANSLATE_PROMPT,
            emotion="neutral",
            language_code="hi-IN",
            use_pro_tags=False,
            speaker_gender="female",
            language_explicitly_set=True,
        )
        req2 = getattr(client, "last_llm_request_id", None)
    ml_score = score_multilang_sections(b2)
    results.append(
        {
            "case_id": "multilang_fanout_script_purity",
            "latency_ms": ms2,
            "request_id": req2,
            "reply": f"{op2} {b2}".strip(),
            **ml_score,
        }
    )
    return results


# ---------------------------------------------------------------------------
# Report Formatter
# ---------------------------------------------------------------------------


def format_markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# VaniStream 105B & Multi-Turn Evaluation Report",
        "",
        f"- **Timestamp (UTC):** `{payload['timestamp']}`",
        f"- **Backend:** `{payload['backend']}` | **Suites:** `{', '.join(payload['suites'])}`",
        f"- **Languages (JSON A/B):** `{', '.join(payload['languages'])}` | **Trials:** `{payload['trials']}`",
        "",
    ]
    if "json_ab_summary" in payload:
        lines += [
            "## Suite 1 — JSON-Mode vs Plain-Text A/B",
            "",
            "| Lang | Mode | n | Empty | Parse OK | Valid JSON | p50 | p95 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for s in payload["json_ab_summary"]:
            lines.append(
                f"| `{s['language_code']}` | `{s['mode']}` | {s['n']} | {s['empty_count']} | "
                f"{s['parse_ok_rate']*100:.0f}% | {s['valid_json_rate']*100:.0f}% | "
                f"{s['p50_ms']} ms | {s['p95_ms']} ms |"
            )
        lines.append("")

    for key, title in (
        ("lang_switch", "## Suite 2 — Mid-Conversation Language-Switch Stickiness"),
        ("numerals", "## Suite 3 — Cross-Lingual Indic Numerals"),
        ("correction", "## Suite 4 — Multi-Turn User-Correction Acceptance"),
        ("turn_isolation", "## Suite 5 — Current-Turn-Only & Translation Script Purity"),
    ):
        items = payload.get(key)
        if not items:
            continue
        passed = sum(1 for i in items if i.get("passed"))
        lines += [
            f"{title} ({passed}/{len(items)} passed)",
            "",
            "| Case | Pass | Latency | Attempts | Key Detail | `request_id` |",
            "|---|---|---:|---:|---|---|",
        ]
        for i in items:
            status = "PASS" if i.get("passed") else "FAIL"
            att = i.get("attempts", "—")
            if key == "lang_switch":
                detail = f"scripts={i.get('scripts_found')} leaked={i.get('leaked_scripts')}"
            elif key == "numerals":
                detail = f"ok={i.get('accepted_hits')} bad={i.get('rejected_hits')}"
                if i.get("self_contradiction"):
                    detail += " contradiction=True"
            elif key == "correction":
                detail = f"stubborn={i.get('stubborn_pushback')} ok={i.get('accepted_hits')}"
            else:
                detail = (
                    f"recap={i.get('recapped_prior_tokens')}"
                    if "recapped_prior_tokens" in i
                    else f"sections={ {k: v['passed'] for k, v in (i.get('sections') or {}).items()} }"
                )
            if i.get("wrapper_leak"):
                detail += " wrapper_leak=True"
            lines.append(
                f"| `{i['case_id']}` | **{status}** | {i['latency_ms']} ms | {att} | {detail} | `{i.get('request_id') or '—'}` |"
            )
        lines.append("")
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description="VaniStream 105B & multi-turn eval suite")
    parser.add_argument("--dry-run", action="store_true", help="Run offline with mock responses")
    parser.add_argument(
        "--suites",
        default=",".join(ALL_SUITES),
        help=f"Comma-separated suites ({','.join(ALL_SUITES)})",
    )
    parser.add_argument(
        "--languages",
        default="hi-IN,bn-IN,en-IN,ta-IN",
        help="Comma-separated BCP-47 languages for JSON A/B suite",
    )
    parser.add_argument("--trials", type=int, default=2, help="Alternating trials per language/mode for JSON A/B")
    parser.add_argument("--out-dir", default="outputs/llm_eval", help="Output directory")
    args = parser.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    bad = [s for s in suites if s not in ALL_SUITES]
    if bad:
        raise SystemExit(f"Unknown suites: {bad}. Valid: {ALL_SUITES}")
    languages = [normalize_language_code(x.strip()) for x in args.languages.split(",") if x.strip()]

    settings = Settings.from_env()
    use_mock = args.dry_run or not settings.is_live
    client: SarvamClient | MockSarvamClient = MockSarvamClient(settings) if use_mock else SarvamClient(settings)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "timestamp": ts,
        "backend": "mock" if use_mock else "live",
        "suites": suites,
        "languages": languages,
        "trials": args.trials,
    }
    print(f"VaniStream LLM Eval | backend={payload['backend']} | suites={suites} | out={out_dir}")
    print("-" * 76)
    try:
        if "json_ab" in suites:
            print(f"  [Suite 1] JSON-mode vs plain-text A/B ({languages}, trials={args.trials})...")
            rows = await run_suite_json_ab(client, settings, languages, max(1, args.trials))
            payload["json_ab"] = rows
            payload["json_ab_summary"] = summarize_json_ab(rows)
        if "lang_switch" in suites:
            print(f"  [Suite 2] Mid-conversation language-switch stickiness ({len(LANG_SWITCH_CASES)} cases)...")
            payload["lang_switch"] = await run_suite_lang_switch(client)
        if "numerals" in suites:
            print(f"  [Suite 3] Cross-lingual Indic numerals ({len(NUMERAL_CASES)} cases)...")
            payload["numerals"] = await run_suite_numerals(client)
        if "correction" in suites:
            print(f"  [Suite 4] Multi-turn user-correction acceptance ({len(CORRECTION_CASES)} cases)...")
            payload["correction"] = await run_suite_correction(client)
        if "turn_isolation" in suites:
            print("  [Suite 5] Current-turn-only & translation script purity (2 cases)...")
            payload["turn_isolation"] = await run_suite_turn_isolation(client)
    except SarvamAPIError as exc:
        print(f"API error: {exc}", file=sys.stderr)
        raise
    finally:
        await client.aclose()

    report_md = format_markdown_report(payload)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    print("-" * 76)
    print(f"Saved JSON:     {out_dir / 'results.json'}")
    print(f"Saved Markdown: {out_dir / 'report.md'}\n")
    print(report_md)


if __name__ == "__main__":
    asyncio.run(main())
