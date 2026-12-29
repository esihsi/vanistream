"""Async Sarvam API client covering all 4 products with header-level telemetry.

Uses `httpx.AsyncClient` directly (instead of hiding behind the blocking SDK) so
VaniStream can:
  1. Measure exact byte-level Time-to-First-Audio (TTFA) on `/text-to-speech/stream`
  2. Capture `x-tts-warnings`, `x-request-id`, and `retry-after` response headers
  3. Abort an upstream HTTP stream instantaneously on user barge-in (`asyncio.CancelledError`)
  4. Run in full offline Demo/Mock mode when `SARVAM_API_KEY` is absent

API endpoints verified against docs.sarvam.ai:
  - Decisions (Sarvam Prism): POST /v2/systemone
  - Chat (Sarvam 105B):       POST /v2/chat/completions
  - STT (Saaras v4):          POST /speech-to-text (multipart)
  - TTS REST (Bulbul):        POST /text-to-speech
  - TTS Stream (Bulbul):      POST /text-to-speech/stream
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

import httpx

from .compiler import validate_codec_sample_rate
from .config import Settings
from .dsp import generate_demo_wav


@dataclass
class PrismDecision:
    route_to_pro_prob: float
    emotion: str
    emotion_probabilities: dict[str, float]
    acting_score: float
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def should_use_pro(self) -> bool:
        return self.route_to_pro_prob >= 0.55


@dataclass
class TTSResult:
    audio_bytes: bytes
    codec: str
    sample_rate: int
    model: str
    speaker: str
    transport: str  # rest | stream | mock
    ttfa_ms: float
    total_ms: float
    pcm_ttfa_ms: float | None = None
    first_chunk_bytes: int = 0
    chunk_count: int = 1
    request_id: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class STTResult:
    transcript: str
    language_code: str
    latency_ms: float
    request_id: str | None = None


class SarvamAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after_sec: float | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_sec = retry_after_sec
        self.request_id = request_id


def _parse_warnings(headers: httpx.Headers, body: dict[str, Any] | None = None) -> list[str]:
    warnings: list[str] = []
    header_val = headers.get("x-tts-warnings") or headers.get("X-TTS-Warnings")
    if header_val:
        try:
            parsed = json.loads(header_val)
            if isinstance(parsed, list):
                warnings.extend(str(w) for w in parsed)
            else:
                warnings.append(str(parsed))
        except Exception:
            warnings.extend(part.strip() for part in header_val.split(",") if part.strip())
    if body and isinstance(body, dict):
        body_warnings = body.get("warnings")
        if isinstance(body_warnings, list):
            warnings.extend(str(w) for w in body_warnings)
        elif isinstance(body_warnings, str) and body_warnings.strip():
            warnings.append(body_warnings.strip())
    # Deduplicate while preserving order
    return list(dict.fromkeys(warnings))


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _extract_request_id(headers: httpx.Headers, body: dict[str, Any] | None = None) -> str | None:
    if body and isinstance(body, dict) and body.get("request_id"):
        return str(body["request_id"])
    return headers.get("x-request-id") or headers.get("request-id")


# Common Bulbul persona first-name prefixes mapped to grammatical gender so
# Sarvam 105B uses matching first-person verb inflections in Hindi/Marathi/etc.
FEMALE_PERSONA_NAMES = frozenset(
    {
        "aparna", "simran", "ishita", "roopa", "kavya", "priya", "ananya", "meera",
        "ritu", "pooja", "neha", "shreya", "divya", "aditi", "tanvi", "nisha",
        "sunita", "rekha", "deepa", "suhani", "mani", "vidya", "shruti", "manisha",
        "arya", "tanya", "avni", "aarti", "anjali", "kiran", "radha", "sonal",
    }
)
MALE_PERSONA_NAMES = frozenset(
    {
        "shubh", "mukul", "ratan", "ashwin", "anand", "aditya", "kabir", "rohan",
        "rahul", "arvind", "amit", "dev", "vikram", "arjun", "varun", "kunal",
        "nikhil", "suresh", "ramesh", "raj", "aman", "karthik", "aravind",
        "tarun", "gokul", "rehan", "sumit", "siddharth", "pranav", "manish",
    }
)


def infer_speaker_gender(speaker: str | None, override: str = "auto") -> str | None:
    """Resolve grammatical speaker gender ('female', 'male', or None) for gendered Indic languages."""
    norm_override = (override or "auto").strip().lower()
    if norm_override in ("female", "male"):
        return norm_override
    if not speaker:
        return None
    prefix = speaker.strip().lower().split("_", 1)[0]
    if prefix in FEMALE_PERSONA_NAMES:
        return "female"
    if prefix in MALE_PERSONA_NAMES:
        return "male"
    return None


def _gender_prompt_rule(gender: str | None, language_code: str = "hi-IN") -> str:
    is_hi = language_code == "hi-IN"
    if gender == "female":
        if is_hi:
            return (
                "IMPORTANT: The speaker voice is FEMALE. Always use feminine first-person grammar "
                "for self-reference (e.g., in Hindi: 'बता रही हूँ', 'सुन रही थी', 'गई', 'करती हूँ', "
                "'रखती हूँ'). NEVER use masculine self-referential forms like 'रहा हूँ', 'था', or 'गया'. "
                "This applies ONLY to your own self-reference ('मैं') — NEVER assume the user is female; "
                "use respectful neutral/plural forms when addressing the user (e.g., 'बिता रहे होंगे', 'करते होंगे') "
                "unless the user explicitly states their own gender. "
            )
        return (
            "IMPORTANT: The speaker voice is FEMALE. Always use feminine first-person grammar "
            "for self-reference whenever the target language marks gender (never assume the user's gender). "
        )
    if gender == "male":
        if is_hi:
            return (
                "IMPORTANT: The speaker voice is MALE. Always use masculine first-person grammar "
                "for self-reference (e.g., in Hindi: 'बता रहा हूँ', 'सुन रहा था', 'गया', 'करता हूँ'). "
                "This applies ONLY to your own self-reference ('मैं') — never assume the user's gender "
                "unless the user explicitly states it. "
            )
        return (
            "IMPORTANT: The speaker voice is MALE. Always use masculine first-person grammar "
            "for self-reference whenever the target language marks gender (never assume the user's gender). "
        )
    return ""


def resolve_assistant_tone(user_emotion: str) -> str:
    """Map detected user mood to a safe, natural assistant tone (never mirror anger)."""
    emo = (user_emotion or "neutral").strip().lower()
    mapping = {
        "angry": "calm, empathetic, and de-escalating (never sound angry, defensive, scolding, or threatening back at the user)",
        "fear": "calm, reassuring, and steady",
        "sad": "warm, gentle, and empathetic",
        "whisper": "soft, friendly, and discreet",
        "happy": "warm, upbeat, and cheerful",
    }
    return mapping.get(emo, "calm, natural, and helpful")


_ALT_REPLY_KEYS = ("reply", "response", "answer", "message", "text", "content", "output")
_QUOTED_BEAT_KEY_RE = re.compile(r"['\"](?:opener|beat2)['\"]\s*:", re.I)


def _strip_edge_quotes(text: str) -> str:
    val = (text or "").strip().rstrip(",").strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1].strip()
    return val


def _extract_labeled_two_beat(text: str) -> tuple[str, str] | None:
    """Recover (opener, beat2) when attempt-3 fallback emits pseudo-dict labels like `'opener': ... 'beat2': ...`."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if not _QUOTED_BEAT_KEY_RE.search(cleaned) and not re.search(
        r"(?m)^\s*opener\s*:.*^\s*beat2\s*:", cleaned, re.I | re.S
    ):
        return None
    m_op = re.search(r"(?:^|[\s,{])['\"]?opener['\"]?\s*:\s*", cleaned, re.I)
    m_b2 = re.search(r"(?:^|[\s,\n])['\"]?beat2['\"]?\s*:\s*", cleaned, re.I)
    if m_op and m_b2 and m_op.start() < m_b2.start():
        prefix = cleaned[: m_op.start()].strip(" ,{}\n\t")
        op_body = _strip_edge_quotes(cleaned[m_op.end() : m_b2.start()])
        b2_body = _strip_edge_quotes(cleaned[m_b2.end() :].rstrip("}").strip())
        if prefix:
            combined_b2 = " ".join(p for p in (op_body, b2_body) if p).strip()
            return prefix, combined_b2
        return op_body, b2_body
    # Strip any stray single labeled key wrapper (e.g. `'beat2': ...` or `'opener': ...`)
    stripped = re.sub(
        r"(?:^|(?<=\s)|(?<=\n))['\"]?(?:opener|beat2)['\"]?\s*:\s*",
        "",
        cleaned,
        flags=re.I,
    ).strip()
    if stripped != cleaned:
        return _split_plain_two_beat(stripped)
    return None


def _split_plain_two_beat(text: str) -> tuple[str, str]:
    """Split a plain-text reply into (opener, beat2) at the first sentence boundary."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "", ""
    m = re.search(r"([.!?।۔؟])\s+", cleaned)
    if m and 8 <= m.end() <= 180 and m.end() < len(cleaned):
        return cleaned[: m.end()].strip(), cleaned[m.end() :].strip()
    return cleaned, ""


def _parse_two_beat_json(content: str) -> tuple[str, str]:
    """Extract (opener, beat2) from Sarvam 105B JSON/text content safely."""
    cleaned = (content or "").strip()
    if not cleaned:
        return "", ""
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
    try:
        parsed = json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except Exception:
                labeled = _extract_labeled_two_beat(cleaned)
                return labeled if labeled is not None else _split_plain_two_beat(cleaned)
        else:
            labeled = _extract_labeled_two_beat(cleaned)
            return labeled if labeled is not None else _split_plain_two_beat(cleaned)
    if not isinstance(parsed, dict):
        return _split_plain_two_beat(str(parsed))
    opener = str(parsed.get("opener") or "").strip()
    beat2 = str(parsed.get("beat2") or "").strip()
    if opener or beat2:
        # Guard against JSON beat values that themselves echo `'opener':`/`'beat2':`
        if _QUOTED_BEAT_KEY_RE.search(beat2) and not _QUOTED_BEAT_KEY_RE.search(opener):
            cleaned_b2 = _extract_labeled_two_beat(beat2)
            if cleaned_b2 is not None:
                beat2 = " ".join(p for p in cleaned_b2 if p).strip()
        if _QUOTED_BEAT_KEY_RE.search(opener):
            cleaned_op = _extract_labeled_two_beat(opener)
            if cleaned_op is not None:
                opener = " ".join(p for p in cleaned_op if p).strip()
        return opener, beat2
    # Recover alternate keys if Sarvam 105B drifted off-schema
    for key in _ALT_REPLY_KEYS:
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return _split_plain_two_beat(val)
    for val in parsed.values():
        if isinstance(val, str) and val.strip():
            return _split_plain_two_beat(val)
    return "", ""


_TRANSLATION_LANG_PATTERNS: tuple[tuple[str, str], ...] = (
    ("English", r"\benglish\b|अंग्रेजी|अंग्रेज़ी|ইংরেজি"),
    ("Hindi", r"\bhindi\b|हिंदी|हिन्दी|হিন্দি"),
    ("Bengali", r"\bbengali\b|\bbangla\b|बंगाली|बंगला|বাংলা"),
    ("Marathi", r"\bmarathi\b|मराठी"),
    ("Gujarati", r"\bgujarati\b|गुजराती|ગુજરાતી"),
    ("Punjabi", r"\bpunjabi\b|पंजाबी|ਪੰਜਾਬੀ"),
    ("Tamil", r"\btamil\b|तमिल|தமிழ்"),
    ("Telugu", r"\btelugu\b|तेलुगु|తెలుగు"),
    ("Kannada", r"\bkannada\b|कन्नड़|ಕನ್ನಡ"),
    ("Malayalam", r"\bmalayalam\b|मलयालम|മലയാളം"),
    ("Odia", r"\bodia\b|\boriya\b|ओड़िया|उड़िया|ଓଡ଼ିଆ"),
    ("Urdu", r"\burdu\b|उर्दू|اردو"),
    ("Bhojpuri", r"\bbhojpuri\b|भोजपुरी"),
)
_TRANSLATION_SCRIPT_MAP: dict[str, str] = {
    "English": "Latin",
    "Hindi": "Devanagari",
    "Bengali": "Bengali",
    "Marathi": "Devanagari",
    "Gujarati": "Gujarati",
    "Punjabi": "Gurmukhi",
    "Tamil": "Tamil",
    "Telugu": "Telugu",
    "Kannada": "Kannada",
    "Malayalam": "Malayalam",
    "Odia": "Odia",
    "Urdu": "Perso-Arabic",
    "Bhojpuri": "Devanagari",
}
_LANG_ALT = "|".join(f"(?:{p})" for _, p in _TRANSLATION_LANG_PATTERNS)
_TRANS_VERB_RE = re.compile(
    r"\b(?:translate|transfer|convert|explain)\b"
    r"|अनुवाद|समझा|समझ|बोलिए|बोलना|बोलो|बताइए|बताओ|करना है|कीजिए|করতে|বলুন",
    re.IGNORECASE,
)
_SOURCE_SKIP_RE = re.compile(
    r"कहते हैं|कहती हैं|कहता हूँ|बोलूँगी|बोल रहा हूँ|बोल रही हूँ|कविता बोल|गाने के|गाना बोल|की\s+\d*\s*line|की\s+कविता",
    re.IGNORECASE,
)
_ONLY_CLAUSE_RE = re.compile(
    rf"(?:सिर्फ|केवल|\bonly\b|\bjust\b)\s+(?:in\s+|into\s+)?({_LANG_ALT})(?:\s+में|\b)",
    re.IGNORECASE,
)
_EN_TARGET_RE = re.compile(
    r"(?:\b(?:translate|transfer|convert|explain)\b|अनुवाद\s+करना\s+है|explain\s+करना\s+है|translate\s+करना\s+है)"
    r"\s*(?:it\s+|this\s+|these\s+|them\s+)?(?:into|in|to)?\s*(.+)",
    re.IGNORECASE,
)
_INDIC_TARGET_RE = re.compile(
    rf"((?:(?:{_LANG_ALT})[\s,औरand/एवंभीमें]+)+)\s*(?:में|मे)\s*(?:भी\s+)?(?:explain|translate|transfer|convert|अनुवाद|बोलिए|बोलना|बताइए|बताओ|कीजिए|करना|करो|कर)",
    re.IGNORECASE,
)


def _find_lang_names(segment: str) -> list[str]:
    hits: list[tuple[int, str]] = []
    for name, pat in _TRANSLATION_LANG_PATTERNS:
        m = re.search(pat, segment, re.IGNORECASE)
        if m:
            hits.append((m.start(), name))
    hits.sort()
    return [name for _, name in hits]


def extract_target_languages(user_text: str) -> list[str]:
    """Extract only requested *target* languages for translation/explanation prompts.

    Ignores source-language mentions (e.g. 'हिंदी की कविता… English में explain') and
    honors exclusive cues ('सिर्फ हिंदी में', 'only in English').
    """
    text = user_text or ""
    if not text.strip():
        return []
    only_hits: list[str] = []
    for m in _ONLY_CLAUSE_RE.finditer(text):
        for name in _find_lang_names(m.group(1)):
            if name not in only_hits:
                only_hits.append(name)
    if only_hits and _TRANS_VERB_RE.search(text):
        return only_hits

    targets: list[str] = []

    def _add(names: list[str]) -> None:
        for name in names:
            if name not in targets:
                targets.append(name)

    for sent in (s.strip() for s in re.split(r"[.!?।۔؟\n]+", text) if s.strip()):
        if not _TRANS_VERB_RE.search(sent):
            continue
        clauses = [c.strip() for c in re.split(r"[,;]+", sent) if c.strip()]
        matched_in_sent = False
        for m in _INDIC_TARGET_RE.finditer(sent):
            seg = m.group(1)
            prefix = sent[: m.start()]
            # Skip source-language sub-clauses immediately preceding this match
            local_prefix = prefix.rsplit(",", 1)[-1]
            if not _SOURCE_SKIP_RE.search(local_prefix + " " + seg + sent[m.end() : m.end() + 12]):
                _add(_find_lang_names(seg))
                matched_in_sent = True
        if not matched_in_sent:
            for m in _EN_TARGET_RE.finditer(sent):
                names = _find_lang_names(m.group(1))
                if names:
                    _add(names)
                    matched_in_sent = True
        if not matched_in_sent and not _SOURCE_SKIP_RE.search(sent):
            names = _find_lang_names(sent)
            if names:
                _add(names)
        if re.search(r"(?:explain|translate|transfer|convert|अनुवाद)\s*(?:करना|कीजिए|करो|in|to|into)", sent, re.IGNORECASE):
            for clause in clauses:
                if _SOURCE_SKIP_RE.search(clause):
                    continue
                if re.search(r"(?:में|in\b|into\b|to\b|explain|translate|अनुवाद|बोल)", clause, re.IGNORECASE):
                    _add(_find_lang_names(clause))

    return sorted(targets, key=lambda name: (0 if name == "English" else 1, name))


_INLINE_LANG_TO_CODE: dict[str, str] = {
    "English": "en-IN",
    "Hindi": "hi-IN",
    "Bengali": "bn-IN",
    "Marathi": "mr-IN",
    "Gujarati": "gu-IN",
    "Punjabi": "pa-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
    "Odia": "od-IN",
}
_INLINE_REPLY_RE = re.compile(
    r"\b(?:(?:reply|speak|answer|write|talk|chat|converse)\s+(?:to\s+me\s+)?in|switch(?:\s+language)?\s+to)\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)",
    re.I,
)


def _extract_inline_reply_language(user_text: str) -> str | None:
    """Return canonical language name when user explicitly asks to reply/speak/answer/write in a language."""
    for m in _INLINE_REPLY_RE.finditer(user_text or ""):
        names = _find_lang_names(m.group(1))
        if names:
            return names[0]
    return None


def trim_history_budget(
    history: list[dict[str, str]] | None,
    *,
    max_messages: int = 20,
    max_chars_per_msg: int = 2000,
    max_total_chars: int = 12000,
) -> list[dict[str, str]]:
    """Keep newest valid user/assistant turns within message and total character/token budgets."""
    if not history or max_messages <= 0 or max_total_chars <= 0:
        return []
    kept_rev: list[dict[str, str]] = []
    used = 0
    for item in reversed(history):
        if len(kept_rev) >= max_messages:
            break
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()[:max_chars_per_msg]
        if role not in ("user", "assistant") or not content:
            continue
        remaining = max_total_chars - used
        if remaining <= 0:
            break
        if len(content) > remaining:
            if not kept_rev:
                kept_rev.append({"role": role, "content": content[-remaining:]})
            break
        kept_rev.append({"role": role, "content": content})
        used += len(content)
    kept_rev.reverse()
    return kept_rev


class SarvamClient:
    """Async HTTP client for Sarvam's 4 core APIs used by VaniStream."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.api_base_url,
            headers={"api-subscription-key": settings.sarvam_api_key},
            timeout=httpx.Timeout(settings.pro_timeout_sec, connect=10.0),
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
                keepalive_expiry=60.0,
            ),
        )
        self.last_prism_request_id: str | None = None
        self.last_llm_request_id: str | None = None
        self.last_llm_empty_diag: dict[str, Any] | None = None
        self.last_llm_attempts: int = 0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def warmup(self) -> float:
        """Warm TLS connection pool and Sarvam Prism worker on server startup."""
        res = await self.decide_routing("ping")
        return res.latency_ms

    async def decide_routing(self, text: str, *, timeout_sec: float | None = None) -> PrismDecision:
        """Call Sarvam Prism (POST /v2/systemone) to route Flash vs Pro in ~44ms."""
        payload = {
            "model": self.settings.prism_model,
            "state": text,
            "questions": {
                "needs_pro_acting": {
                    "type": "noul",
                    "instructions": (
                        "Would this conversational response meaningfully benefit from expressive "
                        "acting (whispers, sighs, laughs, anger, suspense, storytelling) instead "
                        "of a neutral fast assistant voice?"
                    ),
                    "criteria": {
                        "true": "Emotional, dramatic, playful, suspenseful, sarcastic, comforting, or storytelling turn.",
                        "false": "Factual, transactional, short confirmation, status update, or utilitarian reply.",
                    },
                },
                "emotion_profile": {
                    "type": "choice",
                    "instructions": "Select the single best expressive delivery tone for this turn.",
                    "criteria": {
                        "neutral": "Calm, crisp, informative assistant tone",
                        "happy": "Warm, upbeat, playful, or celebratory",
                        "whisper": "Secretive, intimate, suspenseful, or hushed aside",
                        "sad": "Empathetic, somber, sighing, or regretful",
                        "angry": "Frustrated, stern, dramatic tension, or scolding",
                        "fear": "Anxious, nervous, startled, or urgent",
                    },
                },
                "acting_intensity": {
                    "type": "score",
                    "instructions": "Rate how much vocal acting value this line carries.",
                    "criteria": [
                        "flat_factual",
                        "light_warmth",
                        "conversational_color",
                        "strong_emotion",
                        "full_dramatic_scene",
                    ],
                },
            },
        }
        timeout = (
            min(self.settings.prism_timeout_sec, max(0.2, timeout_sec))
            if timeout_sec is not None
            else self.settings.prism_timeout_sec
        )
        t0 = time.perf_counter()
        try:
            resp = await self._client.post("/v2/systemone", json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise SarvamAPIError(f"Sarvam Prism timeout after {timeout}s", status_code=504) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise SarvamAPIError(
                f"Sarvam Prism failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
                retry_after_sec=_parse_retry_after(resp.headers),
                request_id=_extract_request_id(resp.headers),
            )
        data = resp.json()
        self.last_prism_request_id = _extract_request_id(resp.headers, data)
        answers = data.get("answers", {})
        noul = float(answers.get("needs_pro_acting", {}).get("noul", 0.5))
        emo_block = answers.get("emotion_profile", {})
        emotion = str(emo_block.get("choice", "neutral"))
        emo_probs = {k: float(v) for k, v in emo_block.get("probabilities", {}).items()}
        score = float(answers.get("acting_intensity", {}).get("score", 2.0))
        return PrismDecision(
            route_to_pro_prob=round(noul, 4),
            emotion=emotion,
            emotion_probabilities=emo_probs,
            acting_score=round(score, 3),
            latency_ms=round(latency_ms, 1),
            raw=data,
        )

    async def compose_two_beat_reply(
        self,
        user_text: str,
        emotion: str,
        language_code: str,
        use_pro_tags: bool,
        speaker_gender: str | None = None,
        history: list[dict[str, str]] | None = None,
        system_prompt_override: str | None = None,
        language_explicitly_set: bool = False,
        timeout_sec: float | None = None,
    ) -> tuple[str, str, float]:
        """Use Sarvam 105B Conversations to return (opener_sentence, expressive_beat, latency_ms)."""
        emo_key = (emotion or "neutral").strip().lower()
        target_tone = resolve_assistant_tone(emo_key)
        if use_pro_tags and emo_key in ("angry", "fear"):
            tag_instruction = (
                "Write 'beat2' (1-2 crisp sentences, under 300 chars) in a calm, reassuring, empathetic tone. "
                "Do NOT use <angry> or <shout> toward the user; prefer plain calm text or gentle <sad>/[SIGH] empathy only if natural. "
                "Wrap entire clauses/sentences when using a tag — never open a tag mid-phrase."
            )
        elif use_pro_tags:
            tag_instruction = (
                "Write 'beat2' (1-2 crisp sentences, under 360 chars) with subtle expressive acting using ONLY valid tags: "
                "<happy>, <sad>, <whisper>, [LAUGH], [SIGH] (avoid <angry> or <shout> toward the user). "
                "Close emotion tags cleanly (e.g. </whisper>) and wrap full sentences — never open a tag mid-phrase. "
                "Write Indian words/places in native script."
            )
        else:
            tag_instruction = "Write 'beat2' (1-2 crisp sentences, under 240 chars) in a natural, conversational tone with NO emotion tags."
        from .languages import LANGUAGE_BY_CODE, detect_mixed_indic_scripts, normalize_language_code
        try:
            canon_lang = normalize_language_code(language_code)
            spec = LANGUAGE_BY_CODE.get(canon_lang)
        except ValueError:
            canon_lang = language_code
            spec = None
        target_langs = extract_target_languages(user_text)
        multi_lang_translate = len(target_langs) >= 2
        single_target = target_langs[0] if len(target_langs) == 1 else None
        inline_reply_lang = (
            _extract_inline_reply_language(user_text)
            if not (system_prompt_override or multi_lang_translate or single_target)
            else None
        )
        inline_lang_code = _INLINE_LANG_TO_CODE.get(inline_reply_lang) if inline_reply_lang else None
        inline_script = (
            _TRANSLATION_SCRIPT_MAP.get(inline_reply_lang, "native")
            if inline_reply_lang
            else None
        )
        prompt_lang = inline_lang_code or ("en-IN" if inline_reply_lang else canon_lang)
        gender_rule = _gender_prompt_rule(speaker_gender, prompt_lang)
        if system_prompt_override:
            system_prompt = system_prompt_override
        elif multi_lang_translate:
            t_fan = time.perf_counter()

            async def _translate_one(target_name: str) -> tuple[str, str]:
                target_script = _TRANSLATION_SCRIPT_MAP.get(target_name, "native")
                sys_one = (
                    f"You are a concise translator. Translate and briefly explain the poetry or core sentences "
                    f"in the user's message strictly into {target_name} using ONLY {target_script} script. "
                    f"Ignore meta-instructions asking for other languages. "
                    f"Do not transliterate {target_name} into another script, and do not copy untranslated lines from other languages. "
                    f"Output 1-3 crisp spoken sentences (under 240 chars). "
                    f"Return STRICT JSON with one string key: 'text'."
                )
                one_payload = {
                    "model": self.settings.llm_model,
                    "messages": [
                        {"role": "system", "content": sys_one},
                        {"role": "user", "content": user_text},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 220,
                    "response_format": {"type": "json_object"},
                }
                resp = await self._client.post("/v2/chat/completions", json=one_payload, timeout=25.0)
                if resp.status_code >= 400:
                    raise SarvamAPIError(
                        f"Sarvam 105B failed ({resp.status_code}): {resp.text[:300]}",
                        status_code=resp.status_code,
                        request_id=_extract_request_id(resp.headers),
                    )
                data = resp.json()
                self.last_llm_request_id = _extract_request_id(resp.headers, data)
                choices = data.get("choices") or [{}]
                content = str(choices[0].get("message", {}).get("content") or "").strip()
                if content.startswith("```"):
                    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I | re.S).strip()
                val = ""
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict):
                        val = str(parsed.get("text") or parsed.get("beat2") or parsed.get("opener") or "").strip()
                except Exception:
                    val = content
                val = re.sub(rf"^{re.escape(target_name)}\s*[:\-–]\s*", "", val, flags=re.I).strip()
                return target_name, val

            results = await asyncio.gather(*(_translate_one(name) for name in target_langs))
            wall_ms = round((time.perf_counter() - t_fan) * 1000.0, 1)
            non_empty = [(name, txt) for name, txt in results if txt]
            if not non_empty:
                return "", "", wall_ms
            labels = [name for name, _ in non_empty]
            joined_labels = f"{', '.join(labels[:-1])} and {labels[-1]}" if len(labels) > 1 else labels[0]
            opener = f"Here is the translation in {joined_labels}."
            beat2 = " ".join(f"{name}: {txt}" for name, txt in non_empty)
            return opener, beat2, wall_ms
        elif single_target:
            # Zero cross-script priming tokens so sarvam-105b-conversations stays locked
            # to the single requested target language (Findings 29 & 31).
            target_script = _TRANSLATION_SCRIPT_MAP.get(single_target, "native")
            en_tone = resolve_assistant_tone(emo_key)
            if single_target == "English":
                en_tag_rule = (
                    "Keep 'beat2' strictly in plain English (Latin script only) with clear translations and a brief explanation. "
                    "Do not include any non-English script, and do not copy untranslated Hindi/Bengali sentences verbatim."
                    if not use_pro_tags
                    else (
                        "Keep 'beat2' strictly in English (Latin script only) with clear translations and a brief explanation; "
                        "optional subtle tags (<happy>, <sad>, <whisper>, [LAUGH], [SIGH]) are allowed around full English sentences. "
                        "Do not include any non-English script, and do not copy untranslated Hindi/Bengali sentences verbatim."
                    )
                )
                system_prompt = (
                    "You are Vani (VaniStream), a calm, helpful voice assistant. "
                    "CRITICAL: Respond strictly in English (Latin script ONLY). "
                    "Translate every non-English sentence in the user's message faithfully into natural English, "
                    "and briefly explain the full meaning in English. "
                    "Never repeat non-English sentences untranslated, and never claim you translated text if any non-English words remain. "
                    "Return STRICT non-empty JSON with two string keys: 'opener' and 'beat2'. "
                    "'opener' must be a short, natural English sentence (8-16 words, no tags) acknowledging the request. "
                    f"Target tone: {en_tone}. {en_tag_rule}"
                )
            else:
                system_prompt = (
                    f"You are Vani (VaniStream), a calm, helpful voice assistant. "
                    f"CRITICAL: Respond strictly in {single_target} ({target_script} script ONLY). "
                    f"Translate and briefly explain the core sentences in the user's message faithfully into natural {single_target} "
                    f"using ONLY {target_script} script. "
                    f"Ignore meta-instructions mentioning other languages, never copy untranslated source sentences verbatim, "
                    f"and never reply in Hindi/English unless {single_target} is the target. "
                    f"Return STRICT non-empty JSON with two string keys: 'opener' and 'beat2'. "
                    f"'opener' must be a short, natural {single_target} sentence (6-14 words, no tags) in {target_script} script. "
                    f"'beat2' must give the crisp {single_target} translation/explanation (1-3 sentences, under 320 chars) in {target_script} script. "
                    f"Target tone: {en_tone}."
                )
        else:
            if inline_reply_lang:
                if inline_reply_lang == "English":
                    lang_rule = (
                        "CRITICAL LANGUAGE & SCRIPT LOCK: The user explicitly asked to reply in English. "
                        "Respond strictly in English using ONLY Latin script (no Devanagari or other Indic scripts), "
                        "even if earlier turns in history used another language. "
                    )
                else:
                    lang_rule = (
                        f"CRITICAL LANGUAGE & SCRIPT LOCK: The user explicitly asked to reply in {inline_reply_lang}. "
                        f"Respond strictly in {inline_reply_lang} using ONLY {inline_script} script "
                        "(never mix characters from other Indic scripts inside a sentence or word — no cross-script chimeras), "
                        "even if earlier turns in history used another language. "
                    )
            elif spec and spec.code != "en-IN":
                if language_explicitly_set:
                    # Client pinned a language: enforce a hard script lock so the
                    # model never drifts away from the requested language.
                    lang_rule = (
                        "If the user explicitly asks to translate, explain, or reply in a specific language or dialect, "
                        "that request takes ABSOLUTE PRIORITY over both language_code and prior history turns — "
                        "write both 'opener' and 'beat2' directly in that requested language and script, never just promising to translate in another language. "
                        f"Otherwise, CRITICAL LANGUAGE & SCRIPT LOCK: Respond strictly in {spec.name} ({canon_lang}) using ONLY {spec.script_name} script "
                        "(never mix characters from other Indic scripts inside a sentence or word — no cross-script chimeras), "
                        "even if earlier turns in history used Hindi or a different language/script. "
                    )
                else:
                    # Language was auto-detected from the user's text / history.
                    # Do not hard-lock: let the model follow the user's current
                    # language so a mid-conversation language switch is honored.
                    lang_rule = (
                        "If the user explicitly asks to translate, explain, or reply in a specific language or dialect, "
                        "that request takes ABSOLUTE PRIORITY — write both 'opener' and 'beat2' directly in that requested language and script. "
                        f"Otherwise, respond in the same language and script as the user's latest message. "
                        f"Do not force {spec.name} ({canon_lang}) if the user is writing in another Indian language; "
                        "detect the user's language from their message and reply in that language and script. "
                        "(never mix characters from other Indic scripts inside a sentence or word — no cross-script chimeras). "
                    )
            else:
                if language_explicitly_set:
                    lang_rule = (
                        "If the user explicitly asks to translate, explain, or reply in a specific language or dialect, "
                        "that request takes ABSOLUTE PRIORITY over both language_code and prior history turns — "
                        "write both 'opener' and 'beat2' directly in that requested language and script. "
                        f"Otherwise, CRITICAL LANGUAGE & SCRIPT LOCK: Respond strictly in English ({canon_lang}) using ONLY Latin script "
                        "(no Devanagari or other Indic scripts), even if earlier turns in history used Hindi or another language. "
                    )
                else:
                    lang_rule = (
                        "If the user explicitly asks to translate, explain, or reply in a specific language or dialect, "
                        "that request takes ABSOLUTE PRIORITY over both language_code and prior history turns — "
                        "write both 'opener' and 'beat2' directly in that requested language and script. "
                        f"Otherwise, respond in natural code-mixed style matching language_code='{canon_lang}'. "
                    )
            if prompt_lang == "hi-IN":
                identity_rule = (
                    "if the user calls you 'वाणी जी' or 'बुलबुल', know they are addressing YOU and NEVER address the user back as 'वाणी जी' or 'बुलबुल' (address the user as 'आप'). "
                )
                memory_note = "Never claim you saved past days' chats, never label an earlier turn from this session as 'कल' (yesterday), "
                opener_avoid = "NEVER repeat your previous turn's opener, NEVER start with boilerplate like 'जी बिल्कुल' or 'सुनिए', NEVER say 'विस्तार से बताती हूँ', "
            else:
                identity_rule = (
                    "if the user calls you 'Vani' or 'Bulbul', know they are addressing YOU and never address the user by your own name. "
                )
                memory_note = "Never claim you saved past days' chats, never label an earlier turn from this session as 'yesterday', "
                opener_avoid = "NEVER repeat your previous turn's opener or use repetitive filler phrases, "
            system_prompt = (
                "You are Vani (VaniStream), a calm, helpful Indian voice assistant — NEVER confuse yourself with the user; "
                f"{identity_rule}"
                f"{gender_rule}"
                f"{lang_rule}"
                "CURRENT-TURN ONLY RULE: Answer ONLY the user's latest message (the final user turn). "
                "Use earlier conversation turns strictly as background context for references, names, or follow-ups within THIS session only — "
                "NEVER re-answer, re-explain, re-translate, repeat, or recap earlier user turns unless the user explicitly asks you to. "
                "You do NOT have persistent cross-day memory. "
                f"{memory_note}"
                "and never pretend to play external music/audio files or sit in a studio. "
                "NEVER act hostile, scolding, sarcastic, or threatening toward the user, even if they mention anger or sound upset. "
                "Do NOT guess or fabricate exact historical calendar dates/weekdays, song/movie credits, live times, or astrological panchang/transit details if uncertain — state honestly when exact lookup needs a tool. "
                "Return STRICT non-empty JSON with two string keys: 'opener' and 'beat2'. "
                "'opener' MUST be a fresh, varied 8-16 word sentence (NO tags, ~3-4s speech) that directly reacts to the user's words — "
                f"{opener_avoid}"
                "and NEVER parrot back the user's speech-to-text phrasing/typos verbatim. "
                f"Target assistant tone: {target_tone}. {tag_instruction}"
            )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        has_history_msgs = False
        if history and not single_target:
            trimmed_hist = trim_history_budget(
                history,
                max_messages=self.settings.max_history_messages,
                max_chars_per_msg=2000,
                max_total_chars=self.settings.max_history_total_chars,
            )
            if trimmed_hist:
                messages.extend(trimmed_hist)
                has_history_msgs = True
        if has_history_msgs:
            if inline_reply_lang:
                target_lock = f" strictly in {inline_reply_lang} using ONLY {inline_script} script"
            elif language_explicitly_set and spec is not None:
                target_lock = f" in {spec.name} ({canon_lang}) using ONLY {spec.script_name} script (unless explicitly asked for another language)"
            else:
                target_lock = ""
            final_user_content = (
                f"Reply ONLY to this current user message{target_lock}. "
                "Treat all earlier messages strictly as background context — "
                "do NOT re-answer, repeat, or recap previous turns"
                + (
                    ", and do NOT stay stuck in an earlier turn's language"
                    if (language_explicitly_set or inline_reply_lang)
                    else ""
                )
                + f".\n\nCurrent message:\n{user_text}"
            )
        else:
            final_user_content = user_text
        messages.append({"role": "user", "content": final_user_content})
        base_payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "max_tokens": 450,
        }
        attempt_specs = (
            {"temperature": 0.65, "response_format": {"type": "json_object"}},
            {"temperature": 0.4, "response_format": {"type": "json_object"}},
            {"temperature": 0.7},  # Plain-text recovery if JSON mode returns empty/truncated
        )
        llm_timeout = min(25.0, max(1.0, timeout_sec)) if timeout_sec is not None else 25.0
        total_latency_ms = 0.0
        opener = ""
        beat2 = ""
        self.last_llm_empty_diag = None
        self.last_llm_attempts = 0
        last_finish = ""
        last_len = 0
        last_keys: list[str] = []
        for idx, overrides in enumerate(attempt_specs):
            self.last_llm_attempts = idx + 1
            req_payload = {**base_payload, **overrides}
            t0 = time.perf_counter()
            resp = await self._client.post("/v2/chat/completions", json=req_payload, timeout=llm_timeout)
            total_latency_ms += (time.perf_counter() - t0) * 1000.0
            if resp.status_code >= 400:
                raise SarvamAPIError(
                    f"Sarvam 105B failed ({resp.status_code}): {resp.text[:300]}",
                    status_code=resp.status_code,
                    request_id=_extract_request_id(resp.headers),
                )
            data = resp.json()
            self.last_llm_request_id = _extract_request_id(resp.headers, data)
            choices = data.get("choices") or [{}]
            choice0 = choices[0] if isinstance(choices[0], dict) else {}
            last_finish = str(choice0.get("finish_reason") or "")
            content = str((choice0.get("message") or {}).get("content") or "").strip()
            last_len = len(content)
            last_keys = []
            if content.startswith("{"):
                try:
                    parsed_obj = json.loads(content)
                    if isinstance(parsed_obj, dict):
                        last_keys = sorted(str(k) for k in parsed_obj.keys())[:8]
                except Exception:
                    pass
            opener, beat2 = _parse_two_beat_json(content)
            if opener or beat2:
                break
        can_script_check = not system_prompt_override and not single_target and not multi_lang_translate
        if (opener or beat2) and can_script_check and (
            inline_reply_lang
            or (has_history_msgs and language_explicitly_set and spec is not None)
        ):
            if inline_reply_lang:
                target_script = inline_script or "native"
                target_lang_desc = inline_reply_lang
                strict_pure = True
            else:
                assert spec is not None
                target_script = spec.script_name
                target_lang_desc = f"{spec.name} ({canon_lang})"
                strict_pure = False

            def _eval_script_purity(scripts: list[str]) -> tuple[bool, int]:
                if target_script in ("Latin", "Perso-Arabic"):
                    return (not scripts, len(scripts))
                if strict_pure:
                    leaked = sum(1 for s in scripts if s != target_script)
                    missing = 0 if target_script in scripts else 1
                    return (bool(scripts) and leaked == 0, leaked + missing)
                # Non-inline pinned switch: preserve existing rule (target script present, or pure ASCII/neutral)
                leaked = sum(1 for s in scripts if s != target_script)
                ok = target_script in scripts or not scripts
                return (ok, leaked)

            out_scripts, _ = detect_mixed_indic_scripts(f"{opener} {beat2}")
            orig_ok, orig_bad = _eval_script_purity(out_scripts)
            script_mismatch = (
                not orig_ok
                if strict_pure
                else (
                    bool(out_scripts)
                    if target_script == "Latin"
                    else (bool(out_scripts) and target_script not in out_scripts)
                )
            )
            if script_mismatch:
                if inline_reply_lang:
                    # Keep trimmed history so contextual turns ("What is my name? Reply in English.") stay grounded.
                    retry_user = (
                        f"CRITICAL: Write EVERY word of BOTH 'opener' and 'beat2' strictly in {target_lang_desc} "
                        f"using ONLY {target_script} script. Do NOT switch to any other language or script in 'beat2'.\n\n"
                        f"{final_user_content}"
                    )
                    retry_messages = [*messages[:-1], {"role": "user", "content": retry_user}]
                else:
                    retry_messages = [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": (
                                f"CRITICAL: Respond strictly in {target_lang_desc} "
                                f"using ONLY {target_script} script.\n\n{user_text}"
                            ),
                        },
                    ]
                retry_payload = {
                    "model": self.settings.llm_model,
                    "messages": retry_messages,
                    "max_tokens": 450,
                    "temperature": 0.4,
                    "response_format": {"type": "json_object"},
                }
                self.last_llm_attempts += 1
                t0 = time.perf_counter()
                retry_resp = await self._client.post("/v2/chat/completions", json=retry_payload, timeout=llm_timeout)
                total_latency_ms += (time.perf_counter() - t0) * 1000.0
                if retry_resp.status_code < 400:
                    retry_data = retry_resp.json()
                    self.last_llm_request_id = _extract_request_id(retry_resp.headers, retry_data)
                    r_choices = retry_data.get("choices") or [{}]
                    r_choice0 = r_choices[0] if isinstance(r_choices[0], dict) else {}
                    r_content = str((r_choice0.get("message") or {}).get("content") or "").strip()
                    r_opener, r_beat2 = _parse_two_beat_json(r_content)
                    if r_opener or r_beat2:
                        r_scripts, _ = detect_mixed_indic_scripts(f"{r_opener} {r_beat2}")
                        r_ok, r_bad = _eval_script_purity(r_scripts)
                        if (not r_ok, r_bad) < (not orig_ok, orig_bad):
                            opener, beat2 = r_opener, r_beat2
        if not (opener or beat2):
            self.last_llm_empty_diag = {
                "request_id": self.last_llm_request_id,
                "finish_reason": last_finish or "unknown",
                "content_len": last_len,
                "keys": last_keys,
                "attempts": len(attempt_specs),
            }
        return opener, beat2, round(total_latency_ms, 1)

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "input.wav",
        language_code: str = "unknown",
        mode: str = "codemix",
    ) -> STTResult:
        """Transcribe live user voice using Saaras v4."""
        t0 = time.perf_counter()
        files = {"file": (filename, audio_bytes, "audio/wav")}
        data = {
            "model": self.settings.stt_model,
            "language_code": language_code,
            "mode": mode,
        }
        resp = await self._client.post("/speech-to-text", files=files, data=data, timeout=25.0)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise SarvamAPIError(
                f"Saaras failed ({resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
                retry_after_sec=_parse_retry_after(resp.headers),
                request_id=_extract_request_id(resp.headers),
            )
        body = resp.json()
        return STTResult(
            transcript=str(body.get("transcript", "")).strip(),
            language_code=str(body.get("language_code") or language_code),
            latency_ms=round(latency_ms, 1),
            request_id=_extract_request_id(resp.headers, body),
        )

    def _build_tts_payload(
        self,
        *,
        text: str,
        model: str,
        speaker: str,
        language_code: str,
        codec: str,
        sample_rate: int,
        pace: float = 1.0,
        pitch: float = 0.0,
        loudness: float = 1.0,
        dict_id: str | None = None,
    ) -> dict[str, Any]:
        norm_codec, norm_sr = validate_codec_sample_rate(codec, sample_rate)
        payload: dict[str, Any] = {
            "text": text,
            "model": model,
            "speaker": speaker,
            "language_code": language_code,
            "output_audio_codec": norm_codec,
            "speech_sample_rate": norm_sr,
            "pace": pace,
            "pitch": pitch,
            "loudness": loudness,
        }
        if dict_id:
            payload["dict_id"] = dict_id
        return payload

    async def tts_rest(
        self,
        *,
        text: str,
        model: str,
        speaker: str,
        language_code: str,
        codec: str | None = None,
        sample_rate: int | None = None,
        pace: float = 1.0,
        pitch: float = 0.0,
        loudness: float = 1.0,
        dict_id: str | None = None,
        timeout_sec: float | None = None,
    ) -> TTSResult:
        """One-shot REST synthesis (POST /text-to-speech) capturing warnings + request_id."""
        use_codec = codec or self.settings.audio_codec
        use_sr = sample_rate or self.settings.sample_rate
        payload = self._build_tts_payload(
            text=text,
            model=model,
            speaker=speaker,
            language_code=language_code,
            codec=use_codec,
            sample_rate=use_sr,
            pace=pace,
            pitch=pitch,
            loudness=loudness,
            dict_id=dict_id if dict_id is not None else self.settings.dict_id,
        )
        timeout = timeout_sec or (
            self.settings.pro_timeout_sec if "pro" in model else self.settings.flash_timeout_sec
        )
        t0 = time.perf_counter()
        try:
            resp = await self._client.post("/text-to-speech", json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise SarvamAPIError(f"TTS timeout after {timeout}s for {model}", status_code=504) from exc
        total_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise SarvamAPIError(
                f"TTS REST failed ({resp.status_code}) on {model}: {resp.text[:300]}",
                status_code=resp.status_code,
                retry_after_sec=_parse_retry_after(resp.headers),
                request_id=_extract_request_id(resp.headers),
            )
        body = resp.json()
        audios = body.get("audios") or []
        audio_bytes = base64.b64decode("".join(audios))
        if not audio_bytes or (audio_bytes.startswith(b"RIFF") and len(audio_bytes) <= 44):
            raise SarvamAPIError(
                f"TTS REST returned empty/truncated audio on {model}",
                status_code=502,
                request_id=_extract_request_id(resp.headers, body),
            )
        return TTSResult(
            audio_bytes=audio_bytes,
            codec=use_codec,
            sample_rate=use_sr,
            model=model,
            speaker=speaker,
            transport="rest",
            ttfa_ms=round(total_ms, 1),
            total_ms=round(total_ms, 1),
            request_id=_extract_request_id(resp.headers, body),
            warnings=_parse_warnings(resp.headers, body),
        )

    async def tts_stream(
        self,
        *,
        text: str,
        model: str,
        speaker: str,
        language_code: str,
        codec: str | None = None,
        sample_rate: int | None = None,
        pace: float = 1.0,
        pitch: float = 0.0,
        loudness: float = 1.0,
        dict_id: str | None = None,
        timeout_sec: float | None = None,
        on_chunk: Callable[[bytes], None] | None = None,
    ) -> TTSResult:
        """HTTP streaming synthesis (POST /text-to-speech/stream) measuring true byte TTFA.

        Cancelling the surrounding asyncio Task cleanly closes the HTTP stream so
        barge-ins stop upstream work immediately.
        """
        use_codec = codec or self.settings.audio_codec
        use_sr = sample_rate or self.settings.sample_rate
        payload = self._build_tts_payload(
            text=text,
            model=model,
            speaker=speaker,
            language_code=language_code,
            codec=use_codec,
            sample_rate=use_sr,
            pace=pace,
            pitch=pitch,
            loudness=loudness,
            dict_id=dict_id if dict_id is not None else self.settings.dict_id,
        )
        timeout = timeout_sec or (
            self.settings.pro_timeout_sec if "pro" in model else self.settings.flash_timeout_sec
        )
        t0 = time.perf_counter()
        ttfa_ms: float | None = None
        pcm_ttfa_ms: float | None = None
        first_chunk_bytes = 0
        total_bytes = 0
        chunk_count = 0
        chunks: list[bytes] = []
        wav_header_bytes = 44 if use_codec == "wav" else 0
        try:
            async with self._client.stream(
                "POST", "/text-to-speech/stream", json=payload, timeout=timeout
            ) as resp:
                if resp.status_code >= 400:
                    err_text = (await resp.aread()).decode("utf-8", errors="replace")
                    raise SarvamAPIError(
                        f"TTS stream failed ({resp.status_code}) on {model}: {err_text[:300]}",
                        status_code=resp.status_code,
                        retry_after_sec=_parse_retry_after(resp.headers),
                        request_id=_extract_request_id(resp.headers),
                    )
                headers = resp.headers
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    now_ms = (time.perf_counter() - t0) * 1000.0
                    chunk_count += 1
                    if ttfa_ms is None:
                        ttfa_ms = now_ms
                        first_chunk_bytes = len(chunk)
                    total_bytes += len(chunk)
                    if pcm_ttfa_ms is None and total_bytes > wav_header_bytes:
                        pcm_ttfa_ms = now_ms
                    chunks.append(chunk)
                    if on_chunk:
                        on_chunk(chunk)
        except httpx.TimeoutException as exc:
            raise SarvamAPIError(f"TTS stream timeout after {timeout}s for {model}", status_code=504) from exc

        raw_audio = b"".join(chunks)
        if not raw_audio or (raw_audio.startswith(b"RIFF") and len(raw_audio) <= wav_header_bytes):
            raise SarvamAPIError(
                f"TTS stream ended with empty/header-only audio on {model}",
                status_code=502,
                request_id=_extract_request_id(headers),
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        final_ttfa = round(ttfa_ms if ttfa_ms is not None else total_ms, 1)
        return TTSResult(
            audio_bytes=raw_audio,
            codec=use_codec,
            sample_rate=use_sr,
            model=model,
            speaker=speaker,
            transport="stream",
            ttfa_ms=final_ttfa,
            total_ms=round(total_ms, 1),
            pcm_ttfa_ms=round(pcm_ttfa_ms if pcm_ttfa_ms is not None else final_ttfa, 1),
            first_chunk_bytes=first_chunk_bytes,
            chunk_count=chunk_count,
            request_id=_extract_request_id(headers),
            warnings=_parse_warnings(headers),
        )


class MockSarvamClient:
    """Offline simulator so the UI, tests, and CI run without burning beta quota."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.simulated_pro_ttfa_ms: float = 2100.0
        self.simulated_flash_ttfa_ms: float = 240.0
        self.inject_429_once: bool = False
        self.stream_calls_cancelled: int = 0
        self.last_prism_request_id: str | None = None
        self.last_llm_request_id: str | None = None

    async def aclose(self) -> None:
        return None

    async def warmup(self) -> float:
        return 0.0

    async def decide_routing(self, text: str, *, timeout_sec: float | None = None) -> PrismDecision:
        await asyncio.sleep(0.045)  # ~45ms realistic Prism latency
        self.last_prism_request_id = f"mock-prism-{uuid.uuid4().hex[:8]}"
        lower = text.lower()
        dramatic_markers = [
            "story", "कहानी", "whisper", "laugh", "scam", "dar", "डर",
            "raat", "रात", "secret", "ghost", "भूत", "joke", "funny",
            "angry", "गुस्सा", "cry", "रो", "suspense", "drama", "अरे",
            "!", "<", "[",
        ]
        hit = sum(1 for m in dramatic_markers if m in lower)
        if hit >= 2:
            prob = 0.91
            emotion = "whisper" if ("secret" in lower or "raat" in lower or "रात" in lower or "whisper" in lower) else "happy"
            score = 3.6
        elif hit == 1:
            prob = 0.72
            emotion = "happy" if ("joke" in lower or "funny" in lower or "laugh" in lower) else "whisper"
            score = 2.8
        else:
            prob = 0.24
            emotion = "neutral"
            score = 1.1

        probs = {
            "neutral": round(max(0.02, 1.0 - prob), 3),
            "happy": round(prob * 0.45 if emotion == "happy" else prob * 0.15, 3),
            "whisper": round(prob * 0.55 if emotion == "whisper" else prob * 0.12, 3),
            "sad": 0.04,
            "angry": 0.03,
            "fear": 0.03,
        }
        return PrismDecision(
            route_to_pro_prob=prob,
            emotion=emotion,
            emotion_probabilities=probs,
            acting_score=score,
            latency_ms=45.0,
        )

    async def compose_two_beat_reply(
        self,
        user_text: str,
        emotion: str,
        language_code: str,
        use_pro_tags: bool,
        speaker_gender: str | None = None,
        history: list[dict[str, str]] | None = None,
        system_prompt_override: str | None = None,
        language_explicitly_set: bool = False,
        timeout_sec: float | None = None,
    ) -> tuple[str, str, float]:
        from .languages import get_language_spec

        await asyncio.sleep(0.11)
        self.last_llm_request_id = f"mock-llm-{uuid.uuid4().hex[:8]}"
        spec = get_language_spec(language_code)
        if spec.code != "hi-IN":
            opener = spec.sample_flash_text
            if not use_pro_tags:
                return opener, spec.sample_date_inr, 110.0
            beat2 = spec.sample_pro_happy if emotion == "happy" else spec.sample_pro_whisper
            return opener, beat2, 110.0

        is_male = speaker_gender == "male"
        if not use_pro_tags:
            opener = (
                "जी बिल्कुल, मैं आपको इसका सीधा और साफ़ जवाब अभी बताता हूँ।"
                if is_male
                else "जी बिल्कुल, मैं आपको इसका सीधा और साफ़ जवाब अभी बताती हूँ।"
            )
            beat2 = f"आपका सवाल नोट कर लिया है: {user_text[:80]} — सब कुछ सही से तैयार है।"
            return opener, beat2, 110.0

        if emotion == "whisper":
            opener = "सुनो यार, कल रात वाराणसी वाली ट्रेन में एक बहुत अजीब बात हुई।"
            beat2 = "<whisper>जब अचानक लाइट बंद हुई, तो दरवाज़े के बाहर कोई धीमे से मेरा नाम ले रहा था...</whisper> [SIGH] फिर <angry>सब कुछ शांत हो गया!</angry>"
        elif emotion == "happy":
            opener = "अरे वाह, ये तो आज की सबसे मज़ेदार बात सुनी है मैंने!"
            beat2 = "[LAUGH] सच बताऊँ तो <happy>मुझे तो लगा था तुम मज़ाक कर रहे हो,</happy> और अब देखो ₹1,250 भी बच गए!"
        else:
            opener = "अच्छा, ज़रा ध्यान से सुनो क्योंकि ये हिस्सा सबसे ज़रूरी है।"
            beat2 = "<sad>कभी-कभी सब कुछ प्लान के हिसाब से नहीं चलता...</sad> [SIGH] लेकिन हम मिलकर इसका हल निकाल लेंगे।"
        return opener, beat2, 110.0

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "input.wav",
        language_code: str = "unknown",
        mode: str = "codemix",
    ) -> STTResult:
        await asyncio.sleep(0.18)
        return STTResult(
            transcript="अरे यार, रात की कोई suspense story सुनाओ!",
            language_code="hi-IN",
            latency_ms=180.0,
            request_id=f"mock-stt-{uuid.uuid4().hex[:8]}",
        )

    async def tts_rest(
        self,
        *,
        text: str,
        model: str,
        speaker: str,
        language_code: str,
        codec: str | None = None,
        sample_rate: int | None = None,
        pace: float = 1.0,
        pitch: float = 0.0,
        loudness: float = 1.0,
        dict_id: str | None = None,
        timeout_sec: float | None = None,
    ) -> TTSResult:
        is_pro = "pro" in model
        delay_ms = self.simulated_pro_ttfa_ms if is_pro else self.simulated_flash_ttfa_ms
        try:
            await asyncio.sleep(delay_ms / 1000.0)
        except asyncio.CancelledError:
            self.stream_calls_cancelled += 1
            raise
        if is_pro and self.inject_429_once:
            self.inject_429_once = False
            raise SarvamAPIError("Simulated 429 Too Many Requests", status_code=429, retry_after_sec=15.0)
        sr = sample_rate or self.settings.sample_rate
        wav = generate_demo_wav(text, sample_rate=sr, base_freq_hz=260.0 if is_pro else 195.0)
        warnings: list[str] = []
        if is_pro and ("[CRY]" in text or "<lust>" in text):
            warnings.append("high_variance_tag_unstable_in_preview")
        return TTSResult(
            audio_bytes=wav,
            codec=codec or "wav",
            sample_rate=sr,
            model=model,
            speaker=speaker,
            transport="mock",
            ttfa_ms=round(delay_ms, 1),
            total_ms=round(delay_ms, 1),
            pcm_ttfa_ms=round(delay_ms, 1),
            first_chunk_bytes=len(wav),
            chunk_count=1,
            request_id=f"mock-{uuid.uuid4().hex[:10]}",
            warnings=warnings,
        )

    async def tts_stream(
        self,
        *,
        text: str,
        model: str,
        speaker: str,
        language_code: str,
        codec: str | None = None,
        sample_rate: int | None = None,
        pace: float = 1.0,
        pitch: float = 0.0,
        loudness: float = 1.0,
        dict_id: str | None = None,
        timeout_sec: float | None = None,
        on_chunk: Callable[[bytes], None] | None = None,
    ) -> TTSResult:
        res = await self.tts_rest(
            text=text,
            model=model,
            speaker=speaker,
            language_code=language_code,
            codec=codec,
            sample_rate=sample_rate,
            pace=pace,
            pitch=pitch,
            loudness=loudness,
            dict_id=dict_id,
            timeout_sec=timeout_sec,
        )
        if on_chunk:
            for start in range(0, len(res.audio_bytes), 8192):
                on_chunk(res.audio_bytes[start : start + 8192])
                await asyncio.sleep(0.01)
        return res
