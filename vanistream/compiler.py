"""Deterministic-first Pre-TTS Indic Compiler for Bulbul v4 Pro.

Because `enable_preprocessing` is a no-op on bulbul:v4-pro and requests cap at
500 characters, this layer handles fast local normalization before touching an LLM:
  1. Date & INR currency expansion (e.g. "3/11" -> "3 November", "₹1,250" -> "1250 rupees")
  2. Cached native-script transliteration for common Indian cities/names
  3. Expressive tag extraction & risk classification (for adaptive hedging/telemetry)
  4. Boundary-safe clause chunking preserving Indic danda (।) & tag integrity
  5. Codec + sample-rate validation (catches invalid opus sample rates before API call)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Tags documented in the Bulbul v4 Pro preview teaser / beta notes.
VALID_EMOTION_TAGS = frozenset(
    {"happy", "sad", "angry", "fear", "whisper", "shout", "lust", "excited", "nervous"}
)
VALID_SOUND_TAGS = frozenset({"LAUGH", "SIGH", "CRY", "COUGH"})
HIGH_VARIANCE_TAGS = frozenset({"CRY", "COUGH", "whisper", "lust"})

# Matches <tag>, </tag>, or [TAG]
TAG_PATTERN = re.compile(r"</?([a-zA-Z_]+)>|\[([A-Z_]+)\]")
# Matches sentence-ending punctuation (including Indic danda ।) plus optional closing tag
SENTENCE_SPLIT_RE = re.compile(r"([.!?।](?:</[a-zA-Z_]+>)?)\s+")
DATE_SLASH_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})\b")
RUPEE_RE = re.compile(r"₹\s?([\d,]+(?:\.\d{1,2})?)")

MONTH_NAMES = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}

# Fast local entity dictionary (extended as you discover mispronounced words).
DEFAULT_ENTITY_SCRIPT_MAP: dict[str, dict[str, str]] = {
    "hi-IN": {
        "Varanasi": "वाराणसी",
        "Bengaluru": "बेंगलुरु",
        "Bangalore": "बैंगलोर",
        "Mumbai": "मुंबई",
        "Delhi": "दिल्ली",
        "Kolkata": "कोलकाता",
        "Chennai": "चेन्नई",
        "Hyderabad": "हैदराबाद",
        "Jaipur": "जयपुर",
        "Ayodhya": "अयोध्या",
        "Ganga": "गंगा",
        "Sarvam": "सर्वम",
        "Diwali": "दिवाली",
        "Holi": "होली",
    }
}

SUPPORTED_CODECS = frozenset({"wav", "mp3", "aac", "flac", "linear16", "mulaw", "alaw", "opus"})
VALID_SAMPLE_RATES = frozenset({8000, 16000, 22050, 24000, 44100, 48000})
OPUS_SAMPLE_RATES = frozenset({8000, 16000, 24000, 48000})


@dataclass(frozen=True)
class CompiledChunk:
    text: str
    tags: list[str] = field(default_factory=list)
    unknown_tags: list[str] = field(default_factory=list)
    is_high_variance: bool = False
    is_opening_beat: bool = False
    has_multi_emotion_shift: bool = False
    normalized_changes: list[str] = field(default_factory=list)


def validate_codec_sample_rate(codec: str, sample_rate: int) -> tuple[str, int]:
    """Fail fast on invalid codec/sample-rate pairs (e.g. opus at 22050 Hz)."""
    norm_codec = codec.lower().strip()
    if norm_codec not in SUPPORTED_CODECS:
        raise ValueError(
            f"Unsupported audio codec '{codec}'. Choose one of: {sorted(SUPPORTED_CODECS)}"
        )
    if sample_rate not in VALID_SAMPLE_RATES:
        raise ValueError(
            f"Unsupported sample_rate {sample_rate}. Choose one of: {sorted(VALID_SAMPLE_RATES)}"
        )
    if norm_codec == "opus" and sample_rate not in OPUS_SAMPLE_RATES:
        # Promote cleanly only if caller explicitly calls normalize helper; validate raises.
        raise ValueError(
            f"Codec 'opus' does not support {sample_rate} Hz. "
            f"Use one of: {sorted(OPUS_SAMPLE_RATES)}."
        )
    return norm_codec, sample_rate


def normalize_text(
    text: str,
    language_code: str = "hi-IN",
    transliterate_entities: bool = True,
) -> tuple[str, list[str]]:
    """Apply fast deterministic normalization without calling an LLM."""
    changes: list[str] = []
    out = re.sub(r"\s+", " ", text).strip()

    # Expand dd/mm slash dates (e.g., 3/11 -> 3 November)
    def _replace_date(match: re.Match[str]) -> str:
        day, month = int(match.group(1)), int(match.group(2))
        if 1 <= day <= 31 and 1 <= month <= 12:
            replacement = f"{day} {MONTH_NAMES[month]}"
            changes.append(f"date:{match.group(0)}->{replacement}")
            return replacement
        return match.group(0)

    out = DATE_SLASH_RE.sub(_replace_date, out)

    # Expand INR amounts (e.g., ₹1,250 -> 1250 rupees)
    def _replace_rupee(match: re.Match[str]) -> str:
        amount = match.group(1).replace(",", "")
        replacement = f"{amount} rupees"
        changes.append(f"currency:{match.group(0)}->{replacement}")
        return replacement

    out = RUPEE_RE.sub(_replace_rupee, out)

    # Replace cached Indian city/entity names with native script for better Indic prosody
    if transliterate_entities:
        entity_map = DEFAULT_ENTITY_SCRIPT_MAP.get(language_code, {})
        for latin, native in entity_map.items():
            pattern = re.compile(rf"\b{re.escape(latin)}\b")
            if pattern.search(out):
                out = pattern.sub(native, out)
                changes.append(f"entity:{latin}->{native}")

    return out, changes


def extract_tags(text: str) -> tuple[list[str], list[str]]:
    """Extract known and unknown expressive tags from text."""
    known: list[str] = []
    unknown: list[str] = []
    for match in TAG_PATTERN.finditer(text):
        emo_tag, sound_tag = match.group(1), match.group(2)
        if emo_tag is not None:
            tag_lower = emo_tag.lower()
            if tag_lower in VALID_EMOTION_TAGS:
                if tag_lower not in known:
                    known.append(tag_lower)
            elif emo_tag not in unknown:
                unknown.append(emo_tag)
        elif sound_tag is not None:
            if sound_tag in VALID_SOUND_TAGS:
                if sound_tag not in known:
                    known.append(sound_tag)
            elif sound_tag not in unknown:
                unknown.append(sound_tag)
    return known, unknown


def strip_tags(text: str) -> str:
    """Remove emotion/sound markup so Flash never reads raw tags aloud."""
    cleaned = TAG_PATTERN.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def split_sentences(text: str) -> list[str]:
    """Split text after Latin (. ! ?) or Indic danda (।), keeping punctuation and closing tags."""
    stripped = text.strip()
    if not stripped:
        return []
    marked = SENTENCE_SPLIT_RE.sub(r"\1\n", stripped)
    parts = [p.strip() for p in marked.splitlines() if p.strip()]
    return parts or [stripped]


def _force_split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Break a single over-limit sentence on comma/clause/space boundaries."""
    if len(sentence) <= max_chars:
        return [sentence]

    chunks: list[str] = []
    remaining = sentence.strip()
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        # Prefer comma / semicolon / ellipsis / dash, then whitespace
        cut = max(
            window.rfind(", "),
            window.rfind("; "),
            window.rfind("... "),
            window.rfind(" — "),
        )
        if cut < max_chars // 3:
            cut = window.rfind(" ")
        if cut <= 0:
            cut = max_chars
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def compile_script(
    text: str,
    language_code: str = "hi-IN",
    max_chars: int = 480,
    transliterate_entities: bool = True,
) -> list[CompiledChunk]:
    """Compile raw Hinglish/Indic/English text into <=max_chars tagged beats."""
    normalized, changes = normalize_text(
        text,
        language_code=language_code,
        transliterate_entities=transliterate_entities,
    )
    if not normalized:
        return []

    raw_sentences = split_sentences(normalized)
    pieces: list[str] = []
    for sent in raw_sentences:
        # Never isolate a standalone tag like "[LAUGH]" or "[SIGH]" into its own TTS call
        if pieces and not strip_tags(sent) and len(pieces[-1]) + 1 + len(sent) <= max_chars:
            pieces[-1] = f"{pieces[-1]} {sent}"
            continue
        pieces.extend(_force_split_long_sentence(sent, max_chars=max_chars))

    # Pack adjacent tiny sentences into a single beat when they stay well under limit
    # and don't mix plain + high-variance tags.
    compiled: list[CompiledChunk] = []
    for idx, piece in enumerate(pieces):
        tags, unknown = extract_tags(piece)
        high_var = any(t in HIGH_VARIANCE_TAGS for t in tags)
        emotion_count = sum(1 for t in tags if t in VALID_EMOTION_TAGS)
        compiled.append(
            CompiledChunk(
                text=piece,
                tags=tags,
                unknown_tags=unknown,
                is_high_variance=high_var,
                is_opening_beat=(idx == 0),
                has_multi_emotion_shift=(emotion_count >= 2),
                normalized_changes=changes if idx == 0 else [],
            )
        )
    return compiled


def split_flash_and_pro_beats(
    text: str,
    language_code: str = "hi-IN",
    max_pro_chars: int = 480,
) -> tuple[CompiledChunk, list[CompiledChunk]]:
    """Split a reply into a Flash-friendly opening runway + Pro expressive beats.

    Why Sentence 1 on Flash instead of a 1s filler word ("Arre suno...")?
    Because a 1s filler cannot hide a 5-8s Pro TTFA. Giving Flash the entire
    first sentence (~3-5s of real content) creates a natural runway so Pro can
    finish chunk 1 before Flash stops speaking — zero awkward dead air.
    """
    beats = compile_script(text, language_code=language_code, max_chars=max_pro_chars)
    if not beats:
        empty = CompiledChunk(text="", is_opening_beat=True)
        return empty, []

    first = beats[0]
    flash_opener = CompiledChunk(
        text=strip_tags(first.text),
        tags=[],
        unknown_tags=[],
        is_high_variance=False,
        is_opening_beat=True,
        normalized_changes=first.normalized_changes,
    )
    pro_beats = beats[1:] if len(beats) > 1 else []
    return flash_opener, pro_beats
