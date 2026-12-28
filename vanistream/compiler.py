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
# Matches sentence-ending punctuation (Latin, Indic danda ।, Urdu ।/۔/؟) plus optional closing tag
SENTENCE_SPLIT_RE = re.compile(r"([.!?।۔؟](?:</[a-zA-Z_]+>)?)\s+")
NON_BREAKING_ABBRS = frozenset(
    {
        "डॉ", "श्री", "प्रो", "पं", "स्व", "सं",
        "dr", "mr", "mrs", "ms", "prof", "pt", "smt", "shri", "sri",
        "jr", "sr", "rev", "hon", "rs", "sq", "vs", "eg", "ie", "st",
    }
)
DATE_SLASH_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})\b")
RUPEE_RE = re.compile(r"₹\s?(\d[\d,]*(?:\.\d+)?(?:\s?(?:lakh|crore|thousand|लाख|करोड़|हज़ार)(?!\w))?)")
DATE_BEFORE_RE = re.compile(r"(?:\b(?:on|date|dated|by|till|until|from|before|after)|तारीख)\s*:?\s*$", re.I)
DATE_AFTER_RE = re.compile(r"\s*(?:को|तक|से पहले|/\d{2,4})")
FRACTION_AFTER_RE = re.compile(r"\s*(?:cup|cups|tbsp|tsp|inch|inches|cm|mm|kg|gm|g|ml|oz|lb|litre|liter|of|part|parts)\b", re.I)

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

from .languages import LANGUAGE_BY_CODE

# Fast local entity dictionary derived from the 10-language catalog (+ en-IN).
DEFAULT_ENTITY_SCRIPT_MAP: dict[str, dict[str, str]] = {
    code: spec.entity_map for code, spec in LANGUAGE_BY_CODE.items() if spec.entity_map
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
    *,
    localized_currency: bool = False,
) -> tuple[str, list[str]]:
    """Apply fast deterministic normalization without calling an LLM."""
    changes: list[str] = []
    out = re.sub(r"\s+", " ", text).strip()

    # Expand dd/mm slash dates (e.g., 3/11 -> 3 November)
    def _replace_date(match: re.Match[str]) -> str:
        day, month = int(match.group(1)), int(match.group(2))
        # "24/7" and "3/4 cup" are not dates: require a date cue around the match.
        before, after = match.string[: match.start()], match.string[match.end() :]
        cued = (DATE_BEFORE_RE.search(before) or DATE_AFTER_RE.match(after)) and not FRACTION_AFTER_RE.match(after)
        if cued and 1 <= day <= 31 and 1 <= month <= 12:
            replacement = f"{day} {MONTH_NAMES[month]}"
            changes.append(f"date:{match.group(0)}->{replacement}")
            return replacement
        return match.group(0)

    out = DATE_SLASH_RE.sub(_replace_date, out)

    # Expand INR amounts (default 'rupees' keeps existing tests stable; localized_currency uses native script)
    spec = LANGUAGE_BY_CODE.get(language_code)
    currency_word = spec.currency_word if (localized_currency and spec) else "rupees"

    def _replace_rupee(match: re.Match[str]) -> str:
        amount = match.group(1).replace(",", "")
        replacement = f"{amount} {currency_word}"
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

    # Normalize malformed angle-bracket sound tags (e.g. <sigh>...</sigh> -> [SIGH])
    sound_names = "|".join(sorted(t.lower() for t in VALID_SOUND_TAGS))
    angle_sound_re = re.compile(rf"<(/?)({sound_names})>", re.IGNORECASE)

    def _replace_sound_tag(match: re.Match[str]) -> str:
        closing, name = match.group(1), match.group(2).upper()
        if closing:
            changes.append(f"tag:{match.group(0)}->removed")
            return ""
        replacement = f"[{name}]"
        changes.append(f"tag:{match.group(0)}->{replacement}")
        return replacement

    out = angle_sound_re.sub(_replace_sound_tag, out)

    # Strip empty emotion wrappers emitted by LLMs (e.g. "<happy></happy> text")
    emo_names = "|".join(sorted(VALID_EMOTION_TAGS))
    empty_emo_re = re.compile(rf"<({emo_names})>\s*</\1>", re.IGNORECASE)
    while empty_emo_re.search(out):
        def _drop_empty(m: re.Match[str]) -> str:
            changes.append(f"tag:{m.group(0)}->removed")
            return " "
        out = empty_emo_re.sub(_drop_empty, out)

    out = re.sub(r"\s+", " ", out).strip()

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


def dominant_emotion(text: str) -> str | None:
    """Return the active emotion tag using observed Bulbul v4 Pro precedence (innermost/last wins).

    Live beta run req=20261225_278e326b-4614-4eef-aa53-146863337f0c confirmed that
    `<whisper><fear>...</fear></whisper>` emits:
      conflicting tags '<whisper> <fear>' resolved to '<fear>'
    """
    stack: list[str] = []
    last_emo: str | None = None
    for m in re.finditer(r"<(/?)([a-zA-Z_]+)>", text):
        closing, raw_tag = m.group(1), m.group(2).lower()
        if raw_tag not in VALID_EMOTION_TAGS:
            continue
        if not closing:
            stack.append(raw_tag)
            last_emo = raw_tag
        elif raw_tag in stack:
            stack.remove(raw_tag)
    return last_emo


def detect_nested_emotion_conflicts(text: str) -> list[str]:
    """Lint nested or cross-closed conflicting emotion tags (e.g. <whisper><fear>...</whisper></fear>)."""
    stack: list[str] = []
    conflicts: list[str] = []
    for m in re.finditer(r"<(/?)([a-zA-Z_]+)>", text):
        closing, raw_tag = m.group(1), m.group(2).lower()
        if raw_tag not in VALID_EMOTION_TAGS:
            continue
        if not closing:
            if stack and stack[-1] != raw_tag:
                msg = f"nested tags '<{stack[-1]}>' and '<{raw_tag}>' conflict (Pro resolves to '<{raw_tag}>')"
                if msg not in conflicts:
                    conflicts.append(msg)
            stack.append(raw_tag)
        else:
            if stack and stack[-1] != raw_tag and raw_tag in stack:
                msg = f"cross-closed tag '</{raw_tag}>' while '<{stack[-1]}>' is still open"
                if msg not in conflicts:
                    conflicts.append(msg)
            if raw_tag in stack:
                stack.remove(raw_tag)
    return conflicts


def flatten_conflicting_emotions(text: str) -> tuple[str, str | None]:
    """Flatten nested/cross-closed emotion tangles into one clean balanced emotion span.

    Live beta Findings 8 & 9 showed cross-closed 3-4 emotion tags silently bypass
    `x-tts-warnings` and collapse Bulbul v4 Pro cadence 3x-8x (`4.26` and `1.98 ch/s`).
    We preserve all spoken words and valid `[SOUND]` tags, picking the innermost
    emotion that actually wraps spoken words (falling back to `dominant_emotion`).

    Returns `(sanitized_text, winning_emotion_or_None)`.
    """
    if not detect_nested_emotion_conflicts(text):
        return text, None

    stack: list[str] = []
    last_spoken_emo: str | None = None
    last_any_emo: str | None = None
    pos = 0
    tag_re = re.compile(r"<(/?)([a-zA-Z_]+)>")

    for m in tag_re.finditer(text):
        between = text[pos : m.start()]
        if stack and strip_tags(between):
            last_spoken_emo = stack[-1]
        pos = m.end()

        closing, raw_tag = m.group(1), m.group(2).lower()
        if raw_tag not in VALID_EMOTION_TAGS:
            continue
        if not closing:
            if raw_tag in stack:
                stack.remove(raw_tag)
            stack.append(raw_tag)
            last_any_emo = raw_tag
        elif raw_tag in stack:
            stack.remove(raw_tag)

    tail = text[pos:]
    if stack and strip_tags(tail):
        last_spoken_emo = stack[-1]

    winner = last_spoken_emo or last_any_emo
    # Strip all emotion XML tags while keeping valid [SIGH]/[LAUGH]/[CRY]/[COUGH] sound tags
    emo_tag_re = re.compile(
        r"</?(?:" + "|".join(sorted(VALID_EMOTION_TAGS)) + r")>",
        re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", emo_tag_re.sub(" ", text)).strip()
    if not cleaned:
        return "", None
    if winner:
        return f"<{winner}>{cleaned}</{winner}>", winner
    return cleaned, None


def strip_tags(text: str) -> str:
    """Remove emotion/sound markup so Flash never reads raw tags aloud."""
    cleaned = TAG_PATTERN.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def split_sentences(text: str) -> list[str]:
    """Split text after Latin (. ! ?) or Indic danda (।), skipping honorific/unit abbreviations."""
    stripped = text.strip()
    if not stripped:
        return []
    parts: list[str] = []
    start = 0
    for m in SENTENCE_SPLIT_RE.finditer(stripped):
        punct = m.group(1)
        if punct.startswith("."):
            prefix = stripped[: m.start()]
            if not prefix.endswith("."):
                tok_match = re.search(r"([^\s.]+)$", prefix)
                token = tok_match.group(1) if tok_match else ""
                token = re.sub(r"^(?:</?[a-zA-Z_]+>|[(\"'‘“\[])+", "", token)
                if token in NON_BREAKING_ABBRS or token.lower() in NON_BREAKING_ABBRS:
                    continue
        piece = stripped[start : m.start() + len(punct)].strip()
        if piece:
            parts.append(piece)
        start = m.end()
    tail = stripped[start:].strip()
    if tail:
        parts.append(tail)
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


def _balance_tags(pieces: list[str]) -> list[str]:
    """Close open emotion tags per chunk, reopen in next, and drop duplicate opens/closes."""
    open_tags: list[str] = []
    out: list[str] = []
    tag_re = re.compile(r"<(/?)([a-zA-Z_]+)>")
    for piece in pieces:
        prefix = "".join(f"<{t}>" for t in open_tags)
        # Collapse any already-open duplicate tags emitted by an LLM (e.g. <whisper> मैं <whisper> वहां)
        cleaned_parts: list[str] = []
        pos = 0
        for m in tag_re.finditer(piece):
            cleaned_parts.append(piece[pos : m.start()])
            closing, tag = m.group(1), m.group(2).lower()
            pos = m.end()
            if not closing:
                if tag in open_tags:
                    continue
                open_tags.append(tag)
                cleaned_parts.append(f"<{tag}>")
            else:
                if tag in open_tags:
                    open_tags.remove(tag)
                    cleaned_parts.append(f"</{tag}>")
        cleaned_parts.append(piece[pos:])
        body = "".join(cleaned_parts).strip()
        out.append(prefix + body + "".join(f"</{t}>" for t in reversed(open_tags)))
    return out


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

    pieces = _balance_tags(pieces)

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


def _merge_chunk_texts(left: str, right: str, common_emotion: str | None) -> str:
    """Join two adjacent beat texts, collapsing redundant `</emo> <emo>` seams."""
    if common_emotion:
        close_tag = f"</{common_emotion}>"
        open_tag = f"<{common_emotion}>"
        if left.lower().endswith(close_tag) and right.lower().startswith(open_tag):
            return f"{left[: -len(close_tag)].rstrip()} {right[len(open_tag) :].lstrip()}"
    return f"{left} {right}"


def pack_beats(beats: list[CompiledChunk], max_chars: int = 480) -> list[CompiledChunk]:
    """Pack adjacent compatible continuation beats up to `max_chars`.

    Eliminates per-sentence micro-request fan-out (which caused 3-17 TTS calls/turn
    and premature LRU cache eviction in production) while preserving:
      - Single-emotion isolation (distinct emotions never merge)
      - Separation between plain, emotion-tagged, and sound-tagged beats
      - Strict `<= max_chars` Bulbul request length limits
    """
    if len(beats) <= 1:
        return list(beats)

    def _sig(chunk: CompiledChunk) -> tuple[frozenset[str], frozenset[str]]:
        emos = frozenset(t for t in chunk.tags if t in VALID_EMOTION_TAGS)
        sounds = frozenset(t for t in chunk.tags if t in VALID_SOUND_TAGS)
        return emos, sounds

    packed: list[CompiledChunk] = []
    for beat in beats:
        if not packed:
            packed.append(beat)
            continue
        prev = packed[-1]
        prev_emos, prev_sounds = _sig(prev)
        cur_emos, cur_sounds = _sig(beat)

        same_untagged = (
            not prev.tags
            and not beat.tags
            and not prev.unknown_tags
            and not beat.unknown_tags
        )
        same_single_emo = (
            len(prev_emos) == 1
            and prev_emos == cur_emos
            and not prev_sounds
            and not cur_sounds
            and not prev.unknown_tags
            and not beat.unknown_tags
        )
        if same_untagged or same_single_emo:
            common_emo = next(iter(prev_emos)) if same_single_emo else None
            candidate = _merge_chunk_texts(prev.text, beat.text, common_emo)
            if len(candidate) <= max_chars:
                tags, unknown = extract_tags(candidate)
                packed[-1] = CompiledChunk(
                    text=candidate,
                    tags=tags,
                    unknown_tags=unknown,
                    is_high_variance=any(t in HIGH_VARIANCE_TAGS for t in tags),
                    is_opening_beat=prev.is_opening_beat,
                    has_multi_emotion_shift=(sum(1 for t in tags if t in VALID_EMOTION_TAGS) >= 2),
                    normalized_changes=prev.normalized_changes or beat.normalized_changes,
                )
                continue
        packed.append(beat)
    return packed


EMOTION_SPAN_RE = re.compile(r"(<([a-zA-Z_]+)>.*?</\2>)", re.DOTALL | re.IGNORECASE)


def split_emotion_beats(text: str, max_chars: int = 480) -> list[str]:
    """Split stacked emotion scripts so each Pro request gets at most one emotion tag.

    Live beta testing on bulbul:v4-pro showed that stacking `<whisper>...</whisper>`
    and `<angry>...</angry>` in one call dampens the anger, whereas isolated `<angry>`
    hits hard. Trailing sound tags like `[SIGH]` or `[LAUGH]` stay attached to the
    preceding beat so we never emit an empty-text TTS call.
    """
    stripped = text.strip()
    if not stripped:
        return []

    tags, _ = extract_tags(stripped)
    distinct_emotions = [t for t in tags if t in VALID_EMOTION_TAGS]
    if len(distinct_emotions) < 2:
        return _force_split_long_sentence(stripped, max_chars=max_chars)

    parts: list[str] = []
    pos = 0
    for match in EMOTION_SPAN_RE.finditer(stripped):
        tag_name = match.group(2).lower()
        if tag_name not in VALID_EMOTION_TAGS:
            continue
        before = stripped[pos : match.start()].strip()
        if before:
            if parts and not strip_tags(before):
                parts[-1] = f"{parts[-1]} {before}"
            else:
                parts.append(before)
        span = match.group(1).strip()
        if span:
            parts.append(span)
        pos = match.end()

    tail = stripped[pos:].strip()
    if tail:
        if parts and not strip_tags(tail):
            parts[-1] = f"{parts[-1]} {tail}"
        else:
            parts.append(tail)

    result: list[str] = []
    for part in parts:
        # Attach short untagged connector-only pieces (e.g. "फिर ") to next beat if safe
        result.extend(_force_split_long_sentence(part, max_chars=max_chars))

    # Merge tiny untagged connectors into the next emotional beat when no second emotion is added
    merged: list[str] = []
    i = 0
    while i < len(result):
        cur = result[i]
        cur_tags, _ = extract_tags(cur)
        cur_emos = [t for t in cur_tags if t in VALID_EMOTION_TAGS]
        if (
            not cur_emos
            and len(cur.split()) <= 2
            and i + 1 < len(result)
            and len(cur) + 1 + len(result[i + 1]) <= max_chars
        ):
            merged.append(f"{cur} {result[i + 1]}")
            i += 2
            continue
        merged.append(cur)
        i += 1
    return merged


def split_flash_and_pro_beats(
    text: str,
    language_code: str = "hi-IN",
    max_pro_chars: int = 480,
    isolate_emotions: bool = True,
) -> tuple[CompiledChunk, list[CompiledChunk]]:
    """Split a reply into a Flash-friendly opening runway + Pro expressive beats.

    Why Sentence 1 on Flash instead of a 1s filler word ("Arre suno...")?
    Because a 1s filler cannot hide a Pro TTFA spike. Giving Flash the entire
    first sentence (~3-5s of real content) creates a natural runway so Pro can
    finish all expressive beats before Flash stops speaking.

    When `isolate_emotions=True`, stacked emotion tags in Beat 2+ are split into
    separate single-emotion Pro calls so each emotion hits at full intensity.
    """
    beats = compile_script(text, language_code=language_code, max_chars=max_pro_chars)
    if not beats:
        empty = CompiledChunk(text="", is_opening_beat=True)
        return empty, []

    first = beats[0]
    if first.tags and len(beats) == 1:
        # A one-sentence acted line: a neutral runway would leave Pro nothing to perform.
        return CompiledChunk(text="", is_opening_beat=True), beats
    flash_opener = CompiledChunk(
        text=strip_tags(first.text),
        tags=[],
        unknown_tags=[],
        is_high_variance=False,
        is_opening_beat=True,
        normalized_changes=first.normalized_changes,
    )
    if len(beats) <= 1:
        return flash_opener, []

    raw_tail = beats[1:]
    if not isolate_emotions:
        return flash_opener, pack_beats(raw_tail, max_chars=max_pro_chars)

    pro_beats: list[CompiledChunk] = []
    for beat in raw_tail:
        if beat.has_multi_emotion_shift:
            for sub in split_emotion_beats(beat.text, max_chars=max_pro_chars):
                sub_tags, sub_unknown = extract_tags(sub)
                pro_beats.append(
                    CompiledChunk(
                        text=sub,
                        tags=sub_tags,
                        unknown_tags=sub_unknown,
                        is_high_variance=any(t in HIGH_VARIANCE_TAGS for t in sub_tags),
                        is_opening_beat=False,
                        has_multi_emotion_shift=False,
                    )
                )
        else:
            pro_beats.append(beat)
    return flash_opener, pack_beats(pro_beats, max_chars=max_pro_chars)
