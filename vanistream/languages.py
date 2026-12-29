"""10-Indian-language (+ en-IN) catalog matching Sarvam Bulbul BCP-47 codes.

Verified against docs.sarvam.ai:
  - Supported codes: hi-IN, bn-IN, ta-IN, te-IN, kn-IN, ml-IN, mr-IN, gu-IN, pa-IN, od-IN, en-IN
  - Note: Odia uses `od-IN` (not `or-IN`); speaker language tags use `or`.
  - On Bulbul v4, any supported `language_code` works with any persona ID (though
    language-matched personas yield the most natural prosody).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    name: str
    native_name: str
    script_name: str
    currency_word: str
    sample_flash_text: str
    sample_pro_whisper: str
    sample_pro_happy: str
    sample_date_inr: str
    entity_map: dict[str, str]


SUPPORTED_LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec(
        code="hi-IN",
        name="Hindi",
        native_name="हिन्दी",
        script_name="Devanagari",
        currency_word="रुपये",
        sample_flash_text="सुनो यार, कल रात वाराणसी वाली ट्रेन में एक बहुत अजीब बात हुई।",
        sample_pro_whisper="<whisper>जब अचानक लाइट बंद हुई, तो दरवाज़े के बाहर कोई धीमे से मेरा नाम ले रहा था।</whisper>",
        sample_pro_happy="<happy>वाह, ₹1,250 बच गए और काम भी समय पर पूरा हो गया! [LAUGH]</happy>",
        sample_date_inr="तारीख 3/11 को वाराणसी में ₹1,250 का भुगतान हुआ।",
        entity_map={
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
        },
    ),
    LanguageSpec(
        code="bn-IN",
        name="Bengali",
        native_name="বাংলা",
        script_name="Bengali",
        currency_word="টাকা",
        sample_flash_text="শোনো, কাল রাতে কলকাতা ফেরার পথে এক অদ্ভুত ঘটনা ঘটেছে।",
        sample_pro_whisper="<whisper>হঠাৎ আলো নিভে গেলে দরজার বাইরে কেউ আস্তে করে আমার নাম ডাকছিল।</whisper>",
        sample_pro_happy="<happy>দারুণ খবর! ₹1,250 সেভ হয়েছে আর কাজটাও শেষ! [LAUGH]</happy>",
        sample_date_inr="On 3/11 Kolkata তে ₹1,250 পেমেন্ট হয়েছে।",
        entity_map={
            "Kolkata": "কলকাতা",
            "Mumbai": "মুম্বাই",
            "Delhi": "দিল্লি",
            "Bengaluru": "বেঙ্গালুরু",
            "Chennai": "চেন্নাই",
            "Varanasi": "বারাণসী",
            "Sarvam": "সর্বম",
        },
    ),
    LanguageSpec(
        code="ta-IN",
        name="Tamil",
        native_name="தமிழ்",
        script_name="Tamil",
        currency_word="ரூபாய்",
        sample_flash_text="கேளுங்க, நேத்து ராத்திரி சென்னை ரயில்ல ஒரு விசித்திரமான விஷயம் நடந்தது.",
        sample_pro_whisper="<whisper>திடீர்னு விளக்கு அணைஞ்சப்போ, கதவுக்கு வெளியே யாரோ மெதுவா என் பேரை கூப்பிட்டாங்க.</whisper>",
        sample_pro_happy="<happy>சூப்பர்! ₹1,250 மிச்சமாச்சு, வேலையும் நல்லா முடிஞ்சது! [LAUGH]</happy>",
        sample_date_inr="On 3/11 Chennai ல ₹1,250 கட்டணம் செலுத்தப்பட்டது.",
        entity_map={
            "Chennai": "சென்னை",
            "Bengaluru": "பெங்களூரு",
            "Mumbai": "மும்பை",
            "Delhi": "டெல்லி",
            "Kolkata": "கொல்கத்தா",
            "Hyderabad": "ஹைதராபாத்",
            "Sarvam": "சர்வம்",
        },
    ),
    LanguageSpec(
        code="te-IN",
        name="Telugu",
        native_name="తెలుగు",
        script_name="Telugu",
        currency_word="రూపాయలు",
        sample_flash_text="వినండి, నిన్న రాత్రి హైదరాబాద్ రైలులో ఒక వింత విషయం జరిగింది.",
        sample_pro_whisper="<whisper>అకస్మాత్తుగా లైట్ ఆరిపోగానే, తలుపు బయట ఎవరో మెల్లగా నా పేరు పిలిచారు.</whisper>",
        sample_pro_happy="<happy>అద్భుతం! ₹1,250 ఆదా అయింది, పని కూడా పూర్తయింది! [LAUGH]</happy>",
        sample_date_inr="On 3/11 Hyderabad లో ₹1,250 చెల్లించాము.",
        entity_map={
            "Hyderabad": "హైదరాబాద్",
            "Bengaluru": "బెంగళూరు",
            "Chennai": "చెన్నై",
            "Mumbai": "ముంబై",
            "Delhi": "ఢిల్లీ",
            "Sarvam": "సర్వం",
        },
    ),
    LanguageSpec(
        code="kn-IN",
        name="Kannada",
        native_name="ಕನ್ನಡ",
        script_name="Kannada",
        currency_word="ರೂಪಾಯಿ",
        sample_flash_text="ಕೇಳಿ, ನಿನ್ನೆ ರಾತ್ರಿ ಬೆಂಗಳೂರು ಪ್ರಯಾಣದಲ್ಲಿ ಒಂದು ವಿಚಿತ್ರ ಘಟನೆ ನಡೆಯಿತು.",
        sample_pro_whisper="<whisper>ದೀಪ ಆರುತ್ತಿದ್ದಂತೆ, ಬಾಗಿಲ ಹೊರಗೆ ಯಾರೋ ಮೆಲ್ಲಗೆ ನನ್ನ ಹೆಸರು ಕರೆದರು.</whisper>",
        sample_pro_happy="<happy>ಅದ್ಭುತ! ₹1,250 ಉಳಿತಾಯವಾಯಿತು, ಕೆಲಸವೂ ಮುಗಿಯಿತು! [LAUGH]</happy>",
        sample_date_inr="On 3/11 Bengaluru ನಲ್ಲಿ ₹1,250 ಪಾವತಿ ಮಾಡಲಾಯಿತು.",
        entity_map={
            "Bengaluru": "ಬೆಂಗಳೂರು",
            "Bangalore": "ಬೆಂಗಳೂರು",
            "Mumbai": "ಮುಂಬೈ",
            "Delhi": "ದೆಹಲಿ",
            "Chennai": "ಚೆನ್ನೈ",
            "Hyderabad": "ಹೈದರಾಬಾದ್",
            "Sarvam": "ಸರ್ವಂ",
        },
    ),
    LanguageSpec(
        code="ml-IN",
        name="Malayalam",
        native_name="മലയാളം",
        script_name="Malayalam",
        currency_word="രൂപ",
        sample_flash_text="കേൾക്കൂ, ഇന്നലെ രാത്രി ട്രെയിനിൽ ഒരു വിചിത്രമായ സംഭവം ഉണ്ടായി.",
        sample_pro_whisper="<whisper>പെട്ടെന്ന് ലൈറ്റ് അണഞ്ഞപ്പോൾ, വാതിലിനു പുറത്ത് ആരോ പതുക്കെ എന്റെ പേര് വിളിച്ചു.</whisper>",
        sample_pro_happy="<happy>സൂപ്പർ! ₹1,250 ലാഭിച്ചു, ജോലിയും സമയത്ത് തീർന്നു! [LAUGH]</happy>",
        sample_date_inr="On 3/11 Mumbai യിൽ ₹1,250 അടച്ചു.",
        entity_map={
            "Mumbai": "മുംബൈ",
            "Delhi": "ഡൽഹി",
            "Bengaluru": "ബെംഗളൂരു",
            "Chennai": "ചെന്നൈ",
            "Sarvam": "സർവ്വം",
        },
    ),
    LanguageSpec(
        code="mr-IN",
        name="Marathi",
        native_name="मराठी",
        script_name="Devanagari",
        currency_word="रुपये",
        sample_flash_text="ऐका ना, काल रात्री मुंबईच्या प्रवासात एक विचित्र घटना घडली।",
        sample_pro_whisper="<whisper>अचानक लाईट गेल्यावर, दाराबाहेर कोणीतरी हळूच माझं नाव घेत होतं.</whisper>",
        sample_pro_happy="<happy>मस्त! ₹1,250 वाचले आणि काम पण वेळेत पूर्ण झालं! [LAUGH]</happy>",
        sample_date_inr="तारीख 3/11 रोजी Mumbai मध्ये ₹1,250 भरले.",
        entity_map={
            "Mumbai": "मुंबई",
            "Delhi": "दिल्ली",
            "Bengaluru": "बेंगळुरू",
            "Kolkata": "कोलकाता",
            "Varanasi": "वाराणसी",
            "Sarvam": "सर्वम",
        },
    ),
    LanguageSpec(
        code="gu-IN",
        name="Gujarati",
        native_name="ગુજરાતી",
        script_name="Gujarati",
        currency_word="રૂપિયા",
        sample_flash_text="સાંભળો, ગઈ કાલે રાત્રે મુસાફરીમાં એક અજીબ ઘટના બની.",
        sample_pro_whisper="<whisper>અચાનક લાઈટ બંધ થતાં, દરવાજા બહાર કોઈ ધીમેથી મારું નામ બોલતું હતું.</whisper>",
        sample_pro_happy="<happy>વાહ! ₹1,250 બચ્યા અને કામ પણ સરસ રીતે પૂરું થયું! [LAUGH]</happy>",
        sample_date_inr="On 3/11 Mumbai માં ₹1,250 ની ચુકવણી થઈ.",
        entity_map={
            "Mumbai": "મુંબઈ",
            "Delhi": "દિલ્હી",
            "Bengaluru": "બેંગલુરુ",
            "Kolkata": "કોલકાતા",
            "Sarvam": "સર્વમ",
        },
    ),
    LanguageSpec(
        code="pa-IN",
        name="Punjabi",
        native_name="ਪੰਜਾਬੀ",
        script_name="Gurmukhi",
        currency_word="ਰੁਪਏ",
        sample_flash_text="ਸੁਣੋ, ਕੱਲ੍ਹ ਰਾਤ ਸਫ਼ਰ ਵਿੱਚ ਇੱਕ ਬੜੀ ਅਜੀਬ ਗੱਲ ਹੋਈ।",
        sample_pro_whisper="<whisper>ਅਚਾਨਕ ਲਾਈਟ ਬੰਦ ਹੁੰਦੇ ਹੀ, ਦਰਵਾਜ਼ੇ ਦੇ ਬਾਹਰ ਕੋਈ ਹੌਲੀ ਜਿਹੀ ਮੇਰਾ ਨਾਮ ਲੈ ਰਿਹਾ ਸੀ।</whisper>",
        sample_pro_happy="<happy>ਕਮਾਲ ਹੋ ਗਿਆ! ₹1,250 ਬਚ ਗਏ ਤੇ ਕੰਮ ਵੀ ਪੂਰਾ ਹੋ ਗਿਆ! [LAUGH]</happy>",
        sample_date_inr="On 3/11 Delhi ਵਿੱਚ ₹1,250 ਦਾ ਭੁਗਤਾਨ ਹੋਇਆ।",
        entity_map={
            "Delhi": "ਦਿੱਲੀ",
            "Mumbai": "ਮੁੰਬਈ",
            "Bengaluru": "ਬੈਂਗਲੁਰੂ",
            "Kolkata": "ਕੋਲਕਾਤਾ",
            "Sarvam": "ਸਰਵਮ",
        },
    ),
    LanguageSpec(
        code="od-IN",
        name="Odia",
        native_name="ଓଡ଼ିଆ",
        script_name="Odia",
        currency_word="ଟଙ୍କା",
        sample_flash_text="ଶୁଣନ୍ତୁ, ଗତକାଲି ରାତିରେ ଯାତ୍ରା ବେଳେ ଗୋଟିଏ ଅଦ୍ଭୁତ ଘଟଣା ଘଟିଲା।",
        sample_pro_whisper="<whisper>ହଠାତ୍ ଆଲୁଅ ଲିଭିଯିବା ପରେ, କବାଟ ବାହାରେ କିଏ ଧୀରେ ମୋ ନାଁ ଡାକୁଥିଲା।</whisper>",
        sample_pro_happy="<happy>ବହୁତ ବଢ଼ିଆ! ₹1,250 ସଞ୍ଚୟ ହେଲା ଆଉ କାମ ବି ଶେଷ ହେଲା! [LAUGH]</happy>",
        sample_date_inr="On 3/11 Kolkata ରେ ₹1,250 ଦିଆଗଲା।",
        entity_map={
            "Kolkata": "କୋଲକାତା",
            "Delhi": "ଦିଲ୍ଲୀ",
            "Mumbai": "ମୁମ୍ବାଇ",
            "Bengaluru": "ବେଙ୍ଗାଲୁରୁ",
            "Sarvam": "ସର୍ବମ",
        },
    ),
    LanguageSpec(
        code="en-IN",
        name="English (IN)",
        native_name="English",
        script_name="Latin",
        currency_word="rupees",
        sample_flash_text="Listen up, something strange happened on the night train from Varanasi.",
        sample_pro_whisper="<whisper>When the lights suddenly went out, someone outside whispered my name.</whisper>",
        sample_pro_happy="<happy>We shipped the build and saved ₹1,250 too! [LAUGH]</happy>",
        sample_date_inr="On 3/11 we paid ₹1,250 in Varanasi for the ticket.",
        entity_map={},
    ),
)

LANGUAGE_BY_CODE: dict[str, LanguageSpec] = {spec.code: spec for spec in SUPPORTED_LANGUAGES}
INDIC_LANGUAGE_CODES: tuple[str, ...] = tuple(
    spec.code for spec in SUPPORTED_LANGUAGES if spec.code != "en-IN"
)
_CODE_ALIASES: dict[str, str] = {
    "or-in": "od-IN",  # Common ISO-639-1 mix-up: Sarvam API requires od-IN for Odia
    "or": "od-IN",
    "od": "od-IN",
}


def normalize_language_code(code: str | None, *, default: str = "hi-IN") -> str:
    """Validate and canonicalize a Sarvam BCP-47 language code (mapping or-IN -> od-IN)."""
    if not code or not code.strip():
        return default
    raw = code.strip()
    lower = raw.lower()
    if lower in _CODE_ALIASES:
        return _CODE_ALIASES[lower]
    for canonical in LANGUAGE_BY_CODE:
        if canonical.lower() == lower:
            return canonical
    valid = ", ".join(spec.code for spec in SUPPORTED_LANGUAGES)
    raise ValueError(f"Unsupported language_code '{raw}'. Valid codes: {valid}")


def get_language_spec(code: str | None) -> LanguageSpec:
    canonical = normalize_language_code(code)
    return LANGUAGE_BY_CODE[canonical]


EMPTY_FALLBACK_BY_LANG: dict[str, str] = {
    "hi-IN": "माफ़ कीजिए, मैं वह बात ठीक से समझ नहीं पाई। कृपया एक बार फिर कहिए।",
    "bn-IN": "দুঃখিত, আমি কথাটা ঠিক বুঝতে পারিনি। অনুগ্রহ করে আবার বলুন।",
    "ta-IN": "மன்னிக்கவும், நீங்கள் சொன்னது சரியாகப் புரியவில்லை. தயவுசெய்து மீண்டும் சொல்லுங்கள்.",
    "te-IN": "క్షమించండి, మీరు చెప్పినది సరిగ్గా అర్థం కాలేదు. దయచేసి మళ్లీ చెప్పండి.",
    "kn-IN": "ಕ್ಷಮಿಸಿ, ನೀವು ಹೇಳಿದ್ದು ಸರಿಯಾಗಿ ಅರ್ಥವಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಹೇಳಿ.",
    "ml-IN": "ക്ഷമിക്കണം, പറഞ്ഞത് ശരിയായി മനസ്സിലായില്ല. ദയവായി വീണ്ടും പറയൂ.",
    "mr-IN": "माफ करा, मला ते नीट समजलं नाही. कृपया पुन्हा एकदा सांगा.",
    "gu-IN": "માફ કરશો, મને એ વાત બરાબર સમજાઈ નહીં. કૃપા કરીને ફરીથી કહો.",
    "pa-IN": "ਮਾਫ਼ ਕਰਨਾ, ਮੈਨੂੰ ਉਹ ਗੱਲ ਠੀਕ ਤਰ੍ਹਾਂ ਸਮਝ ਨਹੀਂ ਆਈ। ਕਿਰਪਾ ਕਰਕੇ ਦੁਬਾਰਾ ਦੱਸੋ।",
    "od-IN": "କ୍ଷମା କରିବେ, ମୁଁ ସେ କଥା ଠିକ୍ ଭାବରେ ବୁଝିପାରିଲି ନାହିଁ। ଦୟାକରି ପୁଣି କୁହନ୍ତୁ।",
    "en-IN": "Sorry, I missed that for a moment. Could you say that again?",
}


def get_empty_fallback_text(code: str | None) -> str:
    """Return a localized polite retry prompt when Sarvam 105B returns empty content."""
    try:
        canonical = normalize_language_code(code)
    except ValueError:
        canonical = "en-IN"
    return EMPTY_FALLBACK_BY_LANG.get(canonical, EMPTY_FALLBACK_BY_LANG["en-IN"])


STATIC_ACK_BY_LANG: dict[str, tuple[str, ...]] = {
    "hi-IN": ("जी, समझ गई।", "एक मिनट, मैं देख रही हूँ।"),
    "bn-IN": ("হ্যাঁ, বুঝতে পেরেছি।", "একটু দেখছি।"),
    "ta-IN": ("சரி, புரிந்தது.", "ஒரு நிமிடம் பார்க்கிறேன்."),
    "te-IN": ("సరే, అర్థమైంది.", "ఒక్క నిమిషం చూస్తున్నాను."),
    "kn-IN": ("ಸರಿ, ಅರ್ಥವಾಯಿತು.", "ಒಂದು ನಿಮಿಷ ನೋಡುತ್ತೇನೆ."),
    "ml-IN": ("ശരി, മനസ്സിലായി.", "ഒരു നിമിഷം നോക്കാം."),
    "mr-IN": ("हो, समजले.", "एक मिनिट पाहते."),
    "gu-IN": ("હા, સમજાયું.", "એક મિનિટ જોઉં છું."),
    "pa-IN": ("ਜੀ, ਸਮਝ ਆ ਗਿਆ।", "ਇੱਕ ਮਿੰਟ ਵੇਖ ਰਹੀ ਹਾਂ।"),
    "od-IN": ("ହଁ, ବୁଝିଲି।", "ଟିକେ ଦେଖୁଛି।"),
    "en-IN": ("Got it, let me check.", "Sure, one moment."),
}


def get_static_phrases(code: str | None) -> tuple[str, ...]:
    """Return compact localized fallback and acknowledgement phrases for cache pre-warming."""
    try:
        canonical = normalize_language_code(code)
    except ValueError:
        canonical = "en-IN"
    fb = EMPTY_FALLBACK_BY_LANG.get(canonical, EMPTY_FALLBACK_BY_LANG["en-IN"])
    acks = STATIC_ACK_BY_LANG.get(canonical, STATIC_ACK_BY_LANG["en-IN"])
    return (fb, *acks)


_INDIC_SCRIPT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Odia", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
)


def detect_mixed_indic_scripts(text: str) -> tuple[list[str], list[str]]:
    """Detect unexpected Indic script mixing (cross-script chimeras & mid-word splices).

    Ignores Indic danda punctuation (`।`, `॥`, U+0964–U+0965) shared across scripts.
    Returns `(distinct_indic_scripts, spliced_tokens)`.
    """
    def _indic_script(ch: str) -> str | None:
        cp = ord(ch)
        if cp in (0x0964, 0x0965):
            return None
        for name, lo, hi in _INDIC_SCRIPT_RANGES:
            if lo <= cp <= hi:
                return name
        return None

    scripts: list[str] = []
    spliced: list[str] = []
    for token in text.split():
        tok_scripts: list[str] = []
        for ch in token:
            sc = _indic_script(ch)
            if sc:
                if sc not in scripts:
                    scripts.append(sc)
                if sc not in tok_scripts:
                    tok_scripts.append(sc)
        if len(tok_scripts) >= 2:
            spliced.append(token)
    return scripts, spliced


_SCRIPT_TO_CODE: dict[str, str] = {
    "Devanagari": "hi-IN",
    "Bengali": "bn-IN",
    "Gurmukhi": "pa-IN",
    "Gujarati": "gu-IN",
    "Odia": "od-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
}


def detect_language_from_text(text: str) -> str | None:
    """Best-effort detection of the Indic language from Unicode script ranges.

    Returns a Sarvam BCP-47 code (e.g. ``bn-IN``) or ``None`` when the text is
    Latin-only, mixed-script, or contains no Indic characters. Devanagari
    defaults to ``hi-IN`` (Hindi is the most common Devanagari language served
    by Bulbul).
    """
    if not text or not text.strip():
        return None
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        if cp in (0x0964, 0x0965):  # shared Indic danda punctuation
            continue
        for name, lo, hi in _INDIC_SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    if not counts:
        return None
    primary = max(counts, key=counts.get)
    return _SCRIPT_TO_CODE.get(primary)


def list_languages_payload() -> list[dict[str, Any]]:
    return [
        {
            "code": spec.code,
            "name": spec.name,
            "native_name": spec.native_name,
            "script": spec.script_name,
            "currency_word": spec.currency_word,
            "sample_story": f"{spec.sample_flash_text} {spec.sample_pro_whisper}",
            "sample_happy": f"{spec.sample_flash_text} {spec.sample_pro_happy}",
            "sample_factual": spec.sample_date_inr,
        }
        for spec in SUPPORTED_LANGUAGES
    ]
