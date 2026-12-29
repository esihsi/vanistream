# VaniStream

**Real-time Flash-to-Pro hybrid expressive TTS streaming runtime for Sarvam AI (`bulbul:v4-pro` beta, `bulbul:v4-flash`, `sarvam-prism`, `sarvam-105b-conversations`, and `saaras:v4`).**

Built for the **Sarvam Year-End Hackathon — Beta Testers Track**.

> **The problem:** `bulbul:v4-pro` unlocks expressive Indian-language acting (`<whisper>`, `[LAUGH]`, `[SIGH]`, `<angry>`, `<fear>`), and on warm healthy sockets its `/stream` matches Flash TTFA (`127–137 ms`). In real production traffic, however, it hits **silent `0.0 dBFS` clipping (`warn=[]`)**, **cross-closed tag cadence collapses (`3.15×` slower)**, **tail spikes (`1.49 s` Pro / `1.88 s` Flash)**, **`+3.8–4.7 dB` Flash→Pro loudness cliffs**, **`enable_preprocessing`/`enable_cached_responses` no-ops**, and **multi-turn `105B` script/numeral bugs**.
>
> **What VaniStream does:** VaniStream is a **production hardening & diagnostics runtime** across `bulbul:v4-flash`, `bulbul:v4-pro`, `sarvam-prism`, `sarvam-105b-conversations`, and `saaras:v4`. It uses **Sentence 1 on Flash** (~3–5 s of real speech) as a live **audio runway** to mask tail spikes and outages (`429`/circuit-breaker fallback), routes turns with **Prism**, enforces **`-1.0 dBTP` soft limiting + malformed-tag sanitization**, streams over **binary WebSockets (`ws_binary`, `475–564 ms` warm / `279 ms` cache hit)**, and records exact `request_id` telemetry across **10 Indian languages**.

---

## Top 5 Actionable Bugs for Sarvam Engineering (TL;DR)

| Priority | Model | Bug | Verified Repro `request_id`(s) | Suggested Fix |
|---|---|---|---|---|
| **P0** | `bulbul:v4-pro` & `v4-flash` | **Silent `0.0 dBFS` clipping (`warn=[]`)** across `en/hi/bn/gu/mr` (`28/180` Railway turns; up to `clip=7` live) | `20261229_70c0bf71-5856-4e0b-ba6b-3927cf421925` (`clip=7`), `20261225_f183bbd9-84a1-435f-8ab6-0e1f862b1d10` (`clip=6`) | Internal `-1.0 dBTP` limiter or emit `x-tts-warnings` |
| **P0** | `bulbul:v4-pro` | **Cross-closed emotion tags collapse cadence silently** (`10.07–11.27 s`, `1.89 ch/s`, `warn=[]` vs **`3.20–3.60 s`, `3.15×` faster**) | `20261225_268f09c3-1d5b-48b5-99fb-6f1010599768` vs `20261225_8773dc14-377b-4dca-887e-d3a5469519b7` | Canonicalize/reject cross-closed tags server-side & warn |
| **P1** | `sarvam-105b-conversations` | **Cross-lingual numeral hallucination & fake correction** (`bn_85_native` `3/3` vs `hi→bn/mr/gu` `0/5`; invented `"एक्सी पंचाश"` & `"पंचाश"`=50) | `20261229_e9b9d915-979d-4346-9fae-5676bf6f4147`, `20261229_aea8e010-7d0a-4aee-b14b-f1ca797c5bc1` | Add cross-lingual `0–100` numeral & correction post-training |
| **P1** | `sarvam-105b-conversations` | **Mid-chat Hindi lock-in, split `en/hi` JSON reply (`ca6d2cf980`) & user gender bleed (`f3c2fcf083`)** | `20261229_b9bf771b-6d8f-4d1b-b593-bed8697997ba` / `20261229_0eca1de1-c81e-4221-896e-3d91e02ce551`, `20261229_34dc8ba1-5231-4895-8023-b28530e040ef` | Add `response_language` param; enforce JSON script consistency & first-person gender scope |
| **P1** | `bulbul:v4-pro` & `v4-flash` | **Tail spikes (`1486 ms` Pro / `1883 ms` Flash) & `+3.8–4.7 dB` Flash→Pro loudness cliff** | `20261227_0bfc6772-269d-4b28-80ea-0249e4a4f7fd` (`1486 ms`), `20261225_3e8565fb-d76f-4cdf-9a1d-40cb45165a16` vs `20261225_f183bbd9-84a1-435f-8ab6-0e1f862b1d10` | Target-LUFS normalization across Flash/Pro & tighter tail autoscaling |

---

## Architecture

```mermaid
flowchart LR
    UV["User Voice"] --> SB{"stt_breaker"}
    SB -->|Closed| STT["Saaras v4\n(codemix STT)"]
    UT["User Text"] --> ORCH["Turn Task\n(CancellationBus)"]
    STT --> ORCH

    ORCH -->|"parallel"| P["Sarvam Prism\n(~71-135ms: noul >= 0.55\nOR score >= 1.2)"]
    ORCH -->|"parallel"| LB{"llm_breaker"}
    LB -->|Closed| LLM["Sarvam 105B\n(2-Beat Composer)"]
    LB -->|"Open / Empty"| FB["Localized Flash\nFallback"]

    P --> CMP["Indic Pre-TTS Compiler\n(Dates, INR, Entities,\nflatten tags, <=480ch)"]
    LLM --> CMP
    FB --> CMP

    CMP -->|"Opener + Untagged Beats\n(demoted to Flash)"| CACHE["2-Tier SHA-256 Cache\n(L1 RAM + L2 Disk +\nSingle-Flight + Clause Stitch)"]
    CMP -->|"Tagged Beats\n(<=3 parallel)"| CB{"Global + Segment\nBreakers (429/503)"}
    CB -->|Closed| PRO["Pro Path\n(/stream -> REST)"]
    CB -->|"Open / Err"| FLASH_FB["Flash Fallback"]
    PRO --> CACHE
    FLASH_FB --> CACHE

    CACHE -->|"miss"| TTS["Bulbul v4 Flash / Pro"]
    CACHE -->|"hit"| LIM["Off-Loop -1.0 dBTP Limiter\n(PCM16 / WAV Playback)"]
    CACHE -->|"hit"| DSP["Raw analyze_wav Sidecar +\n45ms Stitched Crossfade"]
    TTS --> LIM
    TTS --> DSP
    LIM --> OUT["/ws/turn ws_binary\n(SSE fallback)\n+ Adaptive Jitter Buffer"]
    DSP --> TEL["All-Turn Telemetry JSONL\n(PII-redacted) + .md"]
    OUT -.->|"WS cancel / POST cancel"| ORCH
```

## Sarvam Products Used (4 / 3 Leaderboard Cap)

| Product | Model ID | Role in VaniStream |
|---|---|---|
| **Bulbul (Beta + Prod)** | `bulbul:v4-pro` + `bulbul:v4-flash` | Hybrid dual-stream synthesis with `x-tts-warnings` capture & graceful fallback |
| **Sarvam Prism** | `sarvam-prism` | Calibrated `noul` / `choice` / `score` router deciding whether a turn needs Pro acting |
| **Sarvam 105B** | `sarvam-105b-conversations` | Low-latency two-beat composer (clean Flash opener + tagged Pro expressive beat) |
| **Saaras v4** | `saaras:v4` | Live voice input transcription in `codemix` mode |

---

## Quick Start

**Prerequisite:** Python **3.11+** (`Dockerfile` uses `python:3.12-slim`).

```bash
git clone https://github.com/esihsi/vanistream.git
cd vanistream
python3 -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

### 1. Run in Demo Mode (no API key required)
```bash
uvicorn vanistream.server:app --reload   # keep --workers 1 (in-process L1 cache & cancel bus)
```
Open `http://localhost:8000` (check `http://localhost:8000/api/health` → `"mode": "mock"`):
- **Chat tab:** pick any of 11 languages, type or hit **🎙 Speak**, click **Stop** mid-reply to cancel playback + upstream stream, or click **New Chat** to reset session memory.
- **Developer tab:** inspect the live **Gantt latency waterfall**, `ws_binary` / TTFA logs, **Refresh**, **Copy**, **Export .md**, and **Export .json**.
- **Circuit-breaker test (CLI):** run `curl -X POST http://localhost:8000/api/simulate/429` to trip the Pro breaker and watch turns degrade cleanly to Flash.

### 2. Run the Hour-1 Live Smoke Test (requires `SARVAM_API_KEY`)
Before committing to your speaker pairs, verify `/stream` availability, real TTFA, `x-tts-warnings`, and the **Flash → Pro voice-identity seam** (reads `SARVAM_API_KEY` from `.env` or your shell environment):
```bash
export SARVAM_API_KEY="your_indus_key"   # optional if already set in .env
python scripts/smoke_test.py --speaker aparna_hi_customer --language hi-IN
```
Listen to `outputs/smoke/ab_flash_to_pro_seam.wav` to verify whether Flash and Pro sound like the same speaker.

### 3. Launch Live Mode & Export Beta Feedback
Add `SARVAM_API_KEY` to `.env` (never commit `.env`!), restart `uvicorn vanistream.server:app --reload`, run your test turns, then export a reproducible report for Sarvam's feedback form:
```bash
python scripts/export_feedback.py --out outputs/beta_feedback_report.md
```

---

## Production Hardening Built In

1. **Deterministic-First Indic Compiler (`vanistream/compiler.py`)** — Fixes `enable_preprocessing` being a no-op on Pro: expands dates (`3/11` → `3 November`), INR amounts (`₹1,250` → `1250 rupees`), swaps cached Indian place names into native script (`Varanasi` → `वाराणसी`), splits on Indic danda (`।`) under 480 chars, and validates `codec` + `sample_rate` (rejects invalid `opus` rates like `22050 Hz`).
2. **2-Tier Content-Addressable Audio Cache (`vanistream/cache.py`)** — Fixes `enable_cached_responses` being a no-op on Pro using SHA-256 keys over `(model, speaker, language_code, text, backend, codec, sample_rate, dict_id, version)` with L1 RAM LRU + L2 disk storage, single-flight dedup, acoustic sidecar caching, and Flash clause stitching.
3. **Windowed + Keyed 429/503 Circuit Breakers (`vanistream/circuit_breaker.py`)** — Rolling-window breakers with exponential backoff + jitter guarding STT, LLM, global Pro, and per-`(model, lang)` segments.
4. **Header-Level Observability & Barge-In (`vanistream/sarvam_client.py`)** — Uses `httpx.AsyncClient` directly to record exact byte-level TTFA, `x-tts-warnings`, and `request_id`, and aborts upstream HTTP streams immediately via in-band WS `{"type": "cancel"}` or `POST /api/cancel/{turn_id}`.
5. **Zero-LLM DSP Sanity Checks (`vanistream/dsp.py`)** — Pure `numpy` + stdlib `wave` checks duration-to-character ratios, RMS dBFS, clipping, and trailing silence in milliseconds, plus RMS-matched 45ms equal-power crossfading.

## Verified Beta Field Findings (37 Findings · 10 Indian Languages · 550+ Live Calls)

Measured live across Dec 25–29, 2026 via `scripts/eval_suite.py`, `scripts/llm_eval.py`, `scripts/nobroker_conversation.py`, `scripts/multilang_probe.py`, `scripts/smoke_test.py`, the web studio, and the live Railway production deployment (`vanistream-production.up.railway.app`). Full reproducible `request_id`s, `x-tts-warnings`, and audio profiles live in [`docs/BETA_FEEDBACK_NOTES.md`](docs/BETA_FEEDBACK_NOTES.md).

### 1 · Unbiased Alternating Streaming Latency (`n=6` per model per voice, warmed sockets)

| Speaker | Model | Header p50/p95 | PCM TTFA p50/p95 | Total p50 | RTF p50 | Jitter p95/max | Runway p50/min |
|---|---|---:|---:|---:|---:|---:|---:|
| `aparna_hi_customer` | `bulbul:v4-flash` | 58.6 / 81.65 ms | 126.75 / 150.57 ms | 482.9 ms | 0.11 | 132.84 / 244.4 ms | +4244 / +3858 ms |
| `aparna_hi_customer` | `bulbul:v4-pro` | 79.7 / 98.22 ms | 127.55 / 140.35 ms | 692.75 ms | 0.10 | 202.49 / 262.4 ms | — |
| `mukul_hi_suspense` | `bulbul:v4-flash` | 98.65 / 143.88 ms | 145.45 / 196.8 ms | 582.5 ms | 0.12 | 144.98 / 292.2 ms | +4563 / +4282 ms |
| `mukul_hi_suspense` | `bulbul:v4-pro` | 77.05 / 127.32 ms | 137.35 / 177.0 ms | 729.2 ms | 0.10 | 168.49 / 292.4 ms | — |

> **Honest takeaway:** On warm healthy sockets, `bulbul:v4-pro` `/stream` matches Flash PCM TTFA (`127–137 ms`, `RTF 0.10`). VaniStream's biggest steady-state wins are **resilience (`429`/timeout fallback + hiding rare `1.49s` Pro tail spikes like `20261227_0bfc6772-269d-4b28-80ea-0249e4a4f7fd` behind `+2688 ms` Flash runway), Prism cost routing, `-1.0 dBTP` loudness/clipping safety, and malformed-tag sanitization**. The `244–292 ms` max chunk arrival gaps prove why live clients need a **`250–350 ms` jitter buffer**.

### 2 · Adversarial Tag Sanitization A/B (`flatten_conflicting_emotions()`)

Cross-closed 3–4 emotion tags bypass `x-tts-warnings` and collapse cadence severely (`1.89–4.26 ch/s`). Sanitizing to 1 dominant emotion fixed every run with **`0` warnings and `0` clipped samples**:

| Case | Speaker | Raw (dur / clip / warn) | Sanitized (dur / clip / warn) | Speedup |
|---|---|---:|---:|---:|
| `f8_cross_closed_3way` | `aparna_hi_customer` | 13.83s / 0 / w=1 | **8.88s / 0 / w=0** | **−36%** |
| `f8_cross_closed_3way` | `mukul_hi_suspense` | 9.03s / 0 / w=1 | **6.56s / 0 / w=0** | **−27%** |
| `f9_cross_closed_4way` | `aparna_hi_customer` | 11.27s / 0 / w=0 | **3.60s / 0 / w=0** | **3.13×** |
| `f9_cross_closed_4way` | `aparna_hi_customer` (re-run) | 10.07s / 0 / w=0 | **3.20s / 0 / w=0** | **3.15×** |
| `f9_cross_closed_4way` | `mukul_hi_suspense` | 9.03s / **1** / w=0 | **3.60s / 0 / w=0** | **2.51×** |

### 3 · Summary of All 37 Verified Findings

| # | Finding | Evidence | How VaniStream Handles It |
|---|---|---|---|
| **1, 12, 18, 21, 26, 28, 30–33, 35, 37** | **Silent `0.0 dBFS` clipping (`warn=[]`)** | Hits `<angry>`, `<happy>`, `<whisper>` (`1060448fc5`), neutral Pro, Gujarati Pro, `en-IN`/`hi-IN`/Bengali Flash & mixed `en/bn` `17.84s` Flash (`clip=3`); `28/180` (`15.6%`) on Railway + `clip=7`/`clip=2` on `ws_binary` | Zero-LLM DSP detector + `-1.0 dBTP` live PCM & Web Audio soft limiter (`CLIENT -1dBTP`) |
| **2** | **Emotion stacking dampens `<angry>`** | Stacked `<whisper>+[SIGH]+<angry>` sounded flat; isolated `<angry>` hit hard | `split_emotion_beats()` isolates each emotion into parallel Pro `/stream` calls |
| **3** | **Flash → Pro loudness cliff** | Same-speaker `hi-IN` seam showed `+3.8` to `+4.7 dB` (`+4.31 dB` Dec 27 neutral drop); 10-lang non-whisper median `+0.85 dB` | Locked per-segment gain (`30 ms` ramp) + tag-aware `EMOTION_TARGET_DBFS` + gentler compression |
| **4, 13, 21, 30–33** | **`44B` WAV header, tail spikes & `keepalive_expiry=5s`** | Header leads PCM by `~47–68 ms`; Flash tails up to `2018 ms` + Pro `1486 ms` spike; `keepalive=60s` + `pack_beats()` + tagless Flash demotion cut fan-out (was up to 17 calls/turn) | `first_byte_ms` vs `pcm_ttfa_ms`, **`httpx.Limits(keepalive_expiry=60.0)`**, `pack_beats()`, untagged Pro demotion |
| **5** | **Missing speaker `gender` metadata** | Female voice emitted masculine Hindi verbs until prompted (`0/116+` slips after fix) | `infer_speaker_gender()` injects Indic grammatical gender rule into 105B |
| **6–7** | **Nested/repeated tags & precedence** | Cleanly warns & confirms **innermost/last wins** (`<whisper><fear>`→`<fear>`, `...<shout>`→`<shout>`) | `_balance_tags()` deduplicates repeated open/close tags emitted by 105B |
| **8–9** | **Cross-closed tags collapse cadence silently** | `9.59–13.83s` (`1.89–4.26 ch/s`) with incomplete or zero `x-tts-warnings` | `flatten_conflicting_emotions()` + tag-stripped `chars_per_sec` (`< 5.5` flag) |
| **10, 14** | **Prism `noul` miss vs keyword `angry` FPs** | `0/5` support moods escalated via `noul`, while meta-`"गुस्सा"` & past-tense stories scored `angry=2.0+` | `should_route_to_pro()` rescues genuine mood + `resolve_assistant_tone()` never mirrors user anger |
| **11** | **`[SIGH]` + `<whisper>` RMS swing** | Ear-checked: stayed whispered, yet RMS jumped `+10.5 dB` (`-28.8 → -18.3 dB`) | Documents why whole-clip RMS alone cannot classify `<whisper>` with `[SIGH]` |
| **15, 22** | **`saaras:v4` 30s limit & Chhath Puja `सूप`→`"soup"`** | `HTTP 400` >30s; 4/10 stories hit 28s auto-stop; `"सूप"` transcribed as `"soup"` (`"वह स्वादिष्ट soup"`) | `28s` UI mic countdown auto-stop (saved 7+ live turns cleanly) + 50-turn bounded `history` |
| **16–17, 23, 25, 32–33** | **Empty `105B` JSON turns & retry recovery** | Previously `12–33%` empty; after `802c3f0` JSON → plain-text retry/recovery: **`0 / 180` fallbacks (`0%`)** on live Railway | 3-step JSON → plain-text retry + `llm_attempts` telemetry + localized 10-language fallbacks + session-only memory rule |
| **19, 24–25, 27–31, 34** | **4-script chimera, mid-chat Hindi stickiness, multi-lang & Urdu** | `105B` mixed 4 scripts, put Devanagari under `English:`, and stayed stuck in Hindi when users switched `language_code` midway | `detect_language_from_text()`, clause-aware `extract_target_languages()`, zero Devanagari priming outside `hi-IN`, recency lock & **history-free script-mismatch retry** |
| **35** | **Cross-lingual numeral hallucination & self-contradiction** | Across 6 live turns (`hist=2→12`), `105B` invented `"एक्सी पंचाश"` & `"এশি পঁয়তাল্লিশ"` for Bengali `85` (**`পঁচাশি`**), contradicted its own opener, and rejected the user's correct fix (`80f3f2c72d`) | Documented with exact `request_id`s & `pack_beats()` 2-call/turn logs (`510–591 ms` p50, `1 ms` cache hit) for Sarvam post-training feedback |
| **36** | **`llm_eval.py` sweep: Hindi-echo collapse, fake correction & wrapper leak** | `40/40` single-turn JSON A/B clean, `2/2` turn-isolation pure, **`5/5` lang switches post-fix (`0` wrapper leaks)**; `bn_85_native` **`3/3`** vs cross-lingual `hi→bn/mr/gu` **`0/5`** (`mr_49`/`gu_89`/`bn_69`/`bn_79`), sycophantic `"पंचाश"` (=50), pin-vs-inline conflict & `att=3` `'opener':`/`'beat2':` leak | Fixed `_extract_labeled_two_beat()` wrapper stripping, `_extract_inline_reply_language()` history-preserving override & tightened native-script `llm_eval.py` scorers |
| **37** | **Live `ws_binary` wins, split `en/hi` reply, gender bleed & `clip=7`** | `8/8` on `ws_binary`: warm TTFA **`475–564 ms`**, **`279 ms`** cache hit, cold parallel `105B` saved `~480 ms`; `ca6d2cf980` emitted English opener + Hindi `beat2`, `f3c2fcf083` bled persona gender onto user, `8667eccd02` contradicted South/Central Asia, `f736afe7f6` hit **`clip=7`** (`warn=[]`) | Fixed late-arrival jitter buffer (`web/index.html`), sticky inline `#langSelect` switch, history-preserving inline-switch retry & self-only gender rule |
| **20** | **10-Indian-language matrix (`30/30` OK)** | `hi, bn, ta, te, kn, ml, mr, gu, pa, od` — Pro `<whisper>` median **`137.1 ms`** vs Flash **`171.1 ms`**; `od-IN` (`−4.70 dB`) & `mr-IN` (`−6.83 dB`) whisper drop weaker than `kn-IN` (`−12.76 dB`) | `vanistream/languages.py` + `scripts/multilang_probe.py` + UI language dropdown (`or-IN → od-IN` alias) |

### 4 · Live 10-Language Probe (`20261226_135149`, `aparna_hi_customer`, `30/30` OK)
Run across all **10 Indian languages** (`hi-IN, bn-IN, ta-IN, te-IN, kn-IN, ml-IN, mr-IN, gu-IN, pa-IN, od-IN`) via `python scripts/multilang_probe.py --speaker aparna_hi_customer`:

- **0 errors / 0 warnings**, **2 silent `0.0 dBFS` clips** (`mr-IN` Flash `clip=4`, `hi-IN` Pro `<happy>+[LAUGH]` `clip=1`), **7/30 (23.3%) > −1.0 dBTP**.
- **PCM TTFA medians:** Flash neutral **`171.1 ms`** · Pro `<whisper>` **`137.1 ms`** (faster on 9/10 languages!) · Pro `<happy>+[LAUGH]` **`149.3 ms`**.
- **Cross-lingual `<whisper>` RMS drop (`flash − whisper`):** `kn-IN` `−12.76 dB`, `gu-IN` `−11.67 dB`, `ml-IN` `−10.30 dB`, `bn-IN`/`te-IN` `−9.90 dB`, `ta-IN` `−9.00 dB`, `pa-IN` `−8.92 dB`, `hi-IN` `−8.83 dB` · outliers **`mr-IN` `−6.83 dB`**, **`od-IN` `−4.70 dB`**.
- **`[LAUGH]` + INR digits:** `pro_happy_inr` median **`6.75 ch/s`** (dipped to `4.99 ch/s` on `bn-IN`).

### 5 · Live Voice Studio Snapshots (Dec 26–27, 2026)
- **84-turn benchmark + studio aggregate (`Dec 26, 08:43 UTC`):** `vanistream`: `76`, `raw_pro`: `4` · **Perceived TTFA p50/p95:** `604.3 / 953.5 ms` vs **Raw Pro:** `733.8 / 789.3 ms` · **Pro backend:** `254.1 / 330.3 ms` · `10` warnings, `13` anomalies.
- **35-turn continuous live Hindi / Bhojpuri / Gujarati voice session (`Dec 26, 10:34–10:54 UTC`, `aparna_hi_customer`):**
  - **29 uncached non-empty turns perceived TTFA p50/p95:** **`551 / 676 ms`** (`271–384 ms` on cache hits) · **Prism warm:** `96.3 / 155.7 ms` · **105B:** `235.8 / 378.8 ms` · **Saaras v4 STT (`33` calls):** `507 / 861 ms` (`0` errors; 3 turns auto-saved at 28s) · **Audio gaps:** **`0 ms` on 34/34 audio turns** · **0** gender slips, **0** hostile mood responses.
- **12-turn Hindi storytelling memory session (`Dec 27, 09:47–09:57 UTC`, `aparna_hi_customer`):**
  - **36 live TTS streams (`gaps=0ms` on 12/12 turns, `warn=[]` on 36/36):** Perceived TTFA **`669 / 789 ms`** · Flash TTFA `227 / 736 ms` (max `1612 ms`) · Pro TTFA **`253 / 278 ms`** (max `283 ms`) · `9/36` limited (`2` `<happy>` `0.0 dBFS` clips without `[LAUGH]`) · `4/10` STT calls auto-stopped at 28s · empty-LLM fallback fired cleanly on `e95b18d610`.
- **22-turn multilingual cultural session (`Dec 27, 10:08–10:18 UTC`, `hi → gu → bn → pa → mr`):**
  - **59 TTS streams (`gaps=0ms` on 22/22 turns, `warn=[]` on 59/59):** Perceived TTFA (19 non-fallback) **`611 / 729 ms`** · Prism `81.3 / 158.5 ms` · 105B `329 / 403 ms` · Saaras v4 STT (`24` calls) `388 / 796 ms` · `11/54` uncached limited (`4` silent `0.0 dBFS` clips) · `3` empty-LLM fallbacks (2 cached at `1 ms`!).
- **12-turn multilingual gauntlet + translation probe (`Dec 27, 10:21–10:36 UTC`, `hi → bn → en → Bhojpuri → Urdu → English-translate`):**
  - **43 TTS streams (`gaps=0ms` on 12/12, `warn=[]`):** First 7 turns hit `0/19` hard clips (`564 / 625 ms`) + clean Urdu (`11.52s`); next 4 exposed **`0/4` English-translation compliance** under Bengali history; `647d52a5f1` (`hist=0`, `0/7` clips, `17.36s` in `1.8s`) exposed Devanagari system-prompt priming causing fake translation.
- **338-turn live Railway production telemetry (`Dec 29`, `20` unique users, `breaker: closed` × 4):**
  - **Perceived TTFA p50/p95:** **`674.5 / 1034.6 ms`** · **Pro backend p50/p95:** **`207.1 / 471.3 ms`** · **`degraded_fallbacks: 0`** · **`warnings_logged: 0`** · **`0` trips across all 4 breakers** (global, `bulbul:v4-pro:en-IN`, `bulbul:v4-pro:hi-IN`, `llm`, `stt`) · **`49 / 338` (`14.5%`)** silent `peak_clipping` anomalies (`warn=[]`) · **`llm_retry_turns: 2`** · live Pro tail masking (`2b02b0a15c`: `475.2 ms` Pro → `499.5 ms` perceived, `+3226.1 ms` runway; `c4e94e2bde`: `471.3 ms` `bn-IN`, `+5747.6 ms`).
  - **Fixes shipped from telemetry (`8707d0b`):** early untagged `flash_opener` streaming when `105B` beats a slow Prism spike (`abab3ba152` `786 ms`, `f3c2fcf083` `805 ms`, `c01bac6bda` `503 ms`), promoting Sentence 1 to Pro when it holds the sole acted tag (`f211f88e21`), reporting `rec.tags_used` only for tags actually sent to Pro, and `count_miss=False` on secondary cache lookups so `hit_rate` isn't 3× deflated.
- **180-turn live Railway production telemetry (`Dec 28`, `10` unique users, `hi-IN`, `en-IN`, `bn-IN`, `ml-IN`):**
  - **Perceived TTFA p50/p95:** **`669.8 / 991.7 ms`** · **Pro backend p50/p95:** **`206.3 / 450.4 ms`** · **`breaker: closed` (`0` trips)** · **`degraded_fallbacks: 0`** · **100% Pro runway positive (`+2481` to `+5350 ms`)**.
  - **Optimizations shipped from telemetry:** `pack_beats()` in `vanistream/compiler.py` eliminates 3–17× per-sentence TTS fan-out (cutting cache churn from `557` lookups / `75` evictions), and `vanistream/orchestrator.py` demotes untagged continuation beats (`7/10` Pro-routed turns had `tags_used=[]`) to packed `flash_continuation`.
  - **Also logged (`warn=[]`):** `28/180` (`15.6%`) `peak_clipping` anomalies (including `en-IN` Flash), `1883 ms` Flash TTFA spike (`aab61c7df8`), `1631 ms` 105B spike (`378d018d7c`), and `644.5 ms` Prism spike (`2a9bd00386`).
- **55-turn live Railway production telemetry (`Dec 27`, `hi-IN`, `bn-IN`, `od-IN`, `pa-IN`, `126` `request_id`s):**
  - **Before → after region speedup:** Perceived TTFA **`1082.2 / 1708.1 ms` → `662.7 / 887.6 ms`** (−39% / −48%), Pro backend **`583.1 / 658.1 ms` → `302.4 / 391.5 ms`** (−48% / −41%), **`25/25` Pro turns** stayed positive-runway (`+1175–8295 ms`), **`breaker: closed` (`0` trips)**, **100% PII-redacted**. Caught `6` empty `105B` completions (incl. 3× `bn-IN` streak), `3` silent `peak_clipping` anomalies (incl. `hi-IN` `<whisper>` & 4th straight `bn-IN` Flash), `2` Flash spikes (`1115.8 ms` `pa-IN`, `1657.5 ms` `hi-IN`), and bimodal cold-TLS Prism (`+169–273 ms` → fixed via `keepalive_expiry=60.0`).
- **Saaras v4 closed-loop check:** **`0 / 49`** spoken tag leaks (`22` matrix clips + `27` NoBroker clips); Hinglish real-estate terms (`Koramangala`, `Indiranagar`, `2BHK`, `₹35,000`, `₹1.5 lakh`, `5/1`, `KYC`, `UPI`, `EMI`, `NOC`) nailed (`1150 sq.ft` read digit-by-digit).

## Production Deployment & Runbook

### One-command Docker deploy
```bash
cp .env.example .env
# Set SARVAM_API_KEY, VANISTREAM_API_TOKEN, and VANISTREAM_REDACT_PII_TELEMETRY=true
docker compose up --build -d
```
The container runs as a non-root user, mounts `/data/vanistream_cache` persistently, enforces healthchecks against `/api/health`, and cancels in-flight upstream HTTP streams on `SIGTERM`.

### Production guardrails (all configurable via `.env`)

| Control | Default | Purpose |
|---|---|---|
| `VANISTREAM_API_TOKEN` | _(unset)_ | Optional constant-time Bearer auth for `/api/*`, `/ws/turn`, & `/metrics` routes |
| `VANISTREAM_SESSION_SECRET` | _(unset)_ | HMAC-SHA256 secret for signed `vs_uid` identity cookies |
| `VANISTREAM_RATE_LIMIT_RPM` | `60` | Per-user/IP O(1) LRU sliding-window limit on `/ws/turn`, `/api/synthesize/stream`, and `/api/transcribe` |
| `VANISTREAM_TRUST_PROXY` | `false` | Trust `X-Forwarded-For` / `X-Forwarded-Proto` behind Railway/Nginx/Cloudflare |
| `VANISTREAM_MAX_UPLOAD_BYTES` | `10485760` (10 MB) | Caps audio uploads (`HTTP 413`) to prevent memory exhaustion |
| `VANISTREAM_MAX_PARALLEL_PRO` | `3` | Per-turn concurrency semaphore preventing `429` storms on multi-emotion scripts |
| `VANISTREAM_CACHE_MEM_MAX_ENTRIES` / `BYTES` | `64` / `16 MB` | Hot L1 RAM LRU tier in front of L2 disk cache |
| `VANISTREAM_CACHE_MAX_ENTRIES` / `BYTES` | `500` / `256 MB` | Bounded LRU disk eviction so cache never fills the volume |
| `VANISTREAM_TELEMETRY_MAX_MEMORY` | `2000` | Bounded in-memory telemetry window while keeping JSONL append log |
| `VANISTREAM_REDACT_PII_TELEMETRY` | `false` | SHA-256 redacts `user_text` before persisting telemetry |
| `VANISTREAM_PREWARM_PHRASES` | `false` | Opt-in startup pre-warming for localized Flash fallback/ack phrases |
| `VANISTREAM_CORS_ORIGINS` | _(empty)_ | Comma-separated allowlist for cross-origin browser clients |

### Observability & Incident Playbook

| Endpoint | Role |
|---|---|
| `GET /api/health` | Liveness probe (version, mode, active turns, limits, cache & all 4 breaker states) |
| `GET /api/ready` | Readiness probe (`200` when writable/configured; flags `degraded: true` when Pro breaker opens) |
| `GET /metrics` | Prometheus text metrics (`vanistream_turns_total`, `vanistream_perceived_ttfa_ms`, `vanistream_breaker_state`, `vanistream_cache_*`, `vanistream_warnings_total`, `vanistream_anomalies_total`) |
| `GET /api/feedback.md` | One-click Markdown beta report with reproducible `request_id`s & anomalies |
| `GET /api/bug-report.json` | Machine-readable bug bundle exported by the Developer tab |

* **If `vanistream_breaker_state == 2` (open):** Traffic automatically degrades to `bulbul:v4-flash` so users never hear dead air; check upstream `429`/`503` quota and `Retry-After` headers.
* **If `vanistream_anomalies_total` spikes:** Run `python scripts/export_feedback.py` and inspect `peak_clipping` / `too_fast_possible_word_drop` rows with their `request_id`s.
* **Reverse proxy note (Nginx/Cloudflare):** Disable response buffering for SSE (`/api/synthesize/stream` already sends `X-Accel-Buffering: no`) and allow WebSocket upgrades for `/ws/turn`.
* **Tag-aware loudness curve:** `match_rms_and_crossfade()` preserves acting contrast (`whisper=-22 dBFS`, `sad=-19.5 dBFS`, `neutral=-17 dBFS`, `angry=-15.5 dBFS`, `shout=-15 dBFS`) instead of boosting whispers up to neutral speech loudness.

## Running Tests & Live Evaluation Suite

```bash
# Offline unit + integration tests (104 tests, no API key needed)
pytest -v

# Full Sarvam-engineer-grade evaluation suite (dry-run / quick / standard / full)
python scripts/eval_suite.py --dry-run --mode quick
python scripts/eval_suite.py --mode quick --speakers aparna_hi_customer
python scripts/eval_suite.py --mode standard --speakers aparna_hi_customer --save-audio
python scripts/eval_suite.py --mode full --speakers aparna_hi_customer,mukul_hi_suspense --languages hi-IN

# 10-Indian-language cross-lingual matrix probe
python scripts/multilang_probe.py --dry-run
python scripts/multilang_probe.py --speaker aparna_hi_customer

# Multi-mood 8-turn NoBroker conversation runner (full logs, JSONL traces, stitched WAVs)
python scripts/nobroker_conversation.py --dry-run --mode quick
python scripts/nobroker_conversation.py --speakers aparna_hi_customer --verify-stt

# 105B multi-turn, JSON-mode A/B, language-switch, Indic numeral & correction evals
python scripts/llm_eval.py --dry-run
python scripts/llm_eval.py --languages hi-IN,bn-IN,en-IN,ta-IN --trials 2
```

`scripts/eval_suite.py` runs 5 suites (alternating warm latency/jitter, acoustic & silent-clipping matrix, raw vs sanitized adversarial tag A/B, optional closed-loop `saaras:v4` verbatim tag-leak check, and runtime E2E invariants) and writes `results.json` + paste-ready `report.md` under `outputs/eval_suite/<timestamp>/`. `scripts/llm_eval.py` covers Findings 24–36 (JSON-mode vs plain-text A/B, mid-chat Hindi stickiness, cross-lingual Indic numerals, user-correction acceptance, current-turn-only isolation, multi-language script purity, and pseudo-dict wrapper leaks) under `outputs/llm_eval/<timestamp>/`.

## Repo Structure

```text
vanistream/
├── vanistream/
│   ├── config.py           # Environment-driven configuration
│   ├── languages.py        # 10 Indic languages + en-IN specs, script detection & fallbacks
│   ├── compiler.py         # Deterministic Indic pre-TTS normalizer, pack_beats() & tag linter
│   ├── cache.py            # 2-tier L1 RAM + L2 disk SHA-256 cache & acoustic sidecar
│   ├── circuit_breaker.py  # Windowed + keyed 429/503 circuit breakers (backoff + jitter)
│   ├── dsp.py              # Zero-LLM DSP checks, -1.0 dBTP limiter & 45ms crossfade stitcher
│   ├── security.py         # Bearer auth, HMAC cookies, O(1) LRU rate limiter
│   ├── telemetry.py        # PII-redacted JSONL metrics + Markdown feedback exporter
│   ├── sarvam_client.py    # Async Sarvam client (4 APIs) + Mock simulator
│   ├── orchestrator.py     # Parallel Prism+105B runtime, Flash runway & CancellationBus
│   └── server.py           # FastAPI WebSocket (/ws/turn ws_binary) + SSE server
├── scripts/
│   ├── eval_suite.py       # 5-suite live & dry-run eval harness + report
│   ├── llm_eval.py         # 105B multi-turn, JSON A/B, lang-switch & numeral evals
│   ├── multilang_probe.py  # 10-Indian-language Bulbul v4 probe
│   ├── nobroker_conversation.py # Multi-mood NoBroker call runner + full beta logs
│   ├── smoke_test.py       # Hour-1 /stream + TTFA + seam verifier
│   ├── emotion_probe.py    # Emotion isolation vs stacking probe
│   ├── diagnose_loudness.py # Windowed RMS drift profiler
│   └── export_feedback.py  # CLI beta feedback Markdown generator
├── web/index.html          # Minimal Chat + Developer waterfall studio UI
└── tests/                  # 104 offline unit + async integration tests
```

## License

MIT
