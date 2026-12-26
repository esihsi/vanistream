# VaniStream

**Real-time Flash-to-Pro hybrid expressive TTS streaming runtime for Sarvam AI (`bulbul:v4-pro` beta, `bulbul:v4-flash`, `sarvam-prism`, `sarvam-105b-conversations`, and `saaras:v4`).**

Built for the **Sarvam Year-End Hackathon — Beta Testers Track**.

> **The problem:** `bulbul:v4-pro` delivers dramatic Indian-language acting (`<whisper>`, `[LAUGH]`, `[SIGH]`, `<angry>`, `<fear>`), but ships with real production constraints: higher latency (`timeout=90`), 500-char chunk limits, `enable_preprocessing` and `enable_cached_responses` as no-ops, `opus` sample-rate restrictions, and occasional unstable tags.
>
> **The VaniStream trick:** Instead of hiding a 6-second Pro wait behind a useless 1-second filler word, VaniStream uses **Sentence 1 on `bulbul:v4-flash`** (~3–5 seconds of real content) as a natural **audio runway** while **`bulbul:v4-pro` streams/prefetches Sentence 2+** in parallel — routed per-turn by **`sarvam-prism`**, guarded by a **429/503 circuit breaker**, backed by a **content-addressable cache**, and instrumented with **zero-LLM DSP sanity checks + `x-tts-warnings` telemetry**.

---

## Architecture

```mermaid
flowchart LR
    U["User Voice / Text"] --> STT["Saaras v4\n(codemix STT)"]
    STT --> P["Sarvam Prism\n(~45ms Routing)"]
    P -->|"P(acting) < 0.55"| F_ONLY["Bulbul v4 Flash\n(Fast Turn)"]
    P -->|"P(acting) >= 0.55"| LLM["Sarvam 105B\n(2-Beat Composer)"]
    LLM --> CMP["Indic Pre-TTS Compiler\n(Dates, INR, Entities, <=480ch)"]
    CMP -->|"Beat 1 (no tags)"| CACHE["Content-Addressable\nSHA-256 Audio Cache"]
    CACHE --> FLASH["Bulbul v4 Flash\n(Immediate Runway)"]
    CMP -->|"Beat 2+ (tagged)"| CB{"429/503\nCircuit Breaker"}
    CB -->|Closed| PRO["Bulbul v4 Pro\n(/stream -> REST fallback)"]
    CB -->|Open| FLASH_FB["Flash Fallback\n(Zero Dead Air)"]
    FLASH --> DSP["DSP Sanity + RMS\n45ms Crossfade"]
    PRO --> DSP
    DSP --> OUT["Web Audio Playback\n+ Barge-In Cancel"]
    PRO --> TEL["Telemetry JSONL\n+ Beta Feedback .md"]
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

```bash
git clone https://github.com/esihsi/vanistream.git
cd vanistream
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 1. Run in Demo Mode (no API key required)
```bash
uvicorn vanistream.server:app --reload
```
Open `http://localhost:8000` — test **VaniStream (Hybrid)** vs **Raw Pro (Baseline)**, trigger **Simulate 429** to watch the circuit breaker degrade Pro → Flash mid-turn, hit **Barge-In / Cancel**, and preview the exported **Beta Feedback Report**.

### 2. Run the Hour-1 Live Smoke Test (requires `SARVAM_API_KEY`)
Before committing to your speaker pairs, verify `/stream` availability, real TTFA, `x-tts-warnings`, and the **Flash → Pro voice-identity seam**:
```bash
export SARVAM_API_KEY="your_indus_key"
python scripts/smoke_test.py --speaker aparna_hi_customer --language hi-IN
```
Listen to `outputs/smoke/ab_flash_to_pro_seam.wav` to verify whether Flash and Pro sound like the same speaker.

### 3. Launch Live Mode & Export Beta Feedback
Add `SARVAM_API_KEY=...` to `.env` (never commit `.env`!), restart `uvicorn vanistream.server:app --reload`, run your test turns, then export a reproducible report for Sarvam's feedback form:
```bash
python scripts/export_feedback.py --out outputs/beta_feedback_report.md
```

---

## Production Hardening Built In

1. **Deterministic-First Indic Compiler (`vanistream/compiler.py`)** — Fixes `enable_preprocessing` being a no-op on Pro: expands dates (`3/11` → `3 November`), INR amounts (`₹1,250` → `1250 rupees`), swaps cached Indian place names into native script (`Varanasi` → `वाराणसी`), splits on Indic danda (`।`) under 480 chars, and validates `codec` + `sample_rate` (rejects invalid `opus` rates like `22050 Hz`).
2. **Content-Addressable Audio Cache (`vanistream/cache.py`)** — Fixes `enable_cached_responses` being a no-op on Pro using SHA-256 keys over `(model, speaker, language_code, text, pace, pitch, loudness, codec, sample_rate, dict_id)`.
3. **429/503 Circuit Breaker (`vanistream/circuit_breaker.py`)** — Honors `Retry-After` headers and degrades traffic from Pro to Flash automatically until cooldown expires.
4. **Header-Level Observability & Barge-In (`vanistream/sarvam_client.py`)** — Uses `httpx.AsyncClient` directly to record exact byte-level TTFA, `x-tts-warnings`, and `request_id`, and aborts upstream HTTP streams immediately on user interruption (`POST /api/cancel/{turn_id}`).
5. **Zero-LLM DSP Sanity Checks (`vanistream/dsp.py`)** — Pure `numpy` + stdlib `wave` checks duration-to-character ratios, RMS dBFS, clipping, and trailing silence in milliseconds, plus RMS-matched 45ms equal-power crossfading.

## Verified `bulbul:v4-pro` Beta Field Findings (`aparna_hi_customer`, `hi-IN`)

Measured live on Dec 25, 2026 via `scripts/smoke_test.py` and `scripts/emotion_probe.py`:

| Finding | Evidence | How VaniStream Handles It |
|---|---|---|
| **Same-speaker Flash → Pro seam** | Ear-checked across `ab_flash_to_pro_seam.wav` | Safe to open on `bulbul:v4-flash` and crossfade into `bulbul:v4-pro` |
| **44-byte WAV header flush skews naive TTFA** | `ch1=44B` at `79.1 ms` vs real PCM at `139.5 ms` (Pro) and `198.8 ms` vs `312.9 ms` (Flash) | Separates `first_byte_ms` from post-header `pcm_ttfa_ms` |
| **+3.8 to +4.7 dB loudness cliff (Flash vs Pro)** | Flash `-14.4 / -17.7 dBFS` vs Pro `-19.1 / -21.5 dBFS` (same speaker) | Automatic RMS gain matching + 45ms equal-power crossfade |
| **Silent `peak_clipping` with `warn=[]`** | Pro stream `clipped=6` (`crest=21.8 dB`, `req=20261225_f183bbd9-...`), isolated `<angry>` `clipped=1` | Zero-LLM DSP clipped-sample detector + `tanh` soft peak limiter |
| **Emotion stacking dampens `<angry>`** | Stacked `<whisper> + [SIGH] + <angry>` sounded flat; isolated `<angry>` hit hard | `split_emotion_beats()` isolates each emotion tag into its own parallel Pro `/stream` call |
| **Fast warm streaming on Pro** | `pcm_ttfa=110–252 ms`, `total=814.5 ms` for `8.66s` audio (~10.6× real-time) | Streams all isolated beats in parallel behind Flash Beat 1 (`+4180 ms` runway) |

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
| `VANISTREAM_API_TOKEN` | _(unset)_ | Optional constant-time Bearer auth for all `/api/*` & `/metrics` routes |
| `VANISTREAM_RATE_LIMIT_RPM` | `60` | Per-IP sliding-window limit on `/api/synthesize/stream` and `/api/transcribe` |
| `VANISTREAM_MAX_UPLOAD_BYTES` | `10485760` (10 MB) | Caps audio uploads (`HTTP 413`) to prevent memory exhaustion |
| `VANISTREAM_MAX_PARALLEL_PRO` | `3` | Per-turn concurrency semaphore preventing `429` storms on multi-emotion scripts |
| `VANISTREAM_CACHE_MAX_ENTRIES` / `BYTES` | `500` / `256 MB` | Bounded LRU disk eviction so cache never fills the volume |
| `VANISTREAM_TELEMETRY_MAX_MEMORY` | `2000` | Bounded in-memory telemetry window while keeping JSONL append log |
| `VANISTREAM_REDACT_PII_TELEMETRY` | `false` | SHA-256 redacts `user_text` before persisting telemetry |
| `VANISTREAM_CORS_ORIGINS` | _(empty)_ | Comma-separated allowlist for cross-origin browser clients |

### Observability & Incident Playbook

| Endpoint | Role |
|---|---|
| `GET /api/health` | Liveness probe (version, mode, active turns, limits, cache & breaker state) |
| `GET /api/ready` | Readiness probe (`200` when writable/configured; flags `degraded: true` when Pro breaker opens) |
| `GET /metrics` | Prometheus text metrics (`vanistream_turns_total`, `vanistream_perceived_ttfa_ms`, `vanistream_breaker_state`, `vanistream_cache_*`, `vanistream_warnings_total`, `vanistream_anomalies_total`) |
| `GET /api/feedback.md` | One-click Markdown beta report with reproducible `request_id`s & anomalies |

* **If `vanistream_breaker_state == 2` (open):** Traffic automatically degrades to `bulbul:v4-flash` so users never hear dead air; check upstream `429`/`503` quota and `Retry-After` headers.
* **If `vanistream_anomalies_total` spikes:** Run `python scripts/export_feedback.py` and inspect `peak_clipping` / `too_fast_possible_word_drop` rows with their `request_id`s.
* **Reverse proxy note (Nginx/Cloudflare):** Disable response buffering for SSE (`/api/synthesize/stream` already sends `X-Accel-Buffering: no`).
* **Tag-aware loudness curve:** `match_rms_and_crossfade()` preserves acting contrast (`whisper=-22 dBFS`, `sad=-19.5 dBFS`, `neutral=-17 dBFS`, `angry=-15.5 dBFS`, `shout=-15 dBFS`) instead of boosting whispers up to neutral speech loudness.

## Running Tests & Live Evaluation Suite

```bash
# Offline unit + integration tests (no API key needed)
pytest -v

# Full Sarvam-engineer-grade evaluation suite (dry-run / quick / standard / full)
python scripts/eval_suite.py --dry-run --mode quick
python scripts/eval_suite.py --mode quick --speakers aparna_hi_customer
python scripts/eval_suite.py --mode standard --speakers aparna_hi_customer --save-audio
python scripts/eval_suite.py --mode full --speakers aparna_hi_customer,mukul_hi_suspense --languages hi-IN
```

`scripts/eval_suite.py` runs 5 suites (alternating warm latency/jitter, acoustic & silent-clipping matrix, raw vs sanitized adversarial tag A/B, optional closed-loop `saaras:v4` verbatim tag-leak check, and runtime E2E invariants) and writes `results.json` + paste-ready `report.md` under `outputs/eval_suite/<timestamp>/`.

## Repo Structure

```text
vanistream/
├── vanistream/
│   ├── config.py           # Environment-driven configuration
│   ├── compiler.py         # Deterministic Indic pre-TTS normalizer & chunker
│   ├── cache.py            # SHA-256 content-addressable audio cache
│   ├── circuit_breaker.py  # 429/503 Retry-After circuit breaker
│   ├── dsp.py              # Acoustic sanity checks + RMS crossfade stitcher
│   ├── telemetry.py        # JSONL metrics + Markdown feedback exporter
│   ├── sarvam_client.py    # Async Sarvam client (4 APIs) + Mock simulator
│   ├── orchestrator.py     # Hybrid Flash->Pro runtime & barge-in registry
│   └── server.py           # FastAPI SSE server
├── scripts/
│   ├── eval_suite.py       # 5-suite live & dry-run eval harness + report
│   ├── nobroker_conversation.py # Multi-mood NoBroker call runner + full beta logs
│   ├── smoke_test.py       # Hour-1 /stream + TTFA + seam verifier
│   ├── emotion_probe.py    # Emotion isolation vs stacking probe
│   ├── diagnose_loudness.py # Windowed RMS drift profiler
│   └── export_feedback.py  # CLI beta feedback Markdown generator
├── web/index.html          # Single-file waterfall studio UI
└── tests/                  # Unit + async integration tests
```

## License

MIT
