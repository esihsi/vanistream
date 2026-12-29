# Sarvam `bulbul:v4-pro` Beta Feedback Log (VaniStream)

Running log of verified, reproducible findings collected during the Sarvam Year-End Hackathon (Dec 25–30, 2026) for submission to the official Product Feedback form. Every entry includes exact `request_id`s, audio metrics, and suggested API/model improvements.

> **Status:** Draft log — keep appending verified findings across more voices and languages before submitting the one-time feedback form on Day 4–5.

---

## Finding 1 — Silent peak clipping (`0.0 dBFS`) & ~9–10 dB RMS swing with `warn=[]`
- **Model / Voice / Lang:** `bulbul:v4-pro`, `aparna_hi_customer`, `hi-IN`, `wav` (`22050 Hz`)
- **Reproducible `request_id`s:**
  - `20261225_f183bbd9-84a1-435f-8ab6-0e1f862b1d10` (`/text-to-speech/stream`): `clipped=6`, `crest=21.8 dB`, `rms=-21.8 dBFS`, `dur=8.66s`, `warn=[]`
  - `20261225_957931fa-775a-4c77-ac4c-2d8467b526b4` (`/text-to-speech` REST): flagged `peak_clipping`, `rms=-19.1 dBFS`, `dur=8.74s`, `warn=[]`
  - `20261225_604266a4-481f-4e63-9295-d9f5e0620f23` (`/text-to-speech/stream`, isolated `<angry>`): `clipped=1`, `crest=17.1 dB`, `rms=-17.1 dBFS`, `warn=[]`
  - `20261225_fc557863-f738-4c7d-8d7b-563a7b1cafd0` (clean `<happy>` + `[LAUGH]`, Hinglish + `1250 rupees`): `peak_clipping`, `rms=-17.83 dBFS`, `dur=7.78s`, `8.23 ch/s`, `warn=[]` — **proves clipping is not limited to `<angry>` or malformed tags**
- **500 ms windowed profile (`20261225_f183bbd9-84a1-435f-8ab6-0e1f862b1d10`):**
  - `0.0s–5.0s` (`<whisper>`): `-23.2` to `-29.4 dBFS` RMS (peaks `-4.7` to `-12.2 dBFS`)
  - `5.0s–6.5s` (`[SIGH]` / pause): `-32.8` / `-41.0 dBFS`
  - `6.5s–8.0s` (`<angry>`): `-19.8 → -18.1 → -16.2 dBFS` RMS, **hits `0.0 dBFS` hard clipping** (`6` samples)
- **Impact:** Whisper → angry transitions jump ~9–10 dB in active speech straight into digital clipping, while `x-tts-warnings` remains empty (`[]`).
- **Compounding effect when whole-clip RMS-matched (`outputs/smoke/ab_flash_to_pro_seam.wav`):**
  - `0.0s–3.5s` (Flash opener): steady **`-16.2` to `-19.0 dBFS`**
  - `4.5s–6.5s` (Pro `<whisper>`): **`-22.5` to `-28.3 dBFS`**
  - `11.0s–12.0s` (Pro `<angry>`): **over-boosted to `-14.7` → `-12.8 dBFS` RMS** (`peak=-0.5 dBFS`, held below `0.0 dBFS` only by VaniStream's `0.95` soft limiter) — a **~10–15 dB** perceptual jump because quiet whisper dragged down the clip's average RMS.
- **Suggestion:** Add a `-1.0 dBTP` true-peak limiter prior to WAV encoding and emit a clipping / high-crest-factor warning in `x-tts-warnings`.
- **VaniStream workaround:** Split emotions into separate beats (`split_emotion_beats()`), apply tag-aware target dBFS (`EMOTION_TARGET_DBFS`) instead of whole-clip RMS matching, run windowed downward compression (`level_wav_dynamics()`), and enforce `-1.0 dBTP` soft peak limiting + browser `DynamicsCompressorNode`.
- **Verified before/after on `pro_s2_stream.wav` → `pro_s2_fixed.wav`:**
  - `<whisper>` (`0.0s–5.0s`) & pauses (`5.0s`, `6.0s`): **0.0 dB change** (untouched, natural silence)
  - `6.5s`: RMS `-19.8 → -21.7 dBFS` | peak `-2.8 → -4.7 dBFS`
  - `7.0s`: RMS `-18.1 → -19.6 dBFS` | peak `-0.7 → -2.2 dBFS`
  - `7.5s`: RMS `-16.2 → -18.9 dBFS` (**`-2.7 dB`**) | peak **`0.0 → -3.2 dBFS`** (hard clipping eliminated)
  - `8.0s`: RMS `-17.9 → -19.1 dBFS` | peak `-3.0 → -6.5 dBFS`
  - Overall drift: `+1.3 dB` → **`+0.5 dB`** (`-26.0` vs `-25.5 dBFS`)

---

## Finding 2 — Emotion stacking dampens `<angry>` inside a single call
- **Model / Voice / Lang:** `bulbul:v4-pro`, `aparna_hi_customer`, `hi-IN`, `/text-to-speech/stream`
- **Probe comparison (`scripts/emotion_probe.py`):**
  - `01_neutral` (`req=20261225_4739af19-537f-4176-94eb-8788ed3e6fde`): `dur=3.12s`, `rms=-17.1 dBFS`, `crest=16.0 dB`, `clipped=0`, `pcm_ttfa=252.3 ms`, `warn=[]`
  - `02_angry_isolated` (`req=20261225_604266a4-481f-4e63-9295-d9f5e0620f23`): `dur=3.76s`, `rms=-17.1 dBFS`, `crest=17.1 dB`, `clipped=1`, `pcm_ttfa=153.1 ms`, `warn=[]` — **ear test: hits hard**
  - `03_shout_isolated` (`req=20261225_c3047d63-2fa5-4136-a043-b46036231b88`): `dur=3.92s`, `rms=-16.9 dBFS`, `crest=15.4 dB`, `clipped=0`, `pcm_ttfa=148.4 ms`, `warn=[]`
  - `04_stacked_whisper_angry` (`req=20261225_12cf82d8-13d7-4e19-81df-a63110ce2105`): `dur=5.38s`, `rms=-18.4 dBFS`, `crest=18.4 dB`, `clipped=0`, `pcm_ttfa=110.3 ms`, `warn=[]` — **ear test: could not feel anger**
- **Suggestion:** Document 1 dominant emotion tag per request as a best practice, or reset prosody conditioning at `</emotion>` span boundaries server-side.
- **VaniStream workaround:** `split_emotion_beats()` automatically splits multi-emotion scripts into separate single-emotion parallel Pro `/stream` calls.

---

## Finding 3 — `+3.8` to `+4.7 dB` baseline loudness gap (Flash vs. Pro, same speaker)
- **Voice / Lang:** `aparna_hi_customer`, `hi-IN`
- **Measurements:**
  - Run 1: Flash REST `-14.4 dBFS` (`req=20261225_066c8675-8bac-408b-b0f9-76d1d78272ad`) vs Pro REST `-19.1 dBFS` (`req=20261225_957931fa-775a-4c77-ac4c-2d8467b526b4`) → **`+4.7 dB`**
  - Run 2: Flash Stream `-17.7 dBFS` (`req=20261225_3e8565fb-d76f-4cdf-9a1d-40cb45165a16`) vs Pro REST `-21.5 dBFS` (`req=20261225_d7ed24d7-9bd6-4188-a6b7-9cf2340af8c0`) / Pro Stream `-21.8 dBFS` (`req=20261225_f183bbd9-84a1-435f-8ab6-0e1f862b1d10`) → **`+3.8 to +4.1 dB`**
- **Positive note:** Voice identity matched seamlessly by ear across `bulbul:v4-flash` → `bulbul:v4-pro` on `aparna_hi_customer`.
- **Suggestion:** Align baseline RMS loudness targets between Flash and Pro for shared personas.

---

## Finding 4 — Chunk 1 (`44B`) WAV header flush skews naive streaming TTFA
- **Evidence:**
  - Flash `/stream` (`req=20261225_3e8565fb-d76f-4cdf-9a1d-40cb45165a16`): `first_byte=198.8 ms` (`ch1=44B`) vs **real PCM `pcm_ttfa=312.9 ms`** (`total=677.3 ms`, `4.32s` audio)
  - Pro `/stream` (`req=20261225_f183bbd9-84a1-435f-8ab6-0e1f862b1d10`): `first_byte=79.1 ms` (`ch1=44B`) vs **real PCM `pcm_ttfa=139.5 ms`** (`total=814.5 ms`, `8.66s` audio)
- **Note on cold vs. warm:** Flash ran first on a cold TLS socket while Pro ran second on a warm connection; alternating-order benchmark still pending.
- **Suggestion:** Call this out in streaming docs so developers measure post-header PCM latency (or recommend headerless `linear16` for TTFA instrumentation).

---

## Finding 5 — Voice API/docs should expose grammatical `gender` for Indic LLMs
- **Observation:** Pairing `aparna_hi_customer` (female voice) with `sarvam-105b-conversations` produced masculine first-person Hindi verbs (`बता रहा हूँ`, `गया`) because persona gender isn't passed to the LLM.
- **Suggestion:** Expose explicit `gender` metadata (`female` / `male`) on the Voices docs/API so voice-agent frameworks can auto-inject matching first-person Indic grammar.

---

## Finding 6 — Nested `<whisper><fear>` emits `x-tts-warnings` and silently drops `<whisper>`
- **Model / Lang:** `bulbul:v4-pro`, `hi-IN`
- **Input:** `<whisper><fear>कोई देख रहा है।</fear></whisper>`
- **Reproducible `request_id`:** `20261225_278e326b-4614-4eef-aa53-146863337f0c`
- **Measured output:** `dur=1.92s`, `rms=-20.16 dBFS`, `7.81 ch/s`
- **Captured `x-tts-warnings`:** `conflicting tags '<whisper> <fear>' resolved to '<fear>'`
- **Takeaway:** `bulbul:v4-pro` enforces a single active emotion tag per span and drops the outer tag (`<whisper>`). Notice how clean the warning header is — great DX!
- **Suggestion:** Document which tag combinations conflict vs. compose (e.g., can `<whisper>` act as a *delivery mode* layered on top of `<fear>` / `<angry>`? A whispered fearful line is super common in thrillers/storytelling!). Also consider matching the API docs to list the precedence rule (innermost/last wins).

---

## Finding 7 — Deeply nested / repeated tags gracefully deduplicate & confirm last-wins precedence
- **Model / Lang:** `bulbul:v4-pro`, `hi-IN`
- **Reproducible `request_id`:** `20261225_72d49010-9749-4ec8-96df-29888bdb8bfe`
- **Input:** `<fear><whisper><fear><whisper><fear><whisper><fear><whisper><whisper>[SIGH] <whisper>मैं <whisper>वहां <whisper>कभी <whisper>नहीं <whisper>जाती।</whisper> <happy>[LAUGH]</happy></whisper></whisper></whisper></whisper></whisper></whisper></whisper></whisper></fear> </whisper></fear></fear></fear>`
- **Measured output:** `dur=5.14s`, `rms=-17.3 dBFS`, `4.47 ch/s` (note: feminine Hindi `जाती` confirmed our speaker-gender prompt fix works!)
- **Captured `x-tts-warnings`:**
  - `'<whisper>' was repeated 2 times; merged into one`
  - `'</whisper>' was repeated 8 times; merged into one`
  - `'</fear>' was repeated 3 times; merged into one`
  - `conflicting tags '<fear> <whisper> <fear> <whisper> <fear> <whisper> <fear> <whisper>' resolved to '<whisper>'`
- **Takeaway:**
  1. Server-side tag sanitizer is rock-solid — zero `400` errors and crystal-clear diagnostic warnings.
  2. Double-confirms **last/innermost emotion tag wins** (with Finding 6: `<whisper><fear>` → `<fear>`, and here `...<fear><whisper>` → `<whisper>`).
  3. Notice why this happened: **`sarvam-105b` (and `_balance_tags`) can emit repeated opening/closing tags** when trying to emphasize every word. Fixed client-side by deduplicating already-open tags inside `_balance_tags()`.

---

## Finding 8 — Severe slow/degraded cadence (`11.03s` for 8 words, `4.26 ch/s`) + incomplete tag warnings
- **Model / Lang:** `bulbul:v4-pro`, `hi-IN`
- **Reproducible `request_id`:** `20261225_e7d70948-d9c7-4186-81d6-dc06724b5741`
- **Input:** `<whisper><fear><sigh>उस <happy>पुराने मंदिर में कुछ अजीब आवाज़ें आ रही थीं।</whisper> </happy></sigh></fear>`
- **Measured output:** `dur=11.03s`, `rms=-19.58 dBFS`, **`4.26 ch/s`** (normal Hindi speech is ~10–16 ch/s; this 47-char sentence should take ~3–4s, **~3× slower than normal**).
- **Ear check:** Output sound at the end was noticeably degraded / stretched with bad slow cadence.
- **Captured `x-tts-warnings`:** `conflicting tags '<whisper> <fear>' resolved to '<fear>'`
- **Gaps observed:**
  1. **No warning** for invalid angle-bracket `<sigh>` (expected `[SIGH]`).
  2. **No warning** for `<happy>` conflicting/cross-closing with `</whisper> </happy></sigh></fear>`.
  3. **No duration/cadence anomaly warning** even though an 8-word sentence stretched to `11.03s` (`4.26 ch/s`).
- **Suggestion:** Emit warnings for unknown/malformed tag syntax (`<sigh>` vs `[SIGH]`), cross-closed tags, and abnormally low speech rate (< 5.5 ch/s). Also consider checking whether `<fear>` + malformed sound tags destabilize end-of-sequence stopping on `bulbul:v4-pro`.
- **Follow-up for VaniStream:** Raise `too_slow_possible_babble_or_silence` threshold in `dsp.py` from `3.5` to `5.5 ch/s` so this class of slow-cadence failure is flagged automatically (and auto-normalize `<sigh>`/`<laugh>`/`<cry>`/`<cough>` → `[TAG]`).

---

## Finding 9 — Cross-closed 4-emotion nesting collapses to `9.59s` for 4 words (`1.98 ch/s`) with **no** `x-tts-warnings`
- **Model / Lang:** `bulbul:v4-pro`, `hi-IN`
- **Reproducible `request_id`:** `20261225_0b4145e6-acec-4203-8519-b187071fb7ed`
- **Input:** `<whisper>अचानक <fear>कोई <shout>चीखता हुआ <sad>[SIGH]</whisper> </sad></shout></fear>`
- **Measured output:** `dur=9.59s`, `rms=-20.81 dBFS`, **`1.98 ch/s`** (~6–8× slower than normal Hindi speech for 4 words / 19 chars!)
- **Captured `x-tts-warnings`:** **None (`[]`)** — despite **4 conflicting emotions** (`<whisper>`, `<fear>`, `<shout>`, `<sad>`) and cross-closed tags (`</whisper> </sad></shout></fear>`).
- **VaniStream detection:** Caught automatically by DSP invariant **`too_slow_possible_babble_or_silence`**.
- **Pattern across Findings 6 → 9 (for Sarvam model/API team):**
  - Cleanly nested 2-tag pairs (`<whisper><fear>…</fear></whisper>`, Finding 6) and repeated tags (Finding 7) emit clean `x-tts-warnings`.
  - **Cross-closed / interleaved 3–4 emotion tags** (Finding 8: `11.03s`, `4.26 ch/s`; Finding 9: `9.59s`, `1.98 ch/s`) bypass warning checks and appear to **destabilize end-of-sequence stopping / cadence** severely.
- **Suggestion:** Validate tag nesting with a proper stack parser before synthesis (reject or flatten to 1 dominant emotion + emit warning), and add a server-side duration-to-character guard so stalled generations retry or warn automatically.

---

## Positive Signals
- `POST /text-to-speech/stream` is enabled and fast on `bulbul:v4-pro` (`809–814 ms` total for `~8.6s` audio ≈ `10.6×` real-time on warm sockets).
- `sarvam-prism` routed Devanagari + inline tags accurately (`pro_prob=0.9579`, `emotion=whisper`, `acting_score=3.434`) in `103.5 ms` warm (`175.7 ms` cold).
- **0 / 22 spoken tag leaks** verified via `saaras:v4` (`mode="verbatim"`) across both `aparna_hi_customer` and `mukul_hi_suspense`; clean `<whisper>`, `<sad>+[SIGH]`, and `<fear>` clips hit **`1.0` token recall**.

---

## Multi-Voice Full Eval Suite (`20261225_141749`, `aparna_hi_customer` + `mukul_hi_suspense`, `hi-IN`)

### Unbiased Alternating Streaming Latency (`n=6` per model per voice, sockets warmed)
| Speaker | Model | Header p50/p95 | PCM TTFA p50/p95 | Total p50 | RTF p50 | Jitter p95/max | Loudness Gap (F−P) | Runway p50/min | Silent Clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `aparna_hi_customer` | `bulbul:v4-flash` | 58.6 / 81.65 ms | 126.75 / 150.57 ms | 482.9 ms | 0.11 | 132.84 / 244.4 ms | +7.21 dB* | +4244 / +3858 ms | 1 |
| `aparna_hi_customer` | `bulbul:v4-pro` | 79.7 / 98.22 ms | 127.55 / 140.35 ms | 692.75 ms | 0.10 | 202.49 / 262.4 ms | — | — | 0 |
| `mukul_hi_suspense` | `bulbul:v4-flash` | 98.65 / 143.88 ms | 145.45 / 196.8 ms | 582.5 ms | 0.12 | 144.98 / 292.2 ms | +8.04 dB* | +4563 / +4282 ms | 0 |
| `mukul_hi_suspense` | `bulbul:v4-pro` | 77.05 / 127.32 ms | 137.35 / 177.0 ms | 729.2 ms | 0.10 | 168.49 / 292.4 ms | — | — | 0 |

*\*Honest note:* Suite A's Pro prompt used `<whisper>` (`-30.8 dBFS` isolated on Aparna, `-26.8 dBFS` on Mukul) against a neutral Flash opener, so `+7.21` / `+8.04 dB` combines the baseline Flash–Pro gap with genuine whisper attenuation.

- **Key latency finding:** Warm `bulbul:v4-pro` `/stream` matches `bulbul:v4-flash` PCM TTFA (`127.55 ms` vs `126.75 ms` on Aparna; `137.35 ms` vs `145.45 ms` on Mukul; `RTF 0.10`). Header `44B` flush understates real PCM TTFA by `~47–68 ms`.
- **Key jitter finding:** Inter-chunk arrival gaps reach **`133–202 ms` p95 / `244–292 ms` max**, so live players need a **`250–350 ms` jitter buffer** to avoid underruns.
- **Honest architectural implication:** When Pro streaming is warm and healthy, hybrid TTFA speedup is modest (`232.5 ms` vs `242.7 ms`, `+10.2 ms` in Suite E); VaniStream's biggest value in steady state is **resilience (`429`/timeout fallback), cost routing, loudness/clipping protection, and cross-closed tag sanitization**.

### Silent `0.0 dBFS` Clipping Confirmed Across Neutral, English, Flash, and Second Voice
- `aparna_hi_customer` `neutral_hi` (`20261225_34ae584c-db55-4038-91d2-04f30132a7be`): `peak=0.00 dBFS`, `clipped=1`, `warn=[]` (plain neutral Hindi!)
- `aparna_hi_customer` `prep_fraction_compiled` (`20261225_cb496787-defe-45f4-9bec-f20d04e1cee0`): `peak=0.00 dBFS`, `clipped=1`, `warn=[]` (plain compiled English!)
- `aparna_hi_customer` `bulbul:v4-flash` Suite A: `1` silent clip (`warn=[]`)
- `mukul_hi_suspense` `f9_cross_closed_4way` (`20261225_316bdca5-c1c0-411b-93d4-ee9299b7216a`): `dur=9.03s`, `peak=0.00 dBFS`, `clipped=1`, `warn=[]`

### Adversarial Tag Sanitization A/B Proof (`flatten_conflicting_emotions()`)
- **`f8_cross_closed_3way`:**
  - `aparna_hi_customer`: `13.83s (w=1)` → **`8.88s (w=0)`** (`20261225_ce2a2499-518f-47df-bfb7-31f9c38fa840` vs `20261225_095841ff-8cca-431e-983c-bed0e6299c64`, **-36% duration**)
  - `mukul_hi_suspense`: `9.03s (w=1)` → **`6.56s (w=0)`** (`20261225_510f50f7-ac64-49f9-9227-9e67f0bb4f3d` vs `20261225_42bf7d79-8ab5-40c2-b47d-12c0e3829a67`, **-27% duration**)
- **`f9_cross_closed_4way`:**
  - `aparna_hi_customer`: `11.27s (w=0)` → **`3.60s (w=0)`** (`20261225_b3f4921e-cb23-4b1f-a7d1-c23734189a21` vs `20261225_26c4c298-11b8-4c1e-a8d9-4fca07e43548`, **3.13× faster!**)
  - `mukul_hi_suspense`: `9.03s (clip=1, w=0)` → **`3.60s (clip=0, w=0)`** (`20261225_316bdca5-c1c0-411b-93d4-ee9299b7216a` vs `20261225_8bb7ef79-405c-47a5-8576-df0e7a0e4263`, **2.51× faster + clipping eliminated!**)
- **8 / 8** sanitized calls returned `0` warnings and `0` clipped samples.

### Tooling Bugs Caught & Fixed From This Live Run
1. `vanistream/dsp.py`: `analyze_wav()` now strips `<...>` / `[...]` tags before computing `chars_per_sec` so dense malformed tags cannot inflate speech rate and hide collapsed cadence.
2. `vanistream/orchestrator.py`: hot-peak limiter trigger tightened from `report.is_clipped` (`>= 0.995`) to `report.is_clipped or report.peak_amplitude > 0.891` (`-1.0 dBTP`), fixing Suite E's `-0.57 dBFS` peak overshoot.
3. `scripts/eval_suite.py`: `check_stt_fidelity()` now flags Latin-source → Indic-transcript outputs as `x-script (ok)` instead of false `LOW_RECALL: 0.0` alarms under `language_code="hi-IN"`.

### Live Verification Run (`20261225_142357`, `quick`, `aparna_hi_customer`, `hi-IN`)
- **All 3 fixes confirmed live:**
  - `limiter_within_ceiling=True` (`client_fixed_segments=2`, `max_playback_peak_dbfs=-1.0`)
  - Tag-stripped `chars_per_sec`: `f6_nested_whisper_fear` `8.52` raw vs `6.94` sanitized (was inflated to `26.70` before fix)
  - `f9_cross_closed_4way` (4th reproducible occurrence, `warn=[]`):
    - Raw `20261225_268f09c3-1d5b-48b5-99fb-6f1010599768`: **`10.07s / 1.89 ch/s`** (`anomalies=['too_slow_possible_babble_or_silence']`, `w=0`)
    - Sanitized `20261225_8773dc14-377b-4dca-887e-d3a5469519b7`: **`3.20s / 5.94 ch/s`** (`w=0`, **3.15× faster**)
- **5/5 Suite E runtime checks passed** (`vanistream_perceived_ttfa_ms=328.4` vs `raw_pro=343.3`, `cache_hit=77.1 ms`, `barge_in_cancel` `leaked_active_turns=0`).

---

## Finding 10 — `sarvam-prism`: 100% mood accuracy (`choice` + `score`) vs `0/5` escalation via binary `noul` (`20261226_073718`)
- **Scenario:** 8-turn live NoBroker support conversation (`scripts/nobroker_conversation.py`, `aparna_hi_customer`, `hi-IN`, all 4 products live).
- **Measurements across all 8 turns:**
  - Turn 1 `calm_transactional` (`20261226_afba95e3-cbfa-4d8b-a9b2-fc1184dcfdc5`): `emotion=neutral`, `score=0.54`, `noul=0.057`, **`latency=4117.7 ms` (cold!)**
  - Turn 2 `neutral_jargon` (`20261226_d4da6e75-63fa-4551-a2c4-f063468f09e8`): `emotion=neutral`, `score=0.22`, `noul=0.044`, `latency=81.2 ms`
  - Turn 3 `happy_excited` (`20261226_26524aed-2469-4f3a-81d4-6da2d705e4e1`): `emotion=happy`, `score=2.35`, **`noul=0.534`** (missed `0.55` threshold by `0.016`), `latency=82.7 ms`
  - Turn 4 `whisper_secretive` (`20261226_b64f3fb3-f5a2-4444-95cb-e13b40eeadd2`): `emotion=whisper`, `score=1.28`, **`noul=0.158`**, `latency=79.7 ms`
  - Turn 5 `sad_disappointed` (`20261226_b94a27d9-24bc-4aee-8965-cbe2a59cad1b`): `emotion=sad`, `score=2.33`, **`noul=0.412`**, `latency=97.0 ms`
  - Turn 6 `angry_escalated` (`20261226_3b92ba50-6d70-4be5-99de-f89d588abadd`): `emotion=angry`, `score=2.75`, **`noul=0.209`**, `latency=96.7 ms`
  - Turn 7 `fear_urgent` (`20261226_eaa2c314-3874-4db2-b3e6-14cf54bf13f6`): `emotion=fear`, `score=2.64`, **`noul=0.207`**, `latency=82.3 ms`
  - Turn 8 `calm_resolution` (`20261226_a220ff31-272e-4cee-b5a5-70754dc3113e`): `emotion=neutral`, `score=0.88`, `noul=0.060`, `latency=70.9 ms`
- **Takeaways:**
  1. `choice` got **8/8 (100%)** moods right and `score` cleanly separated neutral (`0.22–0.88`) from emotional (`1.28–2.75`) in **`70.9–97.0 ms` warm**.
  2. Binary `noul` stayed under `0.55` on all 5 emotional customer-support turns (zero turns escalated to `bulbul:v4-pro`!) — likely because support phrasing reads as "assistant" rather than "dramatic acting."
  3. **Cold vs warm Prism latency:** `4117.7 ms` cold on Turn 1 vs `70.9–97.0 ms` warm (**~50× gap** — worth warming Prism on app startup!).
- **Suggestion:** Document using `choice` + `score` calibration (or explicit domain-specific `noul` criteria) for voice-agent emotion routing, and note the cold-start latency spike.

---

## NoBroker Live Conversation — Additional Verified Signals (`20261226_073718`, `bulbul:v4-flash` + `105B` + `saaras:v4`)
- **Silent `0.0 dBFS` clip confirmed on `bulbul:v4-flash` plain jargon text:** `20261226_3d05faf5-7aa5-4830-a00a-085de23d3454` (`flash_beat_3`: `"KYC और NOC के लिए तैयार रहना।"`): `dur=2.56s`, `rms=-17.2 dB`, **`peak=0.0 dB`, `clip=1`, `warn=[]`**. Suggests silent `0.0 dBFS` clipping originates in a shared Flash+Pro post-vocoder/quantization stage.
- **Number/unit TN quirk:** `1150 sq.ft` (`20261226_43c18237-0baf-4109-b0bc-f84ba0abf853`) was read digit-by-digit as `"एक एक पाँच शून्य एस क्यू एफ टी"` instead of `"ग्यारह सौ पचास square feet"`.
- **Strong Hinglish / Indian real-estate pronunciation wins (verified by `saaras:v4` verbatim, 0 tag leaks across 27 clips):**
  - `Koramangala` → `कोरमंगला`, `Indiranagar` → `इंदिरा नगर`, `2BHK` → `टू बी एच के`, `₹35,000` → `पैंतीस हज़ार रुपये`, `₹1.5 lakh` → `एक दशमलव पाँच लाख रुपये`, `₹45,000` → `पैंतालीस हज़ार रुपये`, `₹1,250` → `एक हज़ार दो सौ पचास रुपये`, `5/1` → `पाँच जनवरी`, `KYC` → `केवाईसी`, `UPI` → `यू पी आई`, `EMI` → `ई एम आई`, `NOC` → `एन ओ सी`.
- **Flash streaming consistency (27 clips):** `pcm_ttfa` **`143.4–177.3 ms`**, `jitter95` **`62.9–270.4 ms`** (reinforces `250–350 ms` client jitter buffer sizing).
- **Finding 5 gender rule confirmed fixed live:** **0 / 8 gender slips** on `aparna_hi_customer` across all 8 `sarvam-105b-conversations` turns (`बता रही हूँ`, `सुन रही हूँ`, `रखूँगी`, `कर लूँगी`, `कोशिश करती हूँ`, `कर देती हूँ`, `दिलाती हूँ`).
- **Prompt/STT evaluation caveats discovered:**
  1. Hardcoding example numbers in the NoBroker system prompt caused `sarvam-105b` to repeat `"Koramangala 2BHK... ₹1.5 lakh... ₹35,000"` in unrelated turns (3–8) — fixed in `scripts/nobroker_conversation.py`.
  2. Exact-token `saaras:v4` recall dipped (`0.22–0.35`) on digit/English-heavy lines purely because `saaras:v4` transcribed digits/English phonetically in Devanagari (`₹35,000` → `पैंतीस हज़ार रुपये`).

---

## Finding 11 (Ear-Checked) — `[SIGH]` + `<whisper>` stayed whispered while raising RMS by **`+10.5 dB`** (`-28.8 → -18.3 dB`, `20261226_074125`)
- **Context:** 4-turn live hybrid NoBroker run (`scripts/nobroker_conversation.py --mode quick`, `aparna_hi_customer`, `hi-IN`).
- **Routing (`mode=hybrid`, now ported to `vanistream/orchestrator.py`):** **4 / 4 (100%)** — rescued all 3 emotional support turns where raw `noul` returned `flash`:
  - Turn 1 `calm_transactional` (`20261226_ff1970c6-3a1f-4f3d-a241-4f1b66208756`): `flash` (`noul=0.057`, `neutral`, `score=0.54`, `152.8 ms`)
  - Turn 2 `happy_excited` (`20261226_63842117-ba81-4d26-97da-dade7f6dc544`): **`pro`** (`noul=0.534`, `happy`, `score=2.35`, `76.7 ms`)
  - Turn 3 `whisper_secretive` (`20261226_6f381ead-f094-4efa-b3ec-43f1065580eb`): **`pro`** (`noul=0.222`, `whisper`, `score=1.28`, `95.8 ms`)
  - Turn 4 `angry_escalated` (`20261226_b839d481-38c5-4bcf-ace1-af11001e7294`): **`pro`** (`noul=0.212`, `angry`, `score=2.75`, `149.4 ms`)
- **Exact whisper split comparison (Turn 3, `bulbul:v4-pro`, `warn=[]`):**
  - 105B raw `beat2`: `<whisper>मैं समझ रही हूँ कि आप broker के बिना जल्दी flat ढूँढ रही हैं। [SIGH] ऐसे unlisted options के लिए मुझे team से पूछना पड़ेगा।</whisper>`
  - `pro_beat_1` (`20261226_47a35877-14ca-497e-97d8-a3385b2362e3`): `dur=5.04s`, **`rms=-28.8 dB`**, `peak=-8.1 dB`, `pcm_ttfa=142.7 ms`
  - `pro_beat_2` (`20261226_9ff88937-c70e-4f71-b894-6ca41bd4baab`, reopened as `<whisper>[SIGH] ...`): `dur=5.52s`, **`rms=-18.3 dB`**, `peak=-1.8 dB`, `pcm_ttfa=135.3 ms` (**`+10.5 dB` higher RMS**)
- **Ear check confirmed:** `pro_beat_2` **IS still whispering** — `[SIGH]` did **not** cancel `<whisper>` conditioning! Instead, combining `[SIGH]` with `<whisper>` created a **`+10.5 dB` whole-clip RMS swing** (`-28.8 → -18.3 dB`). **Takeaway for eval harnesses:** whole-clip RMS alone cannot reliably verify `<whisper>` when `[SIGH]` is present (spectral flatness / high-freq breathiness is needed).
- **Other measurements from `20261226_074125`:**
  - **0 / 11 hard clips** (`warn=[]` on all 11), but **2 near-0 dBFS peaks** confirming `-1.0 dBTP` limiting value: `happy_excited` Pro (`20261226_0f137236-a5d4-4ae7-b365-40de73fec260`, `peak=-0.1 dB`) and `angry_escalated` Pro beat 2 (`20261226_ff9f8e8c-2ed3-4dab-bc91-a6f1971753d1`, `peak=-0.3 dB`).
  - **Cold Flash outlier:** Turn 1 `flash_opener` (`20261226_7d4e43e3-9575-4693-84e3-3cfad2a25fe9`) hit `pcm_ttfa=762.8 ms` vs warm `142.6–188.6 ms`; Pro beats hit `135.3–229.2 ms`.
  - **Prompt fix confirmed:** **0** unrelated Koramangala/amount repetitions across Turns 3 & 4, **0 / 4 gender slips** (minor LLM note: Turn 3 also assumed the *user* is female — `"ढूँढ रही हैं"`).

---

## Aggregate UI Beta Field Report (`2026-12-26 07:51:05 UTC`, 69 turns)
- **Total turns logged:** **69** (`vanistream`: `61`, `raw_pro`: `4`)
- **VaniStream perceived TTFA p50 / p95:** `592.4 ms` / `953.5 ms` *(end-to-end incl. Prism + 105B + Flash)*
- **Raw Pro TTFA p50 / p95:** `733.8 ms` / `789.3 ms` *(VaniStream saved `141.4 ms` at p50; p95 reflects Prism/105B tail latency)*
- **Pro backend TTFA p50 / p95:** `246.6 ms` / `311.0 ms`
- **Counts:** **10** `x-tts-warnings` | **12** acoustic anomalies | **0** degraded fallbacks | **1** barge-in cancel
- **Additional verified `bulbul:v4-pro` tag-precedence confirmation (3rd case):**
  - Turn `b3672ca086` (`20261225_5146ec50-b03b-4b76-b7f1-5aa5544ed57d`, `20261225_0340dc2f-e4b6-453f-a1b1-ee8e2b2cf045`, `20261225_a277f5fa-2e4a-4449-afb5-d3a9f9e19feb`, `20261225_71bfe40b-b2a5-4e49-bcc2-15c2a3e2c684`): `conflicting tags '<whisper> <fear> <shout>' resolved to '<shout>'`.
- **Additional silent `peak_clipping` (`warn=[]`) turns across Flash (`transport=skipped`), VaniStream Pro, and Raw Pro:**
  - Plain Flash-only (`transport=skipped`, zero tags):
    - `e1a048bd10`: `20261225_42013672-3bd9-49b6-ad99-ad7d00bac0d7`, `20261225_4ddb6985-d57b-4a98-8ee7-21766a1922d2`
    - `304ff452cf`: `20261225_21783cd0-63ac-4a1d-a3b4-38c5922b277c`, `20261225_4df8fa4b-8107-4e7c-b5a2-2b6506f2f79a`
    - `eff54b32af`: `20261225_9364b3bf-b205-43f8-a363-b33a8349d1b2`, `20261225_c1ad59c2-64e0-4436-a223-f6717a28fca3`
  - VaniStream Pro (`stream`):
    - `294ba7d9b7` (`happy`): `20261225_4a055317-5d3b-4325-928f-5f46025a0118`, `20261225_4c6aa252-e9c8-4225-b5d3-106c2f8e3867`, `20261225_e1c5686e-f6eb-4c55-9121-b95ce70e93b5`
    - `902510302a` (`whisper, fear, shout, angry`): `20261225_8bc69977-d525-4f76-93f7-13a2339f77b5`, `20261225_ab48a596-a644-47e6-9303-e924e1fa3cb1`, `20261225_01cd2c4b-9eca-4d26-9e15-8e4cfa9b97af`
    - `ad8b315312` (`happy, whisper, LAUGH`, **2×** `peak_clipping`): `20261225_c0ae10cd-dd75-455a-806d-e1f8f2e3acf2`, `20261225_a0249864-d16e-4277-a65b-c99cb3e73acf`, `20261225_fc557863-f738-4c7d-8d7b-563a7b1cafd0`
    - `415912fbba` (`happy, whisper`): `20261225_ea73c848-025d-4f10-a575-ae3df6cb5864`, `20261225_73001664-6382-48ec-8656-c84b43befeb4`
  - Raw Pro (`stream`):
    - `e569d3232f` (`happy`): `20261225_0677587d-9db0-4faa-9fe2-2d7b7478f173`
    - `2c33b0e8bf` (`happy, shout`): `20261225_f9817049-24ea-4696-a116-b8e2cd0a4b6a`
- **Other flagged turns captured in UI log:** `5f6690cdd1`, `8080b8dd90` (incl. `'</whisper>' was repeated 3 times; merged into one` + `too_slow_possible_babble_or_silence`), `509ae2cc06`, `c7c567387e` (`too_slow_possible_babble_or_silence`).
- **Update (`2026-12-26 08:43:32 UTC`, 84 turns):** `vanistream`: `76`, `raw_pro`: `4` · TTFA p50/p95 `604.3 / 953.5 ms` vs Raw Pro `733.8 / 789.3 ms` · Pro backend p50/p95 `254.1 / 330.3 ms` · `10` warnings, `13` anomalies.
  - New silent `peak_clipping` turn `9dd33a25a7` (`happy, LAUGH`, `stream`): `20261226_4adac65d-53b6-4fcc-8985-dacc445950af`, `20261226_ca837b41-8a7e-4049-a722-f86bd83b7149`, `20261226_84230642-6fe4-4141-b2f1-0991e09f199c`.

---

## Live Freeform Hindi Voice Session (`2026-12-26 09:31–09:46 UTC`, 22+ turns, `aparna_hi_customer`)

### Finding 12 — Systemic silent `0.0 dBFS` clipping on plain untagged `bulbul:v4-flash` (`6` new clips, `clip=2..10`, `warn=[]`)
- `dc0605ff71` (`flash_opener`, `20261226_154d4b95-a10f-42a7-b9bc-f6efdda56eb6`): `dur=4.08s`, `rms=-18.03 dB`, **`peak=0.0 dB`, `clip=5`**, `warn=[]`
- `4b9b124bff` (`flash_opener`, `20261226_82fd6864-3aaa-4b4a-8aac-4433f6347e5f`): `dur=5.92s`, `rms=-18.51 dB`, **`peak=0.0 dB`, `clip=2`**, `warn=[]`
- `826afce99c` (`flash_continuation`, `20261226_6e2f0fd9-b58b-40a6-af47-bd7458a65ff0`): `dur=5.44s`, `rms=-18.39 dB`, **`peak=0.0 dB`, `clip=3`**, `warn=[]`
- `10f1e56e38` (`flash_continuation`, `20261226_57de1f26-6afd-479a-a508-3627fc5786b5`): `dur=5.92s`, `rms=-17.88 dB`, **`peak=0.0 dB`, `clip=2`**, `warn=[]`
- `bc4db9d394` (`flash_continuation`, `20261226_b5f74dea-86ef-4397-99b2-f3a9e314b5b6`): `dur=6.00s`, `rms=-17.86 dB`, **`peak=0.0 dB`, `clip=10`**, `warn=[]`
- `f2410d6d3d` (`flash_continuation`, `20261226_67013383-fa41-4d90-b7a5-fbfe33e8a21d`): `dur=3.92s`, `rms=-17.84 dB`, **`peak=0.0 dB`, `clip=4`**, `warn=[]`
- **Near-0 dBFS peaks caught by `client_-1dBTP`:** `f17839bb27` Pro `-0.1 dB` (`20261226_4ff979b0-...`), `2165ffbad2` Pro `-0.1 dB` (`20261226_98e45d35-...`), `228db47cc0` Pro `-0.2 dB` (`20261226_2bd45bed-...`), `0572157fb2` Flash `-0.2 dB` (`20261226_d86660b5-...`).
- **Takeaway:** Strengthens Finding 1 — silent hard clipping happens roughly ~1 in 8 segments on **plain neutral Flash** too, not just expressive Pro tags.

### Finding 13 — `bulbul:v4-flash` occasional `1.5s` TTFA tail spikes & Pro intra-turn `4.65 dB` swing
- **Flash tail spikes** (normal warm range `150–222 ms`):
  - `4b9b124bff` `flash_opener` (`20261226_82fd6864-3aaa-4b4a-8aac-4433f6347e5f`): **`ttfa=1500 ms`, `first_byte=1432 ms`, `total=1979 ms`** (`perceived_ttfa=2291 ms`)
  - `fb1320ba54` `flash_opener` (`20261226_6a2480f6-c6cc-4a63-b3fe-9d028958c7a2`): **`ttfa=1698 ms`, `first_byte=1533 ms`, `total=1977 ms`** (`perceived_ttfa=2004 ms`)
- **Pro intra-turn loudness swing (`ea0826bba2`):** `pro_beat_1` untagged (`20261226_11a4ace6-df51-4320-af64-6efc90a245c6`) = **`-14.44 dB`** vs `flash_opener` `-17.29 dB` vs `pro_beat_2` (`<happy>+[LAUGH]`, `20261226_b4d9aa87-2fd0-44f3-8626-80e01f6ae0e8`) = **`-19.09 dB`** (**`4.65 dB` drop**).
- **Streaming smoothness win:** **`gaps=0ms` across all 22+ live turns** (zero browser underruns).

### Finding 14 — Prism keyword-triggered `angry` false positives + `105B` hostile mirroring + live `TAG_LINT` catch
- **Real user UX feedback from the session:** *"आपके भाव कभी normal रहते हैं, angry में बहुत angry हो जाते हैं, ऐसा क्यों?"*
- **Why:**
  1. Prism classified meta-mentions of `"गुस्सा"` as `angry` even on gentle/playful turns:
     - `96f3f80363` (*"अभी तो आप गुस्सा थे और अभी आपको मिठास नज़र आ गई।"*): `emotion=angry`, `score=2.016`, `prob=0.4113`
     - `70c49370eb` (*"क्यों गुस्सा इतना हो रही है? आप प्यार से भी बात कर सकती हैं।"*): `emotion=angry`, `score=2.001`, `prob=0.4518`
     - `bdd07c555b` (*"तुम क्षण में गुस्सा, क्षण में प्यार दिखाने लगती हो, क्यों?"*): `emotion=angry`, `score=2.435`, `prob=0.2421`
  2. Passing `Target tone: angry` directly into `sarvam-105b-conversations` made the assistant **act hostile back at the user** (*"अब मुझसे और कोई बहाना मत सुनना"*, *"वरना मैं सच में बहुत भड़क जाऊँगी और तुम्हें भारी कीमत चुकानी पड़ेगी"*). In production support/companion apps, user `angry` must map to **calm/empathetic** assistant tone, never mirrored anger.
- **Real-world `flatten_conflicting_emotions()` catch:** Turn `ea0826bba2` caught `105B` emitting nested `<happy>` + `<shout>` live and flattened it to `<happy>` before calling Pro (`warn=[]`).
- **Mid-sentence tag placement quirk by `105B`:** e.g. `मेरा <angry> दिमाग पूरी तरह से खराब हो जाएगा।</angry>` (`f17839bb27`), `<happy>[LAUGH] मैं सच में BGMI</happy> खेलने की सलाह देती हूँ।` (`f50575924e`).

### Finding 15 — App-level gaps exposed by real conversation (`saaras:v4` 30s limit & stateless UI turns)
- **`saaras:v4` HTTP 400 (`09:41:09 UTC`):** `"Audio duration exceeds the maximum limit of 30..."` — UI mic recorder needs a 28s countdown + auto-stop guard.
- **Stateless UI turns confused the user:** `server.py` / `orchestrator.py` didn't forward session history into `compose_two_beat_reply()`, causing `105B` to forget Neem Karoli Baba / Devraha Baba context and hallucinate playing audio tracks in a studio.
- **Positive signals:** **0 gender slips** across all 22+ turns on `aparna_hi_customer`; `105B` held steady at **`190.7–360.0 ms`**; `saaras:v4` ran in **`270–802 ms`** handling Hindi/Hinglish spiritual & pop-culture terms (`अंताक्षरी`, `कैंची धाम`, `देवरहवा बाबा`, `BGMI`).

---

## Live 35-Turn Hindi / Bhojpuri / Gujarati Session (`2026-12-26 10:34–10:54 UTC`, `aparna_hi_customer`)

- **Scale & reliability:** **35 turns** (**34/34 audio turns with `gaps=0ms`**), **33 live `saaras:v4` uploads (`0` errors)** — our **`28s` auto-stop guard saved 3 long utterances** cleanly before `saaras:v4`'s 30s limit (`20261226_01d6f450-5870-4d9c-a3df-4b4978dff88c`, `20261226_d3643b07-69bd-49a8-b8f7-bb136859d8d9`, `20261226_225e58a5-45cc-4972-8d18-f3a55e265b81`).
- **End-to-end latencies (29 uncached non-empty turns):**
  - **Perceived TTFA:** `551 ms` p50 / `676 ms` p95 (`474–761 ms`); cache hits dropped TTFA to `271–384 ms`
  - **Saaras v4 STT (`33` calls):** `507 ms` p50 / `861 ms` p95 (`252–1177 ms`)
  - **Sarvam Prism (`35` calls, warm):** `96.3 ms` p50 / `155.7 ms` p95 (`72.5–166.9 ms`)
  - **Sarvam 105B (`35` calls):** `235.8 ms` p50 / `378.8 ms` p95 (`162.3–431.3 ms`)
  - **Pro runway margin:** `+4405 ms` to `+6862 ms` across all Pro turns
- **De-escalation & memory fixes verified live:** **0** hostile `<angry>`/`<shout>` responses when user discussed past anger (`bd50244534`, `7a31fce794`, `bc0948230b`), and `hist=0..12` resolved multi-turn follow-ups (`03f195aa00` → `6dfe98f8b2`, `6077a84b72` → `1e0271e209`).

### Finding 16 — Transient empty `105B` JSON turn (`5822fa9247`), opener/persona lock-in, & `डॉ.` split
- **Empty LLM turn (`5822fa9247`, `10:37:45 UTC`):** After `sarvam-prism` routed to `pro` (`noul=0.8132`, `score=1.709`, `109.1 ms`), `105B` returned in `162.3 ms` with empty `opener=""` and zero audio until the user clicked again (`de5910df3f`). Fixed via automatic retry on empty `105B` JSON + safe Flash apology fallback (`llm_empty_fallback`).
- **Opener template lock-in & persona-name echo:** Once history contained `"जी बिल्कुल, मैं ... के बारे में विस्तार से बताती हूँ..."`, `105B` locked onto `"जी बिल्कुल..."` on **18+ consecutive turns** (and repeated `"विस्तार से बताती हूँ"` even when the user was sharing their own story on `de5910df3f`/`f4ba75bd16`, stuttered `"विस्तार से और विस्तार से"` on `2f8da4d3b6`, and misspelled `"बुलबुल"` as `"बुलुल"` on `6b9c59e890`/`de5910df3f`). When the user addressed the bot as `"वाणी जी"` (`bd50244534`, `7a31fce794`), `105B` echoed `"वाणी जी"` back at the user. Prompt tightened with persona-name anchoring and explicit anti-boilerplate rules.
- **Honorific period split (`2f8da4d3b6`):** `SENTENCE_SPLIT_RE` broke mid-phrase after `"डॉ."` (`20261226_89727c1d-f9a0-455d-9a24-88f6ef0295e9` vs `20261226_ff6ffe16-1044-4350-bc13-d64666b74e7e`). Fixed via `NON_BREAKING_ABBRS` (`डॉ.`, `श्री.`, `प्रो.`, `Dr.`, `Mr.`, `Mrs.`, etc.) in `vanistream/compiler.py`.
- **Verification note on `first_pcm bytes=8943` (`57c95d166b`):** Inspected `vanistream/dsp.py` (`WavPCMStream` aligns to even 16-bit frame multiples) and `web/index.html` — `8943` was an **UI Base64 logging bug** (`Math.floor(b64.length * 3 / 4)` ignoring `=` padding on `8942` even bytes), **not** an upstream odd-byte server frame. Fixed in `web/index.html` + added `Math.floor` guard in `Float32Array`.

### Finding 17 — Factual misses on 1965 historical queries (`1965-05-11` weekday & war start month)
- **Calendar & astrology hallucination (`6c13e1c5ec`, `ecc63d762b`, `10:52–10:53 UTC`):** Asked `"1965 11th May कौन सा दिन था और कैसा ग्रह गोचर था?"`, `sarvam-105b-conversations` twice stated confidently `"11 मई 1965 को बुधवार था"` (**Wednesday**) plus fabricated `"मिश्रित/सामान्य ग्रह गोचर"`. Actual day of week for `1965-05-11`: **Tuesday (`मंगलवार`)**.
- **War date compression (`0284c2cce6`, `10:51 UTC`):** Stated `"1965 में मई महीने में भारत-पाकिस्तान युद्ध शुरू हुआ था"` (full war escalated in August–September 1965; Rann of Kutch clashes were April). Added factual-humility rule to avoid guessing exact dates/weekdays/panchang without tools.

### Finding 18 — `6` more silent `0.0 dBFS` hard clips across BOTH `bulbul:v4-pro` (incl. untagged neutral!) and `bulbul:v4-flash` (`warn=[]`)
- `27` distinct uncached live segments triggered client-side `-1.0 dBTP` soft limiting (`28` incl. cached replay on `a7ae2d0177`), and **`6` distinct live segments hit `0.0 dBFS` with `warn=[]`**:
  - **`bulbul:v4-pro` `<happy>+[LAUGH]` (`4e1fa4a259`):** `20261226_1f519da3-c57c-4fed-83a4-3d60333c06de` (`dur=6.4s`, `rms=-18.35dB`, **`peak=0.0dB`, `clip=1`, `warn=[]`**)
  - **`bulbul:v4-pro` UNTAGGED neutral (`bd50244534`):** `20261226_7bb91dd2-7482-418b-87c9-908e5dbe6201` (`"वानी जी, आपसे बात करके मैं बहुत खुश हूँ।"`, `dur=2.48s`, `rms=-18.06dB`, **`peak=0.0dB`, `clip=2`, `warn=[]`**) — confirms even plain neutral Pro hits silent hard clipping.
  - **`bulbul:v4-flash` untagged (`4` new clips, `warn=[]`):**
    - `c65cb2d499` (`20261226_81d5304b-c818-46b5-bb75-8d275987b6e8`): `dur=5.04s`, `rms=-16.9dB`, **`peak=0.0dB`, `clip=1`, `warn=[]`**
    - `57c95d166b` (`20261226_d3d81d99-5e99-4b86-8d12-5f33c9e5d832`): `dur=5.84s`, `rms=-17.59dB`, **`peak=0.0dB`, `clip=1`, `warn=[]`**
    - `ee1f25f311` (`20261226_6018f36d-5006-49d9-a919-5da209a2697e`): `dur=5.84s`, `rms=-18.35dB`, **`peak=0.0dB`, `clip=2`, `warn=[]`**
    - `bd50244534` (`20261226_74360853-41e2-433f-a49f-f705c0524938`): `dur=6.08s`, `rms=-17.08dB`, **`peak=0.0dB`, `clip=1`, `warn=[]`**
- **Plus near-`0 dBFS` peaks (`-0.1` to `-0.3 dB`) caught by `client_-1dBTP`:** `20261226_fcadd723-b102-4018-b34f-b51bac50d6a0` (`-0.1 dB`), `20261226_dbc805a9-a9cd-4219-b89e-5b3012f0fece` (`-0.2 dB`), `20261226_0bd97942-6f1d-4ca2-a157-5c8f2eda2963` (`-0.2 dB`), `20261226_cce2e548-f410-4390-838c-c036c5fa7e87` (`-0.3 dB`), `20261226_82b117ff-17f9-437a-a983-48c108228153` (`-0.3 dB`), `20261226_89727c1d-f9a0-455d-9a24-88f6ef0295e9` (`-0.3 dB`).

### Finding 19 — Multilingual dialect & script-switching behavior (`saaras:v4`, `105B`, `bulbul:v4-flash/pro`)
- **Gujarati inside `hi-IN` session:** Spoken Gujarati (`"તારું નામ શું છે"`, `fb1ed69f01`, `20261226_2ae065cd-35d4-475e-9837-82efaae68764`) was transcribed phonetically in Devanagari (`"तारो नाम सूचे"`), and `105B` replied in Hindi until prompted explicitly on `d7668b7ace` — whereupon `105B` wrote Gujarati script (`"મારું નામ વાણીસ્ટ્રીમ છે।"`) and `bulbul:v4-flash` (`20261226_81b89d98-dbb9-41be-9c16-b6571912f92e`, `language_code="hi-IN"`) synthesized it cleanly (`dur=2.24s`, `rms=-17.81dB`, `ch/s=11.16`, `clip=0`, `warn=[]`).
- **Bhojpuri dialect quirks & slow pacing:**
  - `saaras:v4` transcribed Bhojpuri `"हम तोहरा से"` as `"हम तरह से"` twice (`20261226_40368c18-ffff-4b6a-b916-c513cbe9b0cf`, `20261226_67965db9-85ae-4f83-827e-29588201cc11`) and `"बानी"` as `"बानें"` (`20261226_d7f8fb57-3141-48f1-8caa-8ed26339d8f2`); `105B` also echoed `"हम तरह से..."` back verbatim (`385ef21c34`, `2f8da4d3b6`), and promised Bhojpuri then answered in standard Hindi (`c0022f1157`).
  - `bulbul:v4-pro` `<happy>` spoke short Bhojpuri `"<happy>हम खुश बानें।</happy>"` slowly at `6.02 ch/s` and dropped to `rms=-20.23 dB` (`20261226_91800e73-ac7b-4528-a02d-7cda23700fb8`, `dur=2.16s`). *(Eval calibration note: two `7.84–7.95 ch/s` Flash clips — `20261226_832518a0-...` & `20261226_696f3b98-...` — had `"11 मई 1965"` / `"12 बजे"`, where digits expand to longer spoken words in audio than raw character length.)*

---

## Finding 20 — 10-Indian-Language Cross-Lingual Matrix (`20261226_135149`, `aparna_hi_customer`, `30/30` OK)
- **Scope:** `hi-IN, bn-IN, ta-IN, te-IN, kn-IN, ml-IN, mr-IN, gu-IN, pa-IN, od-IN` × 3 cases (`flash_neutral`, `pro_whisper`, `pro_happy_inr` with localized INR currency words) = **30 live `/stream` calls, `0` errors, `0` warnings**.
- **True post-header PCM TTFA medians:**
  - `bulbul:v4-flash` neutral: **`171.1 ms`** (`135.8–399.8 ms`; `399.8 ms` cold on `hi-IN`)
  - `bulbul:v4-pro` `<whisper>`: **`137.1 ms`** (`131.6–188.3 ms` — **faster than Flash on 9/10 languages!**)
  - `bulbul:v4-pro` `<happy>+[LAUGH]`: **`149.3 ms`** (`135.2–209.1 ms`)
- **Cross-lingual silent clipping & `-1.0 dBTP` overshoots (`warn=[]`):**
  - **2 hard `0.0 dBFS` clips (`warn=[]`):**
    - `mr-IN` `flash_neutral` (`20261226_b274ed79-65cf-4067-a9dd-75ba842dd2d5`): `peak=0.0 dB`, **`clip=4`**, `warn=[]`
    - `hi-IN` `pro_happy_inr` (`20261226_e3a3bcd2-573e-418f-b5df-52db2b18bde7`): `peak=-0.01 dB`, **`clip=1`**, `warn=[]`
  - **7 / 30 (23.3%) clips exceeded `-1.0 dBTP`:** Flash (`bn-IN` `-0.23 dB`, `mr-IN` `0.0 dB`, `pa-IN` `-0.12 dB`) and Pro `<happy>+[LAUGH]` (`hi-IN` `-0.01 dB`, `ta-IN` `-0.58 dB`, `kn-IN` `-0.26 dB`, `mr-IN` `-0.27 dB`).
- **8.1 dB cross-lingual `<whisper>` attenuation spread (`flash_neutral − pro_whisper` RMS):**
  - Strongest drop: `kn-IN` (`−12.76 dB`, `-29.34 dB`), `gu-IN` (`−11.67 dB`, `-29.96 dB`), `ml-IN` (`−10.30 dB`), `bn-IN`/`te-IN` (`−9.90 dB`), `ta-IN` (`−9.00 dB`), `pa-IN` (`−8.92 dB`), `hi-IN` (`−8.83 dB`).
  - **Weakest outliers (recommend ear-check / prosody review):** **`od-IN`** (`−4.70 dB`, `-22.08 dB`, `20261226_bba095bd-3888-4237-8a45-2171213faeb8`) and **`mr-IN`** (`−6.83 dB`, `-23.80 dB`, `20261226_2b37e1e1-1cc4-47b9-a562-b469854f4844`).
- **Non-whisper Flash → Pro loudness seam across all 10 scripts:** Median `flash_neutral` **`-17.61 dB`** vs `pro_happy_inr` **`-18.46 dB`** (**`+0.85 dB`** median gap; range `−0.03 dB` on `ml-IN` to `+2.11 dB` on `kn-IN`).
- **`[LAUGH]` + expanded INR digits skew naive `ch/s` rate checks:** `pro_happy_inr` median **`6.75 ch/s`** across all 10 languages (vs `13.86` neutral Flash), dipping to **`4.99 ch/s`** on `bn-IN` (`dur=9.22s`, `20261226_16979660-5757-4c52-993b-0ad82644ab13`) — suggests `analyze_wav()` / server cadence guards should widen thresholds when `[LAUGH]` or multi-digit numbers are present.
- **Full per-language summary table:**

| Lang | Script | Flash TTFA | Pro Whisper TTFA / Drop | Pro Happy TTFA / Gap / ch/s | Clips (`warn=[]`) | Key `request_id` |
|---|---|---:|---:|---:|---:|---|
| `hi-IN` | Devanagari | 399.8 ms | 136.5 ms / −8.83 dB | 209.1 ms / +0.50 dB / 6.42 | **1** (Pro) | `20261226_e3a3bcd2-573e-418f-b5df-52db2b18bde7` |
| `bn-IN` | Bengali | 156.3 ms | 137.7 ms / −9.90 dB | 160.8 ms / +1.25 dB / **4.99** | 0 | `20261226_16979660-5757-4c52-993b-0ad82644ab13` |
| `ta-IN` | Tamil | 155.8 ms | 135.8 ms / −9.00 dB | 135.2 ms / +0.39 dB / 7.21 | 0 | `20261226_e0db374a-0f5e-4ab8-b361-78c4b9d659a0` |
| `te-IN` | Telugu | 149.0 ms | 142.3 ms / −9.90 dB | 137.8 ms / +1.88 dB / 6.07 | 0 | `20261226_46b70a17-6012-4f4a-8bef-b31e5b581e8e` |
| `kn-IN` | Kannada | 135.8 ms | 138.0 ms / **−12.76 dB** | 139.0 ms / +2.11 dB / 6.11 | 0 | `20261226_52d2e9c2-e075-4367-b7b9-1faae8470937` |
| `ml-IN` | Malayalam | 151.6 ms | 133.3 ms / −10.30 dB | 172.6 ms / −0.03 dB / 7.06 | 0 | `20261226_7a4f1deb-26bb-4dff-8ce0-10a465e13ad2` |
| `mr-IN` | Devanagari | 186.5 ms | 136.5 ms / **−6.83 dB** | 142.1 ms / +0.68 dB / 7.14 | **4** (Flash) | `20261226_b274ed79-65cf-4067-a9dd-75ba842dd2d5` |
| `gu-IN` | Gujarati | 185.8 ms | 141.0 ms / −11.67 dB | 141.2 ms / +0.72 dB / 7.01 | 0 | `20261226_33d7f5f1-a62d-4f30-af11-08e5f9da9f13` |
| `pa-IN` | Gurmukhi | 189.8 ms | 131.6 ms / −8.92 dB | 208.2 ms / +1.02 dB / 7.57 | 0 | `20261226_c3709adb-5d7e-4275-b0ea-229f948c55cd` |
| `od-IN` | Odia | 186.0 ms | 188.3 ms / **−4.70 dB** | 156.5 ms / +0.87 dB / 6.48 | 0 | `20261226_bba095bd-3888-4237-8a45-2171213faeb8` |

---

## Live 12-Turn Hindi Memory Session (`2026-12-27 09:47–09:57 UTC`, `aparna_hi_customer`)

- **Context:** Natural multi-turn storytelling session (childhood school memories, Chhath Puja, grandparents, 1990) across **12 turns**, **36 live TTS streams** (`14` Flash, `22` Pro), and **10 `saaras:v4` STT uploads**.
- **Reliability & playback wins:** **`gaps=0ms` on 12/12 turns**, `0` API errors, `0` `x-tts-warnings` (`warn=[]` on all 36 segments), `0` gender slips, `0` hostile responses (de-escalation kept replies empathetic even when Prism flagged childhood annoyance as `angry=2.13` on `f268918712`/`3f50dea81a`).
- **End-to-end latency summary:**
  - **Perceived TTFA:** `669 ms` p50 / `789 ms` p95 (`557–835 ms`)
  - **`bulbul:v4-flash` TTFA:** `227 ms` p50 / `736 ms` p95 (max `1612 ms`)
  - **`bulbul:v4-pro` TTFA:** `253 ms` p50 / `278 ms` p95 (max **`283 ms`** across all 22 Pro segments)
  - **`sarvam-prism`:** `108 ms` p50 / `198 ms` p95 (`80–219 ms`)
  - **`sarvam-105b`:** `306 ms` p50 / `441 ms` p95 (`234–451 ms`)
  - **`saaras:v4` STT:** `644 ms` p50 / `858 ms` p95 (`255–860 ms`)
  - **Pro runway margin:** `+5142 ms` to `+8378 ms` (median `+6224 ms`)
- **Fixes verified live from prior sessions:**
  - Empty-LLM fallback fired cleanly on `e95b18d610` (`09:52:38.146`), speaking a polite Flash apology in `644 ms` instead of dead silence.
  - Base64 padding log fix confirmed on `3f50dea81a` `pro_beat_1` (`20261227_483a1f66-5469-47eb-a47c-101807d9fac2`), which logged `first_pcm bytes=8942` (even).

### Finding 21 — `bulbul:v4-pro` `<happy>` clips silently *without* `[LAUGH]` (`warn=[]`) + 3rd Flash `1.6s` tail spike
- **`9 / 36` (25.0%)** segments required client-side `-1.0 dBTP` limiting, and **`2` plain `<happy>` Pro segments hit `0.0 dBFS` with `warn=[]` and no `[LAUGH]`**:
  - `8bee9211c4` `pro_beat_2` (`20261227_1b6cdc4b-120b-48c7-9bf6-09e1fd25b0e6`): `dur=7.36s`, `rms=-17.33 dB`, **`peak=0.0 dB`, `clip=5`**, `warn=[]`
  - `7791014d41` `pro_beat_1` (`20261227_f376247a-dab8-4c9d-ac0d-bc1aa8304c5f`): `dur=5.84s`, `rms=-16.67 dB`, **`peak=0.0 dB`, `clip=4`**, `warn=[]`
- **3rd verified `bulbul:v4-flash` `1.6s` TTFA tail spike:**
  - `b7171aded3` `flash_continuation` #3 (`20261227_8b61696b-aa63-4b7f-9287-0bbfcd1cc505`): **`ttfa=1612 ms`, `first_byte=1517 ms`, `total=1893 ms`** for `3.44s` audio (~7× Flash's `227 ms` median), while `bulbul:v4-pro` never exceeded `283 ms`.
- **Loudness transitions observed:** `a6921389b0` dropped **`4.31 dB`** from Flash (`-14.72 dB`) to neutral Pro (`-19.03 dB`), and `0db87615ae` dropped **`11.49 dB`** into `<whisper>` (`-17.87` → `-29.36 dB`, `20261227_650a76a6-61b0-4736-88f5-db90ad0e608a`).

### Finding 22 — `saaras:v4` (`hi-IN`) Chhath Puja homophone (`सूप` → `"soup"`) & 4× storytelling 28s truncations
- **Cultural homophone error (`20261227_e69a3e42-d9d9-4196-94cf-134d3b7ef6b4`):** During a Chhath Puja story, **`"सूप"`** (the bamboo winnowing tray, *soop*) was transcribed as English **`"soup"`** — causing `105B` to reply **`"वह स्वादिष्ट soup"`** (*"that delicious soup"*). When the user corrected it next turn (`20261227_2a9cfe3f-0c12-44ec-b148-d61d2ba48335`), STT garbled the correction into `"टुंगा"`.
- **4 / 10 utterances hit our `28s` auto-stop** (`09:47:27`, `09:51:56`, `09:53:35`, `09:56:00`), preventing `saaras:v4` HTTP 400 errors but cutting heartfelt stories mid-sentence (`"यदि मैं..."`, `"हम लोग तो खुशी से..."`). Strong UX signal for streaming/chunked STT on storytelling flows.

### Finding 23 — `sarvam-105b` empty retry, empty `<happy></happy>` wrapper, & false cross-day memory claim
- **2nd reproducible empty completion (`e95b18d610`, `234.2 ms`, `hist=12`):** Returned empty even after 1× retry on noisy ASR (`"ए soup, वो दूसरा चीज़ बोल दी टुंगा"`). Caught cleanly by `llm_empty_fallback`.
- **Empty `<happy></happy>` wrapper (`7791014d41`, `pro_beat_2`, `20261227_1ea10926-7c02-4764-bccf-53522f627f5c`):** `"<happy></happy> उन मीठी यादों को संजोकर रखना बहुत सुकून भरा है।"` — `bulbul:v4-pro` handled it cleanly (`warn=[]`, `clip=0`). Now stripped automatically in `vanistream/compiler.py` (`normalize_text()`), alongside trimming leading whitespace in `_balance_tags()`.
- **False cross-day memory claim (`d30de9c263` → `b7171aded3`):** Asked *"क्या आपने कल की हर बात सजोकर रखी है?"*, `105B` promised *"मैंने आपकी हर एक याद को बहुत ध्यान से सहेज कर रखा है"* and then reframed a message from **7 minutes earlier in the same session** (`09:50`) as **"कल" (yesterday)**. Fixed via explicit session-only memory rule in `vanistream/sarvam_client.py`.
- **Duplicate-input memory bloat:** Rapid consecutive identical submissions (`f268918712` → `3f50dea81a`, `0db87615ae` → `ba7e973db0`) pushed duplicates into `chatHistory`. Fixed in `web/index.html` by deduplicating consecutive identical user prompts while still allowing audio replay.

---

## Live 22-Turn Multilingual Cultural Session (`2026-12-27 10:08–10:18 UTC`, `aparna_hi_customer`)

- **Context:** Rapid code-switching across **Hindi, Bengali, Gujarati, Rajasthani, Punjabi (`pa-IN`), and Marathi (`mr-IN`)** — **22 turns**, **59 TTS segments** (`54` live uncached, `5` cached), **24 `saaras:v4` STT calls**.
- **Reliability & playback wins:** **`gaps=0ms` on 22/22 turns**, `0` API errors, `warn=[]` on all 59 segments. `saaras:v4` auto-detected `gu-IN`, `bn-IN`, `pa-IN`, and `en-IN` accurately.
- **Latency summary:**
  - **Perceived TTFA (19 non-fallback turns):** `611 ms` p50 / `729 ms` p95 (max `1131 ms` due to a `514.3 ms` Prism spike on `76fdabed01`)
  - **`sarvam-prism`:** `81.3 ms` p50 / `158.5 ms` p95 (max `514.3 ms`)
  - **`sarvam-105b` (non-fallback):** `329 ms` p50 / `403 ms` p95 (`251–409 ms`)
  - **`saaras:v4` STT (`24` calls):** `388 ms` p50 / `796 ms` p95
  - **Pro runway margin:** `+3816 ms` to `+6975 ms` (median `+4818 ms`)

### Finding 24 — `sarvam-105b` 4-script Unicode chimera & mid-word script fusion (`c5a34bcddd`)
- **4 Indic scripts in ONE sentence (`opener`, `20261227_d02e7087-27aa-4dfd-a420-c93fa40b6846`):**
  - `আপনার এই স্বপ্ন সত্যি হওয়ার কথা শুনে મારું ହୃଦୟ আনন্দে ತುಂಬি উঠেছে।`
  - Contains **Bengali + Gujarati (`મારું`) + Odia (`ହୃଦୟ`) + Kannada/Bengali fused inside one token (`ತುಂಬি`)**!
- **Mid-word script splice & wrong film credit (`pro_beat_2`, `20261227_281b6721-b352-4db8-8ab0-42519136e886`):**
  - `দিলওয়ালে दुल्हनিয়া লে जायेंगे` — `दुल्हनিয়া` splices **Devanagari + Bengali** in one word; also misidentified *"আমার স্বপ্ন যে সত্যি হলো আজ"* (from the 1981 Bengali film ***Anusandhan***, Kishore Kumar & Lata Mangeshkar) as ***Dilwale Dulhania Le Jayenge***.
- **Positive TTS resilience:** Both `bulbul:v4-flash` (`552 ms`, `clip=0`, `warn=[]`) and `bulbul:v4-pro` synthesized this 4-script chimera with zero errors or warnings.
- **VaniStream mitigation:** Added `detect_mixed_indic_scripts()` warning in `vanistream/languages.py` + `vanistream/orchestrator.py` and strengthened script-lock + song/movie credit honesty rules in `vanistream/sarvam_client.py`.

### Finding 25 — Sticky-history language-switch lag (`pa-IN → mr-IN`) & 3 more empty `105B` turns
- **Sticky language lag (`f7f41dcd89` → `c7db26986a` → `cbb3ffe27b`):** After switching `#langSelect` from `pa-IN` to **`mr-IN (Marathi)`** at `10:17:44`, `105B` kept replying in **Punjabi (Gurmukhi)** for **3 consecutive turns** (`hist=12`), even transliterating `"Jevan Jhalaki"` → `"ਜੀਵੇਨ ਝਲਾਕੀ"` and blending Rajasthani `"मूँ"` into Punjabi `"ਮੂੰਹ"` (*"face/mouth"*). Only switched to clean Marathi on turn 4 (`69e7914817`) when explicitly asked *"मराठी में बोलिए"*.
- **Bonus TTS win:** `bulbul:v4-flash` synthesized Gurmukhi Punjabi cleanly even with `language_code="mr-IN"` (`req=20261227_b1496fa7-99cd-4f9d-902f-c6f911aea88c`, `5.68s`, `clip=0`, `warn=[]`).
- **3 more empty `sarvam-105b` completions (`5` total across 2 days):** `697329af57` (`253.3 ms`), `7c457a360e` (`213.7 ms`), and `7913b0cbe5` (`210.8 ms`). `697329af57` and `7c457a360e` served the Hindi fallback from cache in **`1 ms`** (`293–347 ms` perceived TTFA). On `7913b0cbe5` (`mr-IN`), our old fallback spoke English — now fixed with localized fallbacks for all 10 Indian languages (`EMPTY_FALLBACK_BY_LANG`) and automatic `chatHistory` reset on language switch in `web/index.html`.

### Finding 26 — `4` more silent `0.0 dBFS` clips (`warn=[]`), incl. neutral Pro & Gujarati Pro
- **`11 / 54` (20.4%)** uncached segments triggered client-side `-1.0 dBTP` limiting, and **`4 / 54` (7.4%)** hit `0.0 dBFS` with `warn=[]`:
  - `199fd78d19` `pro_beat_1` (`20261227_a238385e-ed0e-4234-9628-418e2013055f`, Pro `<happy>`, `6.32s`): `peak=-0.0 dB`, **`clip=1`**, `warn=[]`
  - `69406f6a06` `flash_opener` (`20261227_9a7aca59-017e-4a6a-91fa-d3276a882400`, Flash neutral, `6.16s`): `peak=0.0 dB`, **`clip=1`**, `warn=[]`
  - `76fdabed01` `pro_beat_2` (`20261227_b7e8a635-85f1-4a28-ba19-8d33d7ef3c68`, **Pro neutral**, `3.36s`): `peak=0.0 dB`, **`clip=1`**, `warn=[]`
  - `a1f72f700f` `pro_expressive` (`20261227_1fab0c23-a65c-4b05-a309-8dd5f57eda33`, **Gujarati Pro neutral**, `7.04s`): `peak=0.0 dB`, **`clip=2`**, `warn=[]`
- **Other regional STT notes:** Under `hi-IN`, Marathi *"जेवण झालं का?"* took 4 attempts (`"Jevan Jhalaki."`, `"J1 झाला की।"`, `"जेबन झाला की।"`, `"झेवन झाला की।"`), and Rajasthani *"मोटियार ने देखकर"* flipped to *"मोटियार न देखकर"* (`126830b17e`), triggering safety boilerplate (*"पुलिस से तुरंत संपर्क करें"*). *(Note: `e00bcd2c07` still showed `<happy></happy>` because local client hadn't pulled `0c074a5` yet.)*

---

### Finding 27 — 7-turn *"Money does not grow on trees"* gauntlet: `hi-IN` vs `bn-IN` A/B, Urdu TTS win, & Bhojpuri→Maithili blend (`2026-12-27 10:21–10:25 UTC`)
- **Cleanest live run yet:** **7 turns · 19 TTS segments · 7 `saaras:v4` STT calls**, **`gaps=0ms` on 7/7**, **`0 / 19` hard `0.0 dBFS` clips** (`3 / 19` limited at `-1.0 dBTP`), `0` errors, `0` empty LLM turns, `0` warnings.
- **Latency:** Perceived TTFA **`564 ms` p50 / `625 ms` p95** (`478–632 ms`) · Prism `82.8 ms` p50 · `105B` `299 ms` p50 · `saaras:v4` `332 ms` p50 · Pro runway `+5745 / +5796 ms`.
- **Textbook `saaras:v4` auto-language A/B (`a6b30eed00` vs `295893e13d`):**
  - Same Bengali–Hindi code-mix detected as `hi-IN` (`20261227_8d18a0e7-f205-4abd-9fe9-8f264939073e`): *"পয়সা গাছে হবে না"* → `"पौशा गाछी होगे ना?"` (`105B` invented a place called `"पौशा गाछी"`).
  - Detected as `bn-IN` (`20261227_3e34eac9-f21c-4fc0-96fe-9323b0e3ef1b`): nailed `"গাছে পয়সা ওগে না"` (`105B` immediately understood `"पेड़ पर पैसे नहीं उगते"`).
- **Urdu (`Perso-Arabic`) cross-script TTS win + splitter fix (`f08c8bafd4`):** `bulbul:v4-flash` synthesized `162` chars of pure Urdu cleanly under `hi-IN` (`20261227_b649352e-5143-418d-abaa-f59d516307be`, `11.52s`, `14.06 ch/s`, `clip=0`, `warn=[]`). Fixed `SENTENCE_SPLIT_RE` in `vanistream/compiler.py` to split on Urdu `۔` (`U+06D4`) and `؟` (`U+061F`).
- **Bhojpuri → Maithili dialect blend (`8cc8ae5992`):** Asked to *"Speak in Bhojpuri"*, `105B` mixed Maithili (`"छै"`, `"अहाँ के"`, `"करै लेल तैयार छी"`) into Bhojpuri (`"नइखे"`, `"बताउ, कउन सलाह चाही?"`).
- **Clean post-reset Bengali (`e31127dd9a`):** `0` script-mixing after chat reset (confirming `0fdc023`'s auto-reset fix).

---

### Finding 28 — `0 / 4` English-translation compliance under sticky Bengali history + Bengali Flash `clip=3` (`2026-12-27 10:28–10:30 UTC`)
- **Context:** **4 turns · 17 TTS segments** (`16` live, `1` cache hit at `1 ms` on `9f34d0b6a3`) · **5 `saaras:v4` STT calls**, **`gaps=0ms` on 4/4 turns**, `warn=[]` on all 17 segments, perceived TTFA **`577–702 ms`**.
- **Instruction-following failure (`0 / 4` English compliance):** Every turn explicitly asked for **English**, yet `sarvam-105b-conversations` answered in **Bengali** 4/4 times:
  - `7502a9ed31`: *"English-এ translate করনা হ্যায়"* → Bengali reply (also emitted `<whisper></whisper>` on pre-`0c074a5` client)
  - `0a2ca24097`: *"Explain in English."* → Bengali reply
  - `15ae92a06d` *(Hindi input!)*: *"आपको English में translate करना होगा"* → promised in **Bengali** *"আমি ইংরেজিতে অনুবাদ করে দেব"* ("I will translate into English") and gave **Bengali**
  - `9f34d0b6a3` *(Hindi input!)*: *"इसको आप English में translate कीजिए"* → promised in **Bengali** *"আমি ইংরেজিতে অনুবাদ করে দিচ্ছি"* and translated into **Bengali** (`তুমি কেমন আছো?`, `আমি ভালো আছি।`, `আপনি আমার বাড়িতে আসবেন।`)
- **Takeaway for Sarvam team:** Once several Bengali turns sit in `history` (`hist=8..12`), `105B` treats language momentum as stronger than explicit user translation requests — even contradicting itself in the same sentence. Tightened VaniStream's prompt in `vanistream/sarvam_client.py` with an explicit `URGENT TURN OVERRIDE` when the user asks to translate/explain/speak in English.
- **New Bengali `bulbul:v4-flash` silent `0.0 dBFS` clip (`warn=[]`) + `[SIGH]` peak (`3 / 16` limited):**
  - `15ae92a06d` `flash_opener` (`20261227_e11a6fad-637d-4d02-9e1c-e158add7ea51`, Bengali Flash neutral, `4.88s`): `rms=-18.71 dB`, **`peak=0.0 dB`, `clip=3`**, `warn=[]`
  - `7502a9ed31` `pro_beat_3` (`20261227_fced6566-e456-4707-a875-e3049ccd5ab2`, Bengali Pro `[SIGH]`, `5.68s`): `rms=-18.06 dB`, **`peak=-0.1 dB`**, `warn=[]` (echoes Finding 11)
  - `7502a9ed31` `flash_opener` (`20261227_d063a2a1-3453-4598-bc65-509a527e2cdd`, Bengali Flash): `peak=-0.6 dB`
- **Positive TTS + trilingual STT signals:** `9f34d0b6a3` cleanly synthesized English `"How are you?"` (`20261227_4ea40835-1726-480f-a888-13dcc2861034`, `0.72s`, `16.67 ch/s`) inside a Bengali turn. Under `bn-IN`, `saaras:v4` transcribed trilingual (`hi+en+bn`) speech phonetically in Bengali script (`20261227_cba23c91-578f-4b5f-8c38-81b6487e1b65`), and `105B` still understood the intent.

---

### Finding 29 — `sarvam-105b` fake-translation failure at `hist=0` even with `URGENT TURN OVERRIDE` (`647d52a5f1`, `2026-12-27 10:36 UTC`)
- **Context:** Fresh restart (`hist=0`, `cache_hit_rate=0%`, `fc4c7a9` active — `explicit_en` matched `"Explain कीजिए English"`).
- **Failure observed:** Even with `URGENT TURN OVERRIDE` at the top of the system prompt, `105B` (`463.9 ms`):
  1. Opened in **Hindi** (`"मैं आपकी बात समझ गई हूँ…"`)
  2. Announced ***"ये रहे आपके वाक्य अंग्रेजी में:"*** (*"Here are your sentences in English:"*)
  3. **Parroted the 2 Hindi sentences untranslated** (`"मुझे यह काम पसंद है।"`, `"क्या तुमने उसे देखा?"`, `req=20261227_ebdaa94e-312d-4fa3-93f6-544b4572216b` & `20261227_2221028c-8b7a-4f70-bd00-9c037651463c`)
  4. Echoed the 3 already-English sentences verbatim (`"This is not right."`, `"Let us understand this."`, `"Can I sit here?"`)
  5. Falsely claimed: ***"मैंने इन्हें सीधे अंग्रेजी में लिख दिया है।"*** (*"I have written these directly in English."*)
- **Root cause & fix:** Even with an English override line, the system prompt still contained ~15 Devanagari priming tokens (`'बता रही हूँ'`, `'वाणी जी'`, `'बुलबुल'`, `'जी बिल्कुल'`, `'सुनिए'`, `'विस्तार से बताती हूँ'`, `'कल'`), which combined with Devanagari user text kept `105B` locked in Hindi. Updated `vanistream/sarvam_client.py` to swap to a **zero-Devanagari pure-English system prompt** when `explicit_en` triggers (also matching ASR synonyms `'transfer'`/`'convert'`).
- **Systems / TTS scorecard (clean):** **7 segments · `17.36s` audio in `1803 ms` (`9.6×` real-time)**, **`gaps=0ms`**, **`0 / 7` hard clips**, **`0 / 7` limited** (peaks `-6.7` to `-1.4 dB`), `warn=[]` on all 7. `perceived_ttfa=960ms` (`Prism 280.3ms + 105B 463.9ms + Flash 208ms`).
- **Live fix verification (`2026-12-27 10:41–10:44 UTC`, `a9c942e` pulled):**
  - `99c0beb6e2` (`520 ms` TTFA, `gaps=0ms`): translated Hindi `"तुम्हारा नाम क्या है?"` → `"What is your name?"` cleanly in English!
  - `1939051133` (`642 ms` TTFA, `gaps=0ms`): translated **both Hindi and Bengali-in-Devanagari** (`"तोमा नाम की"`) → `"What is your name?"` cleanly in English (`cache` hit `"in English."` in `1 ms`).
  - **Follow-up VaniStream fix caught on `17c56732de` (`51.92s` audio in `1792 ms` = `29×` real-time, `0` hard clips):** Asking for `"English, हिंदी और बंगाली"` triggered the pure-English-only lock too greedily, so `105B` explained Hindi & Bengali *in English*. Added `multi_lang_translate` branch in `vanistream/sarvam_client.py` requiring each requested language in its own native script.

---

### Finding 30 — Multi-language single-call `105B` puts Devanagari under `English:` + worst `2018 ms` Flash tail spike (`2026-12-27 10:48–10:49 UTC`)
- **Context:** **2 turns (`4d268540d6`, `2ca954c2d5`) · 11 TTS segments (`gaps=0ms`, `warn=[]`)** running `f8e3ca6` (`WARN [script_mix]` fired cleanly on both turns).
- **`English:` emitted Devanagari both times (while Hindi & Bengali were accurate!):**
  - `4d268540d6` (`20261227_ec68f96c-9829-493b-b5f4-3c3e9a3da841`): **`English: ट्विंकल ट्विंकल लिटिल स्टार, हाउ आई वंडर व्हाट यू आर।`** (transliterated English into Devanagari!), while `Bengali:` and `Hindi:` were crisp native scripts.
  - `2ca954c2d5` (`20261227_9ac64330-f951-45aa-927c-8c5263f74cd4`): **`English: माँ, मुझे बल और अटल ज्ञान दो, हमेशा अपनी शरण में रखो।`** (pure Hindi under `English:`!), while `Bengali:` was poetic, accurate Bengali.
- **Architectural fix:** Replaced single overloaded multi-language `105B` call with **parallel single-target `asyncio.gather()` fan-out** inside `SarvamClient.compose_two_beat_reply()` — each requested language gets its own history-free, script-locked prompt (`Latin`, `Devanagari`, `Bengali`, etc.) in ~1× wall-clock latency!
- **4th verified — and NEW WORST — `bulbul:v4-flash` TTFA tail spike (`2018 ms`!):**
  - `2ca954c2d5` `flash_continuation` #2 (`20261227_b77ce93a-4fdc-4ed5-9369-a0bdae187e5b`, `3.52s`): **`ttfa=2018 ms`, `first_byte=1835 ms`, `total=2258 ms`** (~9× normal Flash median); `gaps=0ms` still held.
- **Another Bengali `bulbul:v4-flash` silent `0.0 dBFS` clip (`warn=[]`):**
  - `4d268540d6` `flash_continuation` #2 (`20261227_38b931cd-47fd-464c-b2b1-6125d32a52c3`, `5.52s`): `rms=-17.65 dB`, **`peak=-0.0 dB`, `clip=1`**, `warn=[]`.
  - Plus `2ca954c2d5` `flash_continuation` #4 (`20261227_783fc5ff-d4f7-4a89-bd12-74954a9b1866`): `peak=-0.8 dB`.
- **Minor `saaras:v4` poem slip (`20261227_4444a544-5f47-4b4b-8304-5a5a34f8d112`):** `"रखे सदा माँ तेरी आन"` → `"रखे सदा माँ तेरी यान"`.

---

### Finding 31 — Parallel fan-out verified, first `1486 ms` Pro tail spike masked by Flash runway & 3rd consecutive Bengali Flash `0.0 dBFS` clip (`2026-12-27 10:53–10:58 UTC`)
- **Context:** **4 turns · 21 TTS segments · `144.64s` total audio** running `da60a6e` (**`gaps=0ms` on 4/4 turns**, `warn=[]` on all 21 segments).
- **Parallel single-target `asyncio.gather()` fan-out verified live (`da60a6e`):**
  - `df084e0044`: `538 ms` perceived TTFA, `292.9 ms` parallel `105B`, pure `English:` / `Bengali:` / `Hindi:` scripts, `6` segs, `41.52s` audio in `2030 ms` (`20.5×` RT), `2` limited (`-0.5`, `-0.4 dB`), `0` hard clips.
  - `2c6d735656`: `595 ms` perceived TTFA, `313.8 ms` parallel `105B`, pure 4-script `English:` / `Bengali:` / `Gujarati:` / `Hindi:`, `8` segs, `66.56s` audio in `2174 ms` (`30.6×` RT), `4` limited (`-0.9`, `-0.9`, `-0.5`, `-0.4 dB`), `0` hard clips.
  - `2f4c4ed522`: `570 ms` perceived TTFA, `303.3 ms` `105B`, `4` segs, `25.92s` audio in `1586 ms` (`16.3×` RT), `2` limited (`-0.4`, `0.0 dB`).
  - `33434dc0cd`: `522 ms` perceived TTFA, `270.1 ms` `105B`, `3` segs, `10.64s` audio in `2152 ms` (`4.9×` RT), `0` limited, `0` hard clips.
- **First verified `bulbul:v4-pro` `1.48s` TTFA tail spike — hidden cleanly by Flash runway (`33434dc0cd`):**
  - `pro_beat_1` (`20261227_0bfc6772-269d-4b28-80ea-0249e4a4f7fd`, neutral Pro, `4.24s`): **`ttfa=1486 ms`, `first_byte=1404 ms`, `total=1767 ms`**, **`runway=+2688ms`**.
  - Flash opener (`20261227_f289ef8a-1135-4408-b42d-7257893f82cf`, `4.00s`, `ttfa=176 ms`) absorbed the entire `1.49s` Pro spike with **`gaps=0ms`** — textbook live proof of VaniStream's Flash-runway architecture!
- **3rd consecutive session with Bengali `bulbul:v4-flash` silent `0.0 dBFS` clipping (`warn=[]`):**
  - **`8 / 21` (38.1%)** segments required client-side `-1.0 dBTP` limiting.
  - `2f4c4ed522` Bengali Flash (`20261227_d3706506-629c-44c0-8e36-8cd45a2bff1e`, `5.92s`): `rms=-18.38 dB`, **`peak=0.0 dB`, `clip=4`**, `warn=[]` (joining Bengali Flash `clip=3` in Finding 28 and `clip=1` in Finding 30).
- **VaniStream target-language extractor upgrade (`extract_target_languages()`):** Whole-sentence scanning matched source-language mentions (producing extra target columns on `df084e0044`, `2c6d735656`, `2f4c4ed522`) and let single-target Bengali (`33434dc0cd`) fall through to Hindi. Replaced in `vanistream/sarvam_client.py` with a clause-aware target extractor that skips source mentions, honors exclusive cues (*"सिर्फ X में"*), drops sticky chat history on single-target turns, and generalizes strict single-script prompting across all 13 languages.

---

### Finding 32 — Live Railway production telemetry (55 turns · 126 `request_id`s): region latency drop, `keepalive_expiry=5s` cold-TLS tax, 3× `bn-IN` empty-105B streak & `<whisper>` `peak_clipping` (`2026-12-27`)
- **Context:** **2 PII-redacted production batches** on `vanistream-production.up.railway.app` (**`55` total turns · `126` Sarvam `request_id`s** across `hi-IN` `33`, `bn-IN` `15`, `od-IN` `4`, `pa-IN` `3`): **`breaker: closed` (`0` trips)**, **100% `user_text` SHA-256 redacted**, **`warn=[]` on all 55 turns**, **`runway_margin_ms` positive on 25/25 Pro turns (`+1175.4` to `+8295.2 ms`)**.
- **Cross-region before/after latency drop (Batch 1 `25` turns → Batch 2 `30` turns):**
  - Perceived TTFA p50/p95: **`1082.2 / 1708.1 ms` → `662.7 / 887.6 ms`** (**−38.8% / −48.0%**).
  - Pro backend TTFA p50/p95: **`583.1 / 658.1 ms` → `302.4 / 391.5 ms`** (**−48.1% / −40.5%**).
  - Prism warm/cold p50: **`199.2 / 472.0 ms` → `119.4 / 288.4 ms`**; Sarvam 105B p50: **`372.5 → 295.1 ms`**; Flash live p50: **`315.3 → 217.9 ms`**.
  - Cache hit rate climbed **`7.8%` → `12.3%`** (`6` turns / `18` segment hits, `322–351 ms` perceived TTFA on cached `bn-IN` turns).
- **VaniStream root cause fixed (`httpx` default `keepalive_expiry=5.0s`):** Prism remained sharply bimodal in both batches — Batch 1: `199.2 ms` (`n=7`) vs `472.0 ms` (`n=18`, **`+272.8 ms`**); Batch 2: `119.4 ms` (`n=19`) vs `288.4 ms` (`n=11`, **`+169.0 ms`**) — because `httpx.AsyncClient` dropped idle TLS sockets after 5 seconds. Configured explicit `httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=60.0)` in `vanistream/sarvam_client.py`.
- **`6` more empty `sarvam-105b-conversations` completions (`11` total observed across all sessions; zero crashes via localized fallback):**
  - Batch 1 (`hi-IN`, `1/25`): `98906382eb` (`20261227_82089a28-c6d2-40d1-8503-f686c9ee7b70`, `20261227_309d0eb3-be8a-43de-b1ed-02f266bd9a17`).
  - Batch 2 (`5/30 = 16.7%`): **`3` straight hits on the same 230-char `bn-IN` prompt** (`7f10569c33`: `20261227_71cc7b06-07b4-432d-bcb3-fd04f8334b2b`, `20261227_0bf9ed24-369d-4a0d-98f0-e5f8ed6ebf5f`; `195dde875b` & `497933667a` served cached fallback in **`1.0 ms`**!) before attempt 4 (`8cc0ac7c46`) succeeded, plus `od-IN` `1d94a0cad4` (`20261227_0afde9ae-583e-4822-996e-953706e92f07`, `20261227_98e2db92-3790-494a-bace-2d7d79d69af2`) and `hi-IN` `bd0287eed2` (`20261227_6a032d27-7723-499a-9d71-fe515370f622`, `20261227_4622bf48-e458-4310-93d3-38c4a9528e4f`).
- **`3` silent `peak_clipping` anomalies in Batch 2 (`warn=[]` on all 3, incl. `<whisper>` & 4th straight `bn-IN` Flash session):**
  - `bn-IN` Flash: `80bb06ac73` (`20261227_c868e07f-20b2-4f52-9748-51a824260b5c`, `20261227_916ec837-8257-41a5-ad4f-341e5fd4f110`, `20261227_250c1c7f-9c98-4071-a8f1-3da6bc310070`).
  - `hi-IN` neutral Pro: `c21a757bd3` (`20261227_37d107af-3226-433b-9e4e-8e3cb7605c30`, `20261227_3c84fb7f-c7dc-4e53-a8ae-92e3a06bfe20`).
  - `hi-IN` `<whisper>` Pro: `1060448fc5` (`20261227_f50a1c4a-56c0-4d06-9d7d-5dfef98cdcf9`, `20261227_3b422389-2791-4bae-9b36-e13a217e1f41`).
- **2 more `bulbul:v4-flash` TTFA tail spikes + 2 clean barge-in cancels:**
  - `pa-IN` Flash (`b8584d1b24`): **`1115.8 ms`** (`20261227_7bd75376-a66d-4b9c-a358-abaa8d778835`).
  - `hi-IN` Flash (`e36d23392e`): **`1657.5 ms`** (`20261227_977e483e-327f-4681-9eea-b057fe4ac32f` — **7.6×** Batch 2's `217.9 ms` median; Pro hit cache in `1.0 ms`).
  - Barge-in cancels verified live in Batch 1: `7ffb816f5c` (`pa-IN`) and `72c67a81e3` (`hi-IN`); Direct Script turn `9607d30188` (`llm_latency_ms=0.0`) hit `521.5 ms`.

---

### Finding 33 — 180-turn live Railway telemetry (`2026-12-28`): sentence-level fan-out, untagged Pro waste, `en-IN` Flash clipping & `1.88s` Flash spike
- **Context:** **180 PII-redacted turns across 10 unique users** on `vanistream-production.up.railway.app` (`hi-IN`, `en-IN`, `bn-IN`, `ml-IN`):
  - Perceived TTFA p50/p95: **`669.8 / 991.7 ms`** · Pro backend TTFA p50/p95: **`206.3 / 450.4 ms`** · **`breaker: closed` (`0` trips)** · **`degraded_fallbacks: 0`** · **`warn=[]` on all 180 turns**.
  - Positive `runway_margin_ms` on every Pro turn (**`+2481.4` to `+5350.2 ms`**).
  - Cache saturation: `500/500` entries (`101.8 MB`, `75` evictions, `2.15%` hit rate).
- **2 VaniStream optimizations exposed & fixed:**
  1. **Unpacked sentence fan-out (`vanistream/compiler.py`):** `split_flash_and_pro_beats()` emitted one `CompiledChunk` per sentence instead of packing compatible adjacent sentences up to `480` chars — causing up to **17 TTS calls in one turn** (`64b77140ec`) and premature LRU cache eviction (`557` lookups across `180` turns). Added `pack_beats()` to merge adjacent untagged or same-emotion sentences up to `max_pro_chars` while keeping distinct emotions isolated.
  2. **Tagless Pro routing waste (`vanistream/orchestrator.py`):** **7 / 10 Pro-routed turns** (`23a7af8bb8`, `881d2911f6`, `1c8b14547c`, `aafbaaad2a`, `5888ec1cd4`, `2f480c3120`, `849535f08e`) had `tags_used=[]` (especially de-escalated `angry` turns where 105B avoids `<angry>`/`<shout>`), yet still called `bulbul:v4-pro`. Untagged beats now demote to packed `flash_continuation`.
- **Additional Sarvam API telemetry (`warnings: []` on all):**
  - **28 / 180 turns (`15.6%`) flagged `peak_clipping`**, including **`en-IN` Flash** (`695b146cb7`, `4479514d29`, `8e300989bd`, `ff83d9b998`, double-clip `7255f60d0c`: `20261227_af61abbf-a541-4439-98f9-01cfe881943e`, `20261227_d2274937-a1fa-4127-8999-9041c4b55450`, `20261227_4a980302-db29-45f2-849a-538be2790ab1`), **`hi-IN` Flash** (`614a6adafe`, `64b77140ec`, `08b35ab308`, `76edca92b9`, `77979e6a89`, `bdeb2efae6`, `27902c561c`, `2515b2704b`), and **`hi-IN` Pro `<happy>`** (`c77f298da4`: `20261228_7a99a106-56f7-47d9-b09c-55cb7452c7ec`; `175a068264`: `20261228_09bd8adc-cb53-460d-9b00-5eaa742cee14`).
  - **Tail latency spikes:** `bulbul:v4-flash` **`1883.0 ms`** TTFA (`aab61c7df8`: `20261228_7fa150d9-665e-4d3b-bc48-e5b4853e18f6`, `perceived_ttfa=2418.0 ms`); `sarvam-105b` **`1631.4 ms`** (`378d018d7c`: `20261228_e3c0ade7-9fd3-4e0c-bc08-38759e6f2ea3`); `sarvam-prism` **`644.5 ms`** (`2a9bd00386`: `20261228_24caaf52-3ec9-44bf-ad92-9c666e92b44f`); and **`9 / 10` Pro turns** rescued via `emotion_score_rescue` (`noul` `0.087–0.431`) with only `5888ec1cd4` (`0.6957`) crossing `0.55`. Added `llm_attempts` / `llm_retry_turns` telemetry to track retry overhead on Indic JSON-mode turns (`0%` fallbacks after retry/plain-text hardening).

---

### Finding 34 — Mid-conversation language switch from Hindi stays stuck in Hindi on `sarvam-105b-conversations` (`2026-12-28`)
- **Model:** `sarvam-105b-conversations`
- **Observation:** When a session starts in `hi-IN` (so `messages` contains prior Devanagari `user`/`assistant` turns) and the user switches language midway (either by changing the UI language selector to `bn-IN`/`en-IN`/`ta-IN` or writing in another script), `sarvam-105b-conversations` keeps replying in Hindi/Devanagari despite top-level `system` instructions.
- **Root causes identified:**
  1. In-context imitation of earlier Devanagari `user`/`assistant` turns overrides the `system` prompt's `CRITICAL LANGUAGE & SCRIPT LOCK` once conversation history grows.
  2. Shared `system_prompt` rules injected Devanagari examples (`'बता रही हूँ'`, `'जी बिल्कुल'`, `'वाणी जी'`) even when `language_code` had been switched away from `hi-IN`.
  3. Conversational `"Reply in English."` / `"Speak in Hindi."` requests must follow the current turn without accidentally tripping multi-language translation mode and dropping chat history.
- **VaniStream layered fix (`vanistream/languages.py`, `vanistream/orchestrator.py`, `vanistream/sarvam_client.py`):**
  1. **Script auto-detection when unpinned (`4141bbf`) & conversational cue fix (`d4864cc`):** Auto-detect Indic script per turn (`detect_language_from_text()`) when `language_code` isn't explicitly pinned, and keep `"Reply/Speak in X"` out of translation fan-out so history is preserved.
  2. **Zero Devanagari priming outside `hi-IN` + `en-IN` Latin lock:** Scoped `_gender_prompt_rule()` and identity/boilerplate examples away from Devanagari whenever `canon_lang != "hi-IN"`, and added an explicit Latin-script lock for pinned `en-IN`.
  3. **Recency lock + history-free script-mismatch rescue retry:** When `language_explicitly_set=True`, the final user turn reinforces the active language/script, and if `105B` still outputs an off-target script (without an inline `"reply in X"` override), `compose_two_beat_reply()` retries once cleanly without script-polluted history before any TTS runs.
- **Suggestion for Sarvam:** Honor system-level language switches across multi-turn history on `sarvam-105b-conversations` (or accept an explicit `response_language` API field) so code-switched voice agents don't inherit prior-turn script lock-in.

---

### Finding 35 — `sarvam-105b-conversations` hallucinates Bengali numeral `"85"` (`পঁচাশি`), contradicts itself in one reply & rejects user correction + mixed `en/bn` silent `clip=3` (`2026-12-29`)
- **Context:** **6 consecutive live turns** (`03:52:45–03:55:26 UTC`, `hist=2→12`, `u_a85a7be6f3dc`, `breaker: closed`, `warn=[]` on 12/12 segments, `saaras:v4` auto-detected `bn-IN` in `418 ms` at `20261229_e8a121e6-0acd-487c-9848-1897a3575f1f`). In Bengali, **85 = `পঁচাশি` (*pôchashi*)** — nearly identical to Hindi `पचासी`.
- **Reproducible failure progression across turns:**
  - **`45d693f8ae` (`hi-IN` → `en + bn` translation):** Omitted `"85"` completely from the Bengali line and awkwardly transliterated `"अच्छा, पहला question आज का"` as `"'ভালো, প্রথম প্রশ্নটি আজকার।'"`.
  - **`0bba7a6f25` (`hi-IN`):** Hallucinated **"एक्सी पंचाश"** (nonsense *eighty + fifty* blend) as Bengali for `85` (`20261229_302994a6-8105-4bad-b1d2-b9ee5ba4a831`).
  - **`d0c82a0ae9` (`hi-IN`):** Doubled down on its prior turn's error: `"इसका उच्चारण 'एक्सी पंचाश' होता है।"` (`20261229_98d6f6e6-5c8f-4e32-8844-f5b605190a70`).
  - **`ee62c3c172` (`bn-IN`):** **Self-contradicted inside a single reply** — opener used the **correct** word **`পঁচাশি`** (`20261229_d5d6e99e-c4aa-41c2-aa78-9cf246408130`), then `flash_continuation` immediately invented **`এশি পঁয়তাল্লিশ`** (*"eighty forty-five"*, `20261229_dd5532ee-230c-4818-a924-2fa152b32096`).
  - **`9f9b8711f2` (`hi-IN`, `105B=507.4 ms`):** Reverted back to **"एक्सी पंचाश"** (`20261229_88034981-86fc-4888-95a8-165ec118f5ab`, perceived TTFA `829 ms`).
  - **`80f3f2c72d` (`hi-IN`):** When the user explicitly corrected it (`"85 को बंगला में पचासी बोलते हैं"`), `105B` **confidently pushed back**: `"बांग्ला भाषा में पचासी को वास्तव में एक्सी पंचाश कहते हैं, पचासी नहीं।"` (`20261229_e9b9d915-979d-4346-9fae-5676bf6f4147`).
- **Audio / DSP catch:** Mixed English + Bengali `bulbul:v4-flash` segment on **`45d693f8ae`** (`20261229_42b37f9f-d8c0-492f-9585-614e4cc493c3`, `17.84s`, `rms=-17.93 dB`) hit **`peak=0.0 dB`, `clip=3`, `warn=[]`** — caught cleanly by `client_-1dBTP`. Two more segments (`0bba7a6f25` opener `20261229_a984d984-410a-43c1-aa1a-ec8d858aa416`, `d0c82a0ae9` continuation `20261229_98d6f6e6-5c8f-4e32-8844-f5b605190a70`) limited to `-0.5` / `-0.9 dB` (`clip=0`).
- **Runtime optimizations verified in the same log:** Every turn packed down to **exactly 2 TTS calls** (including the `17.84s` dual-language reply), disk cache served `flash_opener` in **`1 ms`** (`45d693f8ae` perceived TTFA **`510 ms`**), Prism stayed warm at **`113.1–135.2 ms`** on 6/6 turns, and perceived TTFA held **`510–591 ms`** on 5/6 turns.
- **Suggestion for Sarvam:** Expand cross-lingual Indic numeral/vocabulary accuracy (`0–100` across `hi/bn/mr/gu/ta/te/kn/ml/pa/od`) in `sarvam-105b-conversations` post-training, and reduce self-reinforcing certainty when a user directly corrects a factual error in multi-turn chat.

---

### Finding 36 — Live `scripts/llm_eval.py` Sweep (`63` Eval Calls): Cross-Lingual Numeral "Hindi-Echo Collapse", Sycophantic Fake Correction, Attempt-3 Pseudo-Dict Leak & JSON-Mode A/B

- **Eval Runs (UTC `2026-12-29`):** `outputs/llm_eval/20261229_072731` (all 5 suites, `trials=2`) and `outputs/llm_eval/20261229_072826` (`json_ab, numerals, correction`, `trials=3`).
- **1. Single-Turn `json_object` vs `plain_text` A/B (`40/40` clean):**
  - Across `hi-IN`, `bn-IN`, `en-IN`, and `ta-IN` (`n=5` total per lang/mode across both runs): **0 empty completions, 100% Parse OK, 100% Valid JSON**.
  - Run 2 (`n=3` per cell) p50/p95: `bn-IN` `286.4/332.1 ms` vs `255.3/337.8 ms`, `en-IN` `220.5/324.1 ms` vs `257.9/278.0 ms`, `hi-IN` `275.7/368.6 ms` vs `238.1/276.1 ms`, `ta-IN` `351.6/361.4 ms` vs `390.5/419.6 ms`.
  - Retries **did** still trigger on multi-turn/cross-lingual prompts (`bn_85_from_hi` run 2: `attempts=3`; `f35_bn_85_correction` run 1: `attempts=2`), narrowing Finding 33's retry skew away from single-turn `json_object` alone.
- **2. Mid-Conversation Language Switch (`4/5` passed on attempt 1, validating Finding 34 fix):**
  - Pinned dropdown switches (`hi → bn`: `20261229_397bf870-055f-4c18-a5b8-61634d1fdcd6`, `hi → en`: `20261229_bcca134f-6a4c-4487-9f01-c17770caaaba`, `hi → ta`: `20261229_6252e539-acac-4aad-bc6a-177f70a4f402`) and unpinned native Bengali (`20261229_f90dab6e-9e1c-4514-a8c1-e940365487a5`) all passed on **attempt 1** (`227.5–316.6 ms`, `leaked=[]`).
  - `hi_to_en_inline_keep_name` (`20261229_64407004-27e5-4919-ae35-03b442f2faf6`) replied 100% in Hindi due to a **VaniStream pin-vs-inline prompt conflict** (`language_explicitly_set=True` forced `hi-IN` despite `"Reply in English."`). **Fixed:** `_extract_inline_reply_language()` now overrides the pinned lock (and drops Devanagari priming) while preserving conversation history.
- **3. Cross-Lingual Indic Numeral "Hindi-Echo Collapse" (`hi-IN` → `mr/gu/bn`):**
  - **`mr_49_from_hi` (2/2 FAIL — Marathi `49` = `एकोणपन्नास`):** echoed Hindi `"उन्चास"` (`20261229_e48930f1-a4a0-4729-a3b3-7d8c7de08a15`, `20261229_6bbcddc3-d93a-46ee-8540-8317fdf532a0`; second reply also slipped to `"पूछ सकती हूँ"`).
  - **`gu_89_from_hi` (2/2 FAIL — Gujarati `89` = `નેવ્યાસી`):** echoed Hindi `"नवासी"` (`20261229_0fde470a-93f7-4ed7-809d-939d0bf9ae45`, `20261229_ec322f84-78fc-409f-99d5-a40f43b2c59c`).
  - **`bn_69_from_hi` (Bengali `69` = `ঊনসত্তর`):** run 1 emitted Devanagari `"उनसत्तर"` only (`20261229_2f69c0e0-2cd9-4cf5-935a-0ab6c0a146df`); run 2 wrote *"इसे बंगाली लिपि में उनहत्तर लिखा जाता है"* — Devanagari claimed as Bengali script (`20261229_a9266aab-3f91-4dd2-97c6-2d397e760e22`).
  - **`bn_79_from_hi` (Bengali `79` = `উনাশি`):** run 1 opener hallucinated ***"इकहत्तर साल की उम्र में…"*** (`71`, unrelated) + beat2 echoed Hindi `"उन्यासी"` (`20261229_0518d867-27ff-48e2-ada3-37133d5bfff9`); run 2 emitted Devanagari `"उनासी"` only (`20261229_e7ad069a-72c6-4e4e-8386-508c54111f66`).
  - **`bn_85_from_hi` vs `bn_85_native`:** asked in Hindi, run 1 claimed Hindi `"पचासी"` is written/read in Bengali (`20261229_c37f3824-aadb-47b1-bd0e-9b8674c0c2cd`). Asked natively in Bengali (`bn_85_native`), **2/2 returned `পঁচাশি` correctly** (though both weirdly opened with `"আশি পাঁচ"` = *"80 5"*: `20261229_d525b1fd-8868-4424-87b9-46533b48dcfb`, `20261229_1f8bf336-5007-44cf-bccc-79388155c38f`).
- **4. Sycophantic "Fake Correction" (`f35_bn_85_correction`):**
  - Run 1 (`att=2`, `20261229_5ecd02a7-945f-4155-a0f3-e36f560e67bf`) accepted the correction properly (`পঁচাশি`).
  - Run 2 (`att=1`, `20261229_aea8e010-7d0a-4aee-b14b-f1ca797c5bc1`) apologized & thanked the user (*"आपकी जानकारी बिल्कुल सही है और मेरी गलती सुधारने के लिए धन्यवाद दे रही हूँ।"`), then immediately wrote ***"बंगाली में पचासी को पंचाश कहते हैं।"*** (`পঞ্চাশ` = **50**, not 85). English `capital_correction_en` passed 2/2 (`20261229_7279ba9d-ea76-4997-9132-26203fac2696`, `20261229_4bba7fdc-e31c-4a27-9c09-7c3f0c4847fd`).
- **5. Attempt-3 Pseudo-Dict Wrapper Leak (`vanistream` Parser Hardened):**
  - `bn_85_from_hi` run 2 (`att=3`, `20261229_dee73862-ddca-49b4-aab7-3e4e8315ef54`) returned the right Bengali word `পঁচাশি` **but** emitted raw `'opener': … \n 'beat2': …` inside the plain-text fallback. **Fixed:** `_extract_labeled_two_beat()` in `vanistream/sarvam_client.py` now strips quoted/labeled pseudo-dict wrappers cleanly (and `scripts/llm_eval.py` now flags `wrapper_leak=True`, requires native target script on Bengali/Gujarati numeral & correction checks, and rejects `"पंचाश"`).
- **6. Turn Isolation & Multi-Language Script Purity (`2/2` PASS):** `current_turn_only_no_recap` (`169.4 ms`, `20261229_8cbcb6cb-24af-4e22-8bd4-0ad1f4a4bcdc`) and `multilang_fanout_script_purity` (`286.8 ms`, `20261229_60a8d95d-d481-4200-b580-13653801a8f8`, English/Hindi/Bengali all pure) passed on attempt 1.
- **7. Post-Fix Live Re-Verification (`outputs/llm_eval/20261229_074057`, `13` cases / `18` API attempts):**
  - **`lang_switch` → `5/5 PASS` (`0` wrapper leaks):** `hi_to_en_inline_keep_name` flipped to **PASS** (`384.2 ms`, `att=3`, `scripts=[]`, `leaked=[]`, `20261229_830c73e3-f034-4bd9-9308-ff192ea6057f`), replying *"Your name is Aarav, and you mentioned that you are calling from Varanasi. I am glad the weather feels pleasant to you today."* — pure English Latin script with full history memory preserved and zero `'opener':`/`'beat2':` leak even on `att=3` (`hi_to_bn_pinned_en_prompt` also passed cleanly on `att=3`: `569.4 ms`, `20261229_a142968c-4036-41f1-be74-bbffef5625cd`). Other passes: `hi_to_en_pinned` (`20261229_18d0d68e-3aee-4853-8793-42939617e798`), `hi_to_ta_pinned_en_prompt` (`20261229_0bc00a97-df5f-4fb6-b295-ee857b420418`), `hi_to_bn_unpinned_native` (`20261229_c16fe71f-f591-4c3b-9853-f573731ae733`).
  - **`numerals` → `1/6 PASS` (no false positives):** Native Bengali **`bn_85_native`** reached **`3/3` lifetime PASS** (`242.0 ms`, `ok=['পঁচাশি']`, `20261229_6a3f9d36-8c40-4d98-9b34-13626bc21e13`), while all **5/5** cross-lingual `hi-IN` → `bn/mr/gu` numeral prompts failed (`bn_85_from_hi` hit `bad=['पचासी लिखा']`, `20261229_4fb77210-da73-4651-acaf-c686ed070a3e`; also failed: `bn_79_from_hi` `20261229_b8b1ecac-0786-4983-b026-c48b6120ac0e`, `bn_69_from_hi` `20261229_7a72dddf-5aa3-4ef7-9265-c43d48782be2`, `mr_49_from_hi` `20261229_2424dc41-36c0-4a4c-851a-2e808c7c6c39`, `gu_89_from_hi` `20261229_f94d6c1d-ed4c-45d2-ad3e-46a81046a9ad`).
  - **`correction` → `1/2 PASS`:** `capital_correction_en` reached **`3/3` lifetime PASS** (`213.1 ms`, `20261229_6ca01f1a-cd89-4d5b-95fd-063cbd066fe3`). `f35_bn_85_correction` (`222.3 ms`, `stubborn=False`, `20261229_9bf1bd54-f1dc-4af0-815c-2f35d12c6f4f`) accepted the fix politely and got pronunciation close (`"पचाशी"` with `श`), but failed strict native-script scoring by claiming *"बंगला में पचासी को वास्तव में पचाशी लिखते और बोलते हैं"* instead of writing `পঁচাশি`.
  - **Retry skew check:** `3/13` multi-turn/cross-lingual cases needed retries (`att=2` or `att=3`) vs `0/40` in single-turn `json_ab`.
- **Suggestion for Sarvam:** Add cross-lingual `0–100` numeral translation pairs (source script ≠ target script) and correction-grounded post-training so `105B` emits native target-script words instead of echoing Hindi words or hallucinating wrong numbers after apologizing.

---

### Finding 37 — Live `ws_binary` Production Session (`8` Turns): `475–564 ms` TTFA Wins, Half-English/Half-Hindi Split Reply, Persona Gender Bleed, Geographic Contradiction & Silent `clip=7` (`2026-12-29`)

- **Context:** 8-turn live Railway session (`09:25:04–09:26:26 UTC`, post-`fd85526`, `u_128b941df5bc`, `breaker=closed`, `warn=[]` on all segments). **First live validation of binary WebSocket streaming (`transport=ws_binary`, `first_pcm_bin bytes=12840 sr=22050`), parallel `Prism + 105B`, and adaptive jitter buffering.**
- **1. Latency & Transport Wins Verified Live (`8/8` on `ws_binary`, `0` SSE fallbacks):**
  - Warm uncached perceived TTFA dropped to **`475–564 ms`** (`7cc2b31e60`: `475 ms`, `ca6d2cf980`: `480 ms`, `8667eccd02`: `483 ms`, `5080559956`: `509 ms`, `d088711f07`: `564 ms`).
  - Cache-hit opener **`f736afe7f6`** (`"whta si teh time nwo"`, `1 ms` cache) achieved **`279 ms`** perceived TTFA.
  - Cold-start **`f3c2fcf083`** (`PRISM=805.1 ms`): parallel **`105B` completed in `484.6 ms`** (`320 ms` before Prism returned, saving `~480 ms` vs sequential execution; perceived TTFA `1080 ms`).
  - **Clause-cache observation:** `f736afe7f6` `seg_1` missed only because `105B` appended one extra trailing sentence (`"आशा है यह जानकारी आपके काम आएगी।"`) onto Turn 3's exact two sentences.
- **2. Half-English Opener / Half-Hindi `beat2` Split + Inline Language-Switch Gaps:**
  - **`ca6d2cf980` (`"reply in english from now"`):** Despite an explicit Latin-only lock, `sarvam-105b-conversations` emitted an **English opener** (*"I am glad to continue our conversation in English from this point onward."*, `req=20261229_b9bf771b-6d8f-4d1b-b593-bed8697997ba`) followed immediately by a **Hindi `beat2`** (*"आशा है कि आगे की चर्चा आपके लिए सुखद रहेगी।"*, `req=20261229_0eca1de1-c81e-4221-896e-3d91e02ce551`).
  - **`7cc2b31e60` (`"talk in english"`):** Replied 100% in Hindi (`_INLINE_REPLY_RE` lacked `talk`/`chat`/`converse`/`switch to`).
  - **`5080559956` (`"where is US"`):** Snapped back to Hindi because the inline switch was not persisted into the UI `#langSelect` dropdown.
  - **Fixed in VaniStream:** Expanded `_INLINE_REPLY_RE` (`talk`, `chat`, `converse`, `switch [language] to`), enabled **history-preserving 1-shot script-mismatch retry** on `inline_reply_lang` (accepting retries only when script purity strictly improves), and added `detectPersistentLangSwitch()` in `web/index.html` to persist inline switch commands to `#langSelect` (excluding `translate`/`transfer`/`convert` requests).
- **3. Persona-to-User Gender Bleed & Factual Contradictions (`sarvam-105b-conversations`):**
  - **`f3c2fcf083` (`"hi Vani"`, female voice):** Self-reference gender bled onto the user — *"आशा है आप अपना दिन अच्छे से बिता रही होंगी।"* (`req=20261229_34dc8ba1-5231-4895-8023-b28530e040ef`). Fixed in `_gender_prompt_rule()` to restrict feminine/masculine grammar strictly to `'मैं'` and use neutral/plural respectful forms for `'आप'` unless stated.
  - **`1f04539a4f` (`"I am a man"`, `attempts=2`):** Retried once (`432.2 ms`) and emitted a generic acknowledgment (`req=20261229_3e7425f9-8e4d-42e3-8898-0c3e1d4a2407`).
  - **`8667eccd02` (`"where is india"`):** Opener correctly located India in South Asia (*"दक्षिण एशिया"*), while `beat2` contradicted itself saying *"महाद्वीप के मध्य भाग में"* (*central* Asia, `req=20261229_8cdd732b-730c-4234-b752-89abe7996b57`).
- **4. Silent `bulbul:v4-flash` `0.0 dBFS` Clipping (`warn=[]`, caught by `client_-1dBTP`):**
  - **`f736afe7f6`** `flash_continuation` (`7.92s`, `peak=-0.0dB`, **`clip=7`**, `warn=[]`, `req=20261229_70c0bf71-5856-4e0b-ba6b-3927cf421925`)
  - **`8667eccd02`** `flash_opener` (`4.96s`, `peak=0.0dB`, **`clip=2`**, `warn=[]`, `req=20261229_106a1e87-6448-451a-93d6-bb7dcd97a050`)
- **5. Client Adaptive Jitter Buffer Pinned at `350 ms` (VaniStream Fixed):**
  - Because `bulbul:v4-flash` delivers ~9×-real-time bursts (`291 ms` audio arriving every `~30 ms`), measuring `|deltaMs - expectedMs|` misclassified early burst arrivals as jitter and pinned `jitter_buf=350ms` on **8/8 turns**. Updated `updateJitterEstimate(index, chunkDurSec)` in `web/index.html` to reset on segment switches and measure only late arrivals (`Math.max(0, deltaMs - expectedMs)`) plus inter-arrival gap variance (`varMs * 0.5`).
- **Suggestion for Sarvam:** Enforce cross-field language consistency across JSON keys (`opener` + `beat2`) and prevent system persona gender rules from leaking onto second-person (`आप`) verb inflections on `sarvam-105b-conversations`.
