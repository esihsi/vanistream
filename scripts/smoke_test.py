#!/usr/bin/env python3
"""Hour-1 Kill-or-Proceed Smoke Test for Bulbul v4 Pro & Flash-to-Pro Seam.

Answers the 3 critical unknowns before building anything on top of bulbul:v4-pro:
  1. Is POST /text-to-speech/stream enabled on your beta key (vs HTTP 400)?
  2. What are real TTFA (time-to-first-audio) latencies on Flash vs Pro?
  3. Do Flash (Sentence 1) and Pro (Sentence 2) sound like the same speaker
     when stitched together with RMS matching + 45ms crossfade?

Usage:
    export SARVAM_API_KEY=...
    python scripts/smoke_test.py --speaker aparna_hi_customer
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vanistream.config import Settings
from vanistream.dsp import analyze_wav, match_rms_and_crossfade
from vanistream.sarvam_client import SarvamAPIError, SarvamClient

DEFAULT_S1 = "सुनो यार, कल रात वाराणसी वाली ट्रेन में एक बहुत अजीब बात हुई।"
DEFAULT_S2 = (
    "<whisper>जब अचानक लाइट बंद हुई, तो दरवाज़े के बाहर कोई धीमे से मेरा नाम ले रहा था...</whisper> "
    "[SIGH] फिर <angry>सब कुछ शांत हो गया!</angry>"
)


async def main() -> int:
    parser = argparse.ArgumentParser(description="VaniStream Hour-1 Smoke Test")
    parser.add_argument("--speaker", default=None, help="Shared Flash+Pro speaker persona name")
    parser.add_argument("--flash-speaker", default=None, help="Override Flash speaker")
    parser.add_argument("--pro-speaker", default=None, help="Override Pro speaker")
    parser.add_argument("--language", default="hi-IN")
    parser.add_argument("--out-dir", default="outputs/smoke")
    args = parser.parse_args()

    settings = Settings.from_env()
    if not settings.sarvam_api_key:
        print("ERROR: Set SARVAM_API_KEY in .env or environment before running smoke_test.py.")
        return 1

    flash_speaker = args.flash_speaker or args.speaker or settings.flash_speaker
    pro_speaker = args.pro_speaker or args.speaker or settings.pro_speaker
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = SarvamClient(settings)
    try:
        print(f"Flash speaker: {flash_speaker} | Pro speaker: {pro_speaker} | Lang: {args.language}")
        print("-" * 72)

        # 1. Flash S1 (REST)
        f_res = await client.tts_rest(
            text=DEFAULT_S1,
            model=settings.flash_model,
            speaker=flash_speaker,
            language_code=args.language,
            codec="wav",
        )
        f_path = out_dir / "flash_s1.wav"
        f_path.write_bytes(f_res.audio_bytes)
        f_dsp = analyze_wav(f_res.audio_bytes, DEFAULT_S1)
        print(
            f"[FLASH REST]   ttfa={f_res.ttfa_ms:7.1f} ms | dur={f_dsp.duration_sec:.2f}s "
            f"| rms={f_dsp.rms_dbfs:.1f} dBFS | req={f_res.request_id} | warn={f_res.warnings}"
        )

        # 2. Pro S2 (STREAM check!)
        pro_stream_ok = False
        try:
            ps_res = await client.tts_stream(
                text=DEFAULT_S2,
                model=settings.pro_model,
                speaker=pro_speaker,
                language_code=args.language,
                codec="wav",
            )
            pro_stream_ok = True
            ps_path = out_dir / "pro_s2_stream.wav"
            ps_path.write_bytes(ps_res.audio_bytes)
            print(
                f"[PRO STREAM]   ttfa={ps_res.ttfa_ms:7.1f} ms | total={ps_res.total_ms:7.1f} ms "
                f"| bytes={len(ps_res.audio_bytes)} | req={ps_res.request_id} | warn={ps_res.warnings}"
            )
        except SarvamAPIError as exc:
            print(f"[PRO STREAM]   FAILED (HTTP {exc.status_code}): {exc}")
            print("               -> Ping Sarvam Discord to enable /stream, or use REST prefetch fallback.")

        # 3. Pro S2 (REST baseline)
        pr_res = await client.tts_rest(
            text=DEFAULT_S2,
            model=settings.pro_model,
            speaker=pro_speaker,
            language_code=args.language,
            codec="wav",
        )
        pr_path = out_dir / "pro_s2_rest.wav"
        pr_path.write_bytes(pr_res.audio_bytes)
        p_dsp = analyze_wav(pr_res.audio_bytes, DEFAULT_S2)
        print(
            f"[PRO REST]     ttfa={pr_res.ttfa_ms:7.1f} ms | dur={p_dsp.duration_sec:.2f}s "
            f"| rms={p_dsp.rms_dbfs:.1f} dBFS | req={pr_res.request_id} | warn={pr_res.warnings}"
        )
        if p_dsp.anomalies:
            print(f"               -> Acoustic anomalies: {p_dsp.anomalies}")

        # 4. Stitch Flash S1 -> Pro S2 seam test
        pro_best = ps_res.audio_bytes if pro_stream_ok else pr_res.audio_bytes
        seam_bytes = match_rms_and_crossfade(f_res.audio_bytes, pro_best, crossfade_ms=45)
        seam_path = out_dir / "ab_flash_to_pro_seam.wav"
        seam_path.write_bytes(seam_bytes)

        runway_ms = (f_dsp.duration_sec * 1000.0) - (ps_res.ttfa_ms if pro_stream_ok else pr_res.ttfa_ms)
        print("-" * 72)
        print(f"Runway margin (Flash S1 duration - Pro TTFA): {runway_ms:+.0f} ms")
        print(f"Listen to seam test: {seam_path}")
        if runway_ms >= 0:
            print("VERDICT: Positive runway! Flash Sentence 1 completely hides Pro TTFA.")
        else:
            print("VERDICT: Negative runway — make Flash Sentence 1 slightly longer or use /stream once enabled.")

        # 5. Sarvam Prism smoke check
        prism = await client.decide_routing(DEFAULT_S2)
        print(
            f"[PRISM]        latency={prism.latency_ms:.1f} ms | pro_prob={prism.route_to_pro_prob} "
            f"| emotion={prism.emotion} | acting_score={prism.acting_score}"
        )
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
