#!/usr/bin/env python3
"""Targeted Emotion Isolation Probe for Bulbul v4 Pro.

Tests whether a soft emotion like `<angry>` failed because of:
  (A) Emotion stacking inside one chunk (<whisper> + [SIGH] + <angry>), OR
  (B) The speaker persona itself (e.g. a polite `*_customer` voice resisting anger).

Usage:
    python scripts/emotion_probe.py --speaker aparna_hi_customer
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vanistream.config import Settings
from vanistream.dsp import analyze_wav
from vanistream.sarvam_client import SarvamClient

CASES = [
    ("01_neutral", "यह आखिरी बार बता रही हूँ, अब मुझसे झूठ मत बोलो।"),
    ("02_angry_isolated", "<angry>यह आखिरी बार बता रही हूँ, अब मुझसे झूठ मत बोलो!</angry>"),
    ("03_shout_isolated", "<shout>यह आखिरी बार बता रही हूँ, अब मुझसे झूठ मत बोलो!</shout>"),
    (
        "04_stacked_whisper_angry",
        "<whisper>पहले मैंने चुपचाप सब सुना...</whisper> [SIGH] <angry>अब मुझसे झूठ मत बोलो!</angry>",
    ),
]


async def main() -> int:
    parser = argparse.ArgumentParser(description="Isolate emotion-stacking vs persona limits on Bulbul v4 Pro")
    parser.add_argument("--speaker", default=None)
    parser.add_argument("--language", default="hi-IN")
    parser.add_argument("--out-dir", default="outputs/emotion_probe")
    args = parser.parse_args()

    settings = Settings.from_env()
    if not settings.sarvam_api_key:
        print("ERROR: Set SARVAM_API_KEY in .env or environment first.")
        return 1

    speaker = args.speaker or settings.pro_speaker
    out_dir = Path(args.out_dir) / speaker
    out_dir.mkdir(parents=True, exist_ok=True)

    client = SarvamClient(settings)
    try:
        print(f"Probing {settings.pro_model} | speaker={speaker} | lang={args.language}")
        print("-" * 88)
        for name, text in CASES:
            res = await client.tts_stream(
                text=text,
                model=settings.pro_model,
                speaker=speaker,
                language_code=args.language,
                codec="wav",
            )
            out_path = out_dir / f"{name}.wav"
            out_path.write_bytes(res.audio_bytes)
            dsp = analyze_wav(res.audio_bytes, text)
            print(
                f"{name:26s} | dur={dsp.duration_sec:.2f}s | rms={dsp.rms_dbfs:6.1f} dBFS "
                f"| crest={dsp.crest_factor_db:4.1f} dB | clipped={dsp.clipped_samples:4d} "
                f"| pcm_ttfa={res.pcm_ttfa_ms:6.1f} ms | req={res.request_id} | warn={res.warnings}"
            )
        print("-" * 88)
        print(f"Clips saved to: {out_dir}")
        print("Compare 01_neutral vs 02_angry_isolated vs 04_stacked_whisper_angry with your ears!")
        return 0
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
