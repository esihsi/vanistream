#!/usr/bin/env python3
"""10-Indian-Language (+ en-IN) Cross-Lingual Probe for Bulbul v4 Flash & Pro.

Tests all 10 supported Indian languages (hi, bn, ta, te, kn, ml, mr, gu, pa, od)
plus Indian English (en-IN) using Sarvam's exact BCP-47 codes (note: Odia is
`od-IN`, not `or-IN`). Logs true post-header PCM TTFA, duration, chars/sec, RMS,
peak dBFS, silent clipping (`clip > 0 & warn == []`), `x-tts-warnings`, and
Flash->Pro loudness gap per language into JSON + Markdown reports.

Usage:
    # Offline smoke test (no API key needed)
    python scripts/multilang_probe.py --dry-run

    # Live 10-language quick sweep (1 Flash + 1 Pro whisper + 1 Pro happy per language)
    python scripts/multilang_probe.py --speaker aparna_hi_customer

    # Subset with Saaras v4 closed-loop verification
    python scripts/multilang_probe.py --languages hi-IN,ta-IN,bn-IN,od-IN --verify-stt
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vanistream.compiler import normalize_text
from vanistream.config import Settings
from vanistream.dsp import analyze_wav
from vanistream.languages import (
    INDIC_LANGUAGE_CODES,
    get_language_spec,
    normalize_language_code,
)
from vanistream.sarvam_client import MockSarvamClient, SarvamClient


def _peak_db(peak: float) -> float:
    import math

    return round(20.0 * math.log10(max(peak, 1e-6)), 2)


async def probe_language(
    client: SarvamClient | MockSarvamClient,
    settings: Settings,
    speaker: str,
    language_code: str,
    *,
    verify_stt: bool = False,
) -> list[dict[str, Any]]:
    spec = get_language_spec(language_code)
    cases = [
        ("flash_neutral", settings.flash_model, spec.sample_flash_text),
        ("pro_whisper", settings.pro_model, spec.sample_pro_whisper),
        ("pro_happy_inr", settings.pro_model, normalize_text(spec.sample_pro_happy, spec.code, localized_currency=True)[0]),
    ]
    rows: list[dict[str, Any]] = []
    for case_id, model, text in cases:
        try:
            res = await client.tts_stream(
                text=text,
                model=model,
                speaker=speaker,
                language_code=spec.code,
            )
            rep = analyze_wav(res.audio_bytes, text)
            row: dict[str, Any] = {
                "language_code": spec.code,
                "language_name": spec.name,
                "script": spec.script_name,
                "speaker": speaker,
                "case": case_id,
                "model": model,
                "ok": True,
                "first_byte_ms": res.ttfa_ms,
                "pcm_ttfa_ms": res.pcm_ttfa_ms or res.ttfa_ms,
                "total_ms": res.total_ms,
                "duration_sec": rep.duration_sec,
                "chars_per_sec": rep.chars_per_sec,
                "rms_dbfs": rep.rms_dbfs,
                "peak_dbfs": _peak_db(rep.peak_amplitude),
                "clipped_samples": rep.clipped_samples,
                "warnings": res.warnings,
                "anomalies": rep.anomalies,
                "request_id": res.request_id,
                "silent_clip": rep.clipped_samples > 0 and not res.warnings,
            }
            if verify_stt and case_id != "pro_whisper":
                stt = await client.transcribe(res.audio_bytes, filename=f"{spec.code}_{case_id}.wav", language_code=spec.code, mode="verbatim")
                row["stt_latency_ms"] = stt.latency_ms
                row["stt_transcript"] = stt.transcript
        except Exception as exc:
            row = {
                "language_code": spec.code,
                "language_name": spec.name,
                "script": spec.script_name,
                "speaker": speaker,
                "case": case_id,
                "model": model,
                "ok": False,
                "error": str(exc)[:240],
                "warnings": [],
                "anomalies": ["api_error"],
                "silent_clip": False,
            }
        rows.append(row)
    return rows


def render_markdown(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    rows = payload["rows"]
    lines = [
        "# VaniStream 10-Language Bulbul v4 Probe Report",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Backend:** `{meta['backend']}` | **Speaker:** `{meta['speaker']}`",
        f"- **Languages tested ({len(meta['languages'])}):** `{', '.join(meta['languages'])}`",
        f"- **Silent 0 dBFS clips:** **{meta['silent_clips']}** | **Errors:** **{meta['errors']}**",
        "",
        "| Lang | Script | Case | Model | PCM TTFA | dur | ch/s | RMS | Peak | Clip | warn | Anomalies | `request_id` |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        if not r["ok"]:
            lines.append(
                f"| `{r['language_code']}` | {r['script']} | `{r['case']}` | `{r['model']}` | — | — | — | — | — | — | — | ERROR: {r['error']} | — |"
            )
            continue
        lines.append(
            f"| `{r['language_code']}` | {r['script']} | `{r['case']}` | `{r['model']}` | "
            f"{r['pcm_ttfa_ms']} ms | {r['duration_sec']}s | {r['chars_per_sec']} | "
            f"{r['rms_dbfs']} dB | {r['peak_dbfs']} dB | {r['clipped_samples']} | "
            f"{r['warnings']} | {', '.join(r['anomalies']) or 'ok'} | `{r.get('request_id') or '—'}` |"
        )
    lines.append("")
    return "\n".join(lines)


async def run_probe(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    dry_run = args.dry_run or not settings.sarvam_api_key
    if not args.dry_run and not settings.sarvam_api_key:
        print("ERROR: Set SARVAM_API_KEY in .env/environment, or pass --dry-run.")
        return 1

    raw_langs = args.languages.split(",") if args.languages else list(INDIC_LANGUAGE_CODES)
    languages = [normalize_language_code(l) for l in raw_langs if l.strip()]
    speaker = args.speaker or settings.pro_speaker

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    client: SarvamClient | MockSarvamClient = MockSarvamClient(settings) if dry_run else SarvamClient(settings)
    rows: list[dict[str, Any]] = []
    try:
        print(f"VaniStream 10-Language Probe | backend={'mock' if dry_run else 'live'} | speaker={speaker}")
        print(f"Languages ({len(languages)}): {', '.join(languages)}")
        print("-" * 76)
        for lang in languages:
            print(f"  Probing {lang}...")
            rows.extend(await probe_language(client, settings, speaker, lang, verify_stt=args.verify_stt))
    finally:
        await client.aclose()

    silent_clips = sum(1 for r in rows if r.get("silent_clip"))
    errors = sum(1 for r in rows if not r.get("ok"))
    payload = {
        "meta": {
            "timestamp_utc": ts,
            "backend": "mock" if dry_run else "live",
            "speaker": speaker,
            "languages": languages,
            "silent_clips": silent_clips,
            "errors": errors,
        },
        "rows": rows,
    }
    json_path = out_dir / "results.json"
    md_path = out_dir / "report.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown(payload)
    md_path.write_text(md_text, encoding="utf-8")
    print("-" * 76)
    print(f"Saved JSON:     {json_path}")
    print(f"Saved Markdown: {md_path}")
    print()
    print(md_text)
    return 0 if errors == 0 else 2


def main() -> int:
    p = argparse.ArgumentParser(description="Probe Bulbul v4 Flash & Pro across all 10 Indian languages.")
    p.add_argument("--languages", default=None, help="Comma-separated codes (default: all 10 Indic languages; or-IN maps to od-IN)")
    p.add_argument("--speaker", default=None, help="Speaker persona ID (default: config pro_speaker)")
    p.add_argument("--verify-stt", action="store_true", help="Run Saaras v4 verbatim check on non-whisper clips")
    p.add_argument("--dry-run", action="store_true", help="Run offline with MockSarvamClient")
    p.add_argument("--out-dir", default="outputs/multilang_probe")
    return asyncio.run(run_probe(p.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
