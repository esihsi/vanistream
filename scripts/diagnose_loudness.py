#!/usr/bin/env python3
"""Windowed RMS loudness profiler to spot mid-response volume jumps in any WAV.

Helps separate TWO different causes of "volume jumps after sentence 2":
  1. Raw Bulbul v4 Pro loudness drift inside a single response
  2. Browser-side gain jumps across Flash -> Pro segments

Usage:
    python scripts/diagnose_loudness.py outputs/smoke/pro_s2_stream.wav
    python scripts/diagnose_loudness.py outputs/smoke/ab_flash_to_pro_seam.wav --window-ms 500
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vanistream.dsp import wav_bytes_to_array


def profile_wav(path: Path, window_ms: int = 500) -> list[tuple[float, float, float]]:
    samples, sr = wav_bytes_to_array(path.read_bytes())
    win = max(1, int(sr * window_ms / 1000))
    rows: list[tuple[float, float, float]] = []
    for start in range(0, len(samples), win):
        seg = samples[start : start + win]
        if len(seg) < win // 4:
            continue
        rms = float(np.sqrt(np.mean(seg**2)))
        peak = float(np.max(np.abs(seg)))
        rms_db = 20.0 * math.log10(max(rms, 1e-6))
        peak_db = 20.0 * math.log10(max(peak, 1e-6))
        rows.append((start / sr, rms_db, peak_db))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile per-window RMS dBFS across a WAV file")
    parser.add_argument("wav_path", type=Path)
    parser.add_argument("--window-ms", type=int, default=500)
    args = parser.parse_args()

    if not args.wav_path.exists():
        print(f"ERROR: File not found: {args.wav_path}")
        return 1

    rows = profile_wav(args.wav_path, window_ms=args.window_ms)
    audible = [r[1] for r in rows if r[1] > -42.0]
    print(f"File: {args.wav_path} | window={args.window_ms} ms | windows={len(rows)}")
    print("-" * 70)
    for t_sec, rms_db, peak_db in rows:
        bar_len = max(0, min(40, int((rms_db + 45.0) * 1.1)))
        bar = "█" * bar_len
        print(f"{t_sec:5.1f}s | rms={rms_db:6.1f} dBFS | peak={peak_db:6.1f} dBFS | {bar}")
    print("-" * 70)
    if len(audible) >= 4:
        mid = len(audible) // 2
        first_half = float(np.mean(audible[:mid]))
        second_half = float(np.mean(audible[mid:]))
        swing = second_half - first_half
        print(f"1st half avg: {first_half:.1f} dBFS | 2nd half avg: {second_half:.1f} dBFS | drift: {swing:+.1f} dB")
        if abs(swing) >= 3.0:
            print("FLAG: Significant mid-response loudness drift (>=3 dB) inside the raw WAV!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
