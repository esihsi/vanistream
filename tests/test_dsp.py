import numpy as np

from vanistream.dsp import (
    analyze_wav,
    array_to_wav_bytes,
    generate_demo_wav,
    match_rms_and_crossfade,
    wav_bytes_to_array,
)


def test_analyze_wav_detects_silence_and_clipping():
    silent = array_to_wav_bytes(np.zeros(22050, dtype=np.float32), 22050)
    rep_silent = analyze_wav(silent, "hello world test line")
    assert "near_silent" in rep_silent.anomalies

    clipped = array_to_wav_bytes(np.ones(22050, dtype=np.float32), 22050)
    rep_clip = analyze_wav(clipped, "hello world test line")
    assert rep_clip.is_clipped is True
    assert "peak_clipping" in rep_clip.anomalies


def test_crossfade_stitches_and_preserves_duration():
    a = generate_demo_wav("hello one two three", sample_rate=22050, duration_override_sec=1.0)
    b = generate_demo_wav("four five six seven", sample_rate=22050, duration_override_sec=1.0)
    stitched = match_rms_and_crossfade(a, b, crossfade_ms=50)
    samples, sr = wav_bytes_to_array(stitched)
    assert sr == 22050
    dur = len(samples) / sr
    assert 1.90 <= dur <= 1.99
