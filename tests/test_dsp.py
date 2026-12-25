import numpy as np

from vanistream.dsp import (
    analyze_wav,
    array_to_wav_bytes,
    generate_demo_wav,
    level_wav_dynamics,
    match_rms_and_crossfade,
    soft_limit_peak,
    wav_bytes_to_array,
)


def test_analyze_wav_detects_silence_and_clipping():
    silent = array_to_wav_bytes(np.zeros(22050, dtype=np.float32), 22050)
    rep_silent = analyze_wav(silent, "hello world test line")
    assert "near_silent" in rep_silent.anomalies

    clipped_arr = np.ones(22050, dtype=np.float32)
    clipped = array_to_wav_bytes(clipped_arr, 22050)
    rep_clip = analyze_wav(clipped, "hello world test line")
    assert rep_clip.is_clipped is True
    assert rep_clip.clipped_samples == 22050
    assert "peak_clipping" in rep_clip.anomalies

    limited = array_to_wav_bytes(soft_limit_peak(clipped_arr, ceiling=0.891), 22050)
    rep_limited = analyze_wav(limited, "hello world test line")
    assert rep_limited.is_clipped is False
    assert rep_limited.clipped_samples == 0


def test_crossfade_stitches_and_preserves_duration():
    a = generate_demo_wav("hello one two three", sample_rate=22050, duration_override_sec=1.0)
    b = generate_demo_wav("four five six seven", sample_rate=22050, duration_override_sec=1.0)
    stitched = match_rms_and_crossfade(a, b, crossfade_ms=50)
    samples, sr = wav_bytes_to_array(stitched)
    assert sr == 22050
    dur = len(samples) / sr
    assert 1.90 <= dur <= 1.99


def test_level_wav_dynamics_tames_whisper_to_angry_spike():
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    whisper = 0.06 * np.sin(2 * np.pi * 220 * t)  # ~ -27 dBFS RMS
    angry = np.clip(1.05 * np.sin(2 * np.pi * 220 * t), -1.0, 1.0)  # clipping spike!
    combined = array_to_wav_bytes(np.concatenate([whisper, angry]).astype(np.float32), sr)

    raw_rep = analyze_wav(combined, "quiet whisper then loud angry line")
    assert raw_rep.is_clipped is True

    fixed = level_wav_dynamics(combined)
    fixed_rep = analyze_wav(fixed, "quiet whisper then loud angry line")
    assert fixed_rep.is_clipped is False
    assert fixed_rep.peak_amplitude <= 0.90

    out, _ = wav_bytes_to_array(fixed)
    rms_w = float(np.sqrt(np.mean(out[: sr // 2] ** 2)))
    rms_a = float(np.sqrt(np.mean(out[sr + sr // 4 :] ** 2)))
    assert rms_w < rms_a  # keeps dramatic contrast instead of flattening to monotone
    assert rms_a < float(np.sqrt(np.mean(angry**2)))  # tames the loud angry surge


def test_analyze_wav_flags_slow_cadence_like_finding_8():
    sr = 22050
    t = np.linspace(0, 11.0, sr * 11, endpoint=False, dtype=np.float32)
    slow_wav = array_to_wav_bytes((0.12 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)
    text = "उस पुराने मंदिर में कुछ अजीब आवाज़ें आ रही थीं।"  # 47 chars / 11s ≈ 4.27 ch/s
    rep = analyze_wav(slow_wav, text)
    assert rep.chars_per_sec < 5.5
    assert "too_slow_possible_babble_or_silence" in rep.anomalies


