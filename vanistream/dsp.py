"""Zero-LLM acoustic sanity invariants and clean crossfade stitching.

Uses pure stdlib `wave` + `numpy` (no heavy librosa/torch dependency) so checks run
in <5ms on every synthesized clip:
  - Duration-to-character ratio (catches dropped words or hallucinated babble)
  - RMS loudness (dBFS) and peak clipping detection
  - Trailing dead-air / silence ratio
  - Artifact-free linear/equal-power crossfade stitching + RMS gain matching
"""

from __future__ import annotations

import io
import math
import re
import wave
from dataclasses import dataclass, field

import numpy as np

_TAG_STRIP_RE = re.compile(r"</?[a-zA-Z_]+>|\[[A-Z_]+\]")


@dataclass(frozen=True)
class AcousticReport:
    sample_rate: int
    duration_sec: float
    chars_per_sec: float
    rms_dbfs: float
    peak_amplitude: float
    crest_factor_db: float
    clipped_samples: int
    trailing_silence_sec: float
    is_clipped: bool
    anomalies: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.anomalies) == 0


def wav_bytes_to_array(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode mono/stereo 16-bit PCM WAV bytes into float32 array in [-1, 1]."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported, got sampwidth={sampwidth}")

    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sample_rate


class WavPCMStream:
    """Incrementally strip the WAV container from a byte stream, yielding whole 16-bit frames."""

    def __init__(self) -> None:
        self._buf = b""
        self._left: int | None = None  # bytes remaining in the data chunk
        self.sample_rate = 0
        self.channels = 1
        self.supported = True

    def feed(self, chunk: bytes) -> bytes:
        if not self.supported:
            return b""
        self._buf += chunk
        if self._left is None and not self._read_header():
            return b""
        frame = 2 * self.channels
        n = min(len(self._buf), self._left)
        n -= n % frame
        out, self._buf = self._buf[:n], self._buf[n:]
        self._left -= n
        return out

    def _read_header(self) -> bool:
        buf = self._buf
        if len(buf) < 12:
            return False
        if buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
            self.supported = False
            return False
        pos = 12
        while len(buf) >= pos + 8:
            name, size = buf[pos : pos + 4], int.from_bytes(buf[pos + 4 : pos + 8], "little")
            if name == b"data":
                if not self.sample_rate:
                    self.supported = False
                    return False
                # Streaming encoders often don't know the length up front.
                self._left = size if 0 < size < 0x7FFFFFFF else 1 << 62
                self._buf = buf[pos + 8 :]
                return True
            if len(buf) < pos + 8 + size:
                return False
            if name == b"fmt ":
                fmt = buf[pos + 8 : pos + 8 + size]
                self.channels = int.from_bytes(fmt[2:4], "little")
                self.sample_rate = int.from_bytes(fmt[4:8], "little")
                if int.from_bytes(fmt[14:16], "little") != 16 or not self.channels:
                    self.supported = False
                    return False
            pos += 8 + size + (size & 1)
        return False


def array_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono array in [-1, 1] into 16-bit PCM WAV bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def soft_limit_peak(samples: np.ndarray, ceiling: float = 0.891) -> np.ndarray:
    """Apply gentle tanh-based soft limiting (-1.0 dBTP default) to prevent digital clipping."""
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak <= ceiling or peak <= 1e-6:
        return samples
    # Normalize smoothly into soft knee above ceiling without distorting quiet whispers
    normalized = samples / peak
    shaped = np.tanh(normalized * 1.45) / math.tanh(1.45)
    return (shaped * ceiling).astype(np.float32)


def soft_limit_pcm16_bytes(pcm_bytes: bytes, ceiling: float = 0.891) -> bytes:
    """Soft-limit raw interleaved 16-bit PCM bytes in place without touching WAV headers."""
    if not pcm_bytes or len(pcm_bytes) < 2:
        return pcm_bytes
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak <= ceiling:
        return pcm_bytes
    limited = soft_limit_peak(samples, ceiling=ceiling)
    pcm16 = (np.clip(limited, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    return pcm16 + pcm_bytes[usable:]


def level_samples_dynamics(
    samples: np.ndarray,
    sample_rate: int,
    threshold_dbfs: float = -19.0,
    ratio: float = 3.0,
    window_ms: int = 120,
    smooth_ms: int = 180,
    ceiling: float = 0.891,
) -> np.ndarray:
    """Gently compress loud bursts (e.g. angry spikes after whisper) without lifting pauses.

    Pure downward compression + -1.0 dBTP soft limiting keeps quiet whispers and room
    silence natural while preventing sudden +9–15 dB jumps from slamming into clipping.
    """
    if len(samples) == 0:
        return samples
    win = max(1, int(sample_rate * window_ms / 1000.0))
    hop = max(1, win // 2)
    gains = np.ones(len(samples), dtype=np.float32)
    gate_rms = 10.0 ** (-38.0 / 20.0)
    slope = 1.0 - (1.0 / max(1.0, ratio))

    centers: list[int] = []
    target_gains: list[float] = []
    for start in range(0, len(samples), hop):
        end = min(len(samples), start + win)
        seg = samples[start:end]
        rms = float(np.sqrt(np.mean(seg**2)))
        if rms <= gate_rms:
            g = 1.0
        else:
            rms_db = 20.0 * math.log10(max(rms, 1e-6))
            if rms_db > threshold_dbfs:
                over_db = rms_db - threshold_dbfs
                gain_db = -over_db * slope
                g = float(10.0 ** (gain_db / 20.0))
            else:
                g = 1.0
        centers.append((start + end) // 2)
        target_gains.append(g)

    if len(centers) >= 2:
        gains = np.interp(np.arange(len(samples)), centers, target_gains).astype(np.float32)
    else:
        gains.fill(target_gains[0])

    # Smooth the gain curve so transitions never pump or click
    kernel_len = max(3, int(sample_rate * smooth_ms / 1000.0))
    if kernel_len % 2 == 0:
        kernel_len += 1
    if kernel_len < len(gains):
        kernel = np.ones(kernel_len, dtype=np.float32) / float(kernel_len)
        gains = np.convolve(gains, kernel, mode="same").astype(np.float32)

    return soft_limit_peak(samples * gains, ceiling=ceiling)


def level_wav_dynamics(
    wav_bytes: bytes,
    threshold_dbfs: float = -19.0,
    ratio: float = 3.0,
    ceiling: float = 0.891,
) -> bytes:
    """Apply smooth downward dynamic leveling and -1.0 dBTP soft limiting to a WAV clip."""
    samples, sr = wav_bytes_to_array(wav_bytes)
    leveled = level_samples_dynamics(
        samples,
        sr,
        threshold_dbfs=threshold_dbfs,
        ratio=ratio,
        ceiling=ceiling,
    )
    return array_to_wav_bytes(leveled, sr)


def analyze_wav(wav_bytes: bytes, source_text: str) -> AcousticReport:
    """Compute lightweight acoustic sanity invariants for a synthesized WAV."""
    samples, sr = wav_bytes_to_array(wav_bytes)
    duration_sec = float(len(samples) / sr) if sr > 0 else 0.0
    spoken_text = re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", source_text)).strip()
    clean_chars = max(1, len(spoken_text))
    chars_per_sec = clean_chars / max(duration_sec, 0.01)

    if len(samples) == 0:
        return AcousticReport(
            sample_rate=sr,
            duration_sec=0.0,
            chars_per_sec=0.0,
            rms_dbfs=-120.0,
            peak_amplitude=0.0,
            crest_factor_db=0.0,
            clipped_samples=0,
            trailing_silence_sec=0.0,
            is_clipped=False,
            anomalies=["empty_audio"],
        )

    rms = float(np.sqrt(np.mean(samples**2)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))
    peak = float(np.max(np.abs(samples)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-6))
    crest_factor_db = max(0.0, peak_dbfs - rms_dbfs)
    clipped_samples = int(np.sum(np.abs(samples) >= 0.995))
    is_clipped = clipped_samples > 0

    # Measure trailing silence below ~ -42 dBFS (0.008 amplitude)
    active = np.where(np.abs(samples) > 0.008)[0]
    if len(active) == 0:
        trailing_silence = duration_sec
    else:
        trailing_silence = float((len(samples) - 1 - active[-1]) / sr)

    anomalies: list[str] = []
    if rms_dbfs < -45.0:
        anomalies.append("near_silent")
    if is_clipped:
        anomalies.append("peak_clipping")
    if len(source_text.strip()) >= 12:
        if chars_per_sec > 38.0:
            anomalies.append("too_fast_possible_word_drop")
        elif chars_per_sec < 5.5:
            anomalies.append("too_slow_possible_babble_or_silence")
    if trailing_silence > 1.5:
        anomalies.append("excessive_trailing_silence")

    return AcousticReport(
        sample_rate=sr,
        duration_sec=round(duration_sec, 3),
        chars_per_sec=round(chars_per_sec, 2),
        rms_dbfs=round(rms_dbfs, 2),
        peak_amplitude=round(peak, 4),
        crest_factor_db=round(crest_factor_db, 2),
        clipped_samples=clipped_samples,
        trailing_silence_sec=round(trailing_silence, 3),
        is_clipped=is_clipped,
        anomalies=anomalies,
    )


# Tag-aware loudness targets (dBFS) so RMS matching fixes the Flash-vs-Pro static
# gap without compressing acting dynamics (e.g. turning <whisper> into loud noise).
EMOTION_TARGET_DBFS: dict[str, float] = {
    "whisper": -22.0,
    "sad": -19.5,
    "fear": -18.5,
    "nervous": -18.5,
    "neutral": -17.0,
    "happy": -16.5,
    "excited": -16.0,
    "angry": -15.5,
    "shout": -15.0,
}


def match_rms_and_crossfade(
    wav_a: bytes,
    wav_b: bytes,
    crossfade_ms: int = 45,
    target_emotion: str | None = None,
) -> bytes:
    """Loudness-match segment B to segment A (or tag-aware target) and crossfade cleanly.

    Applies downward dynamic leveling when no single emotion tag is specified so a
    quiet whisper inside a multi-emotion clip never over-boosts an angry tail.
    """
    a, sr_a = wav_bytes_to_array(wav_a)
    b, sr_b = wav_bytes_to_array(wav_b)
    if sr_a != sr_b:
        # Linear resample B to match A's sample rate for safe concatenation
        target_len = int(round(len(b) * (sr_a / sr_b)))
        x_old = np.linspace(0.0, 1.0, num=len(b), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=max(1, target_len), endpoint=False)
        b = np.interp(x_new, x_old, b).astype(np.float32)

    rms_a = float(np.sqrt(np.mean(a**2))) if len(a) else 0.0
    rms_b = float(np.sqrt(np.mean(b**2))) if len(b) else 0.0
    if rms_b > 1e-4:
        if target_emotion and target_emotion.lower() in EMOTION_TARGET_DBFS:
            target_rms = 10.0 ** (EMOTION_TARGET_DBFS[target_emotion.lower()] / 20.0)
            gain = float(np.clip(target_rms / rms_b, 0.35, 1.6))
            b = soft_limit_peak(b * gain, ceiling=0.891)
        elif rms_a > 1e-4:
            # Cap upward boost (+3 dB) and level internal spikes before crossfading
            b = level_samples_dynamics(b, sr_a, threshold_dbfs=-19.0, ratio=3.0, ceiling=0.891)
            rms_b_lvl = float(np.sqrt(np.mean(b**2)))
            gain = float(np.clip(rms_a / max(rms_b_lvl, 1e-4), 0.65, 1.41))
            b = soft_limit_peak(b * gain, ceiling=0.891)
    a = soft_limit_peak(a, ceiling=0.891)

    fade_samples = min(int(sr_a * crossfade_ms / 1000.0), len(a) // 3, len(b) // 3)
    if fade_samples <= 1:
        return array_to_wav_bytes(np.concatenate([a, b]), sr_a)

    theta = np.linspace(0.0, math.pi / 2.0, num=fade_samples, dtype=np.float32)
    fade_out = np.cos(theta)
    fade_in = np.sin(theta)
    overlap = a[-fade_samples:] * fade_out + b[:fade_samples] * fade_in
    stitched = soft_limit_peak(np.concatenate([a[:-fade_samples], overlap, b[fade_samples:]]), ceiling=0.891)
    return array_to_wav_bytes(stitched, sr_a)


def generate_demo_wav(
    text: str,
    sample_rate: int = 22050,
    base_freq_hz: float = 210.0,
    duration_override_sec: float | None = None,
) -> bytes:
    """Generate a gentle, speech-envelope placeholder WAV for offline demo mode."""
    words = max(1, len(text.split()))
    duration = duration_override_sec if duration_override_sec is not None else min(4.5, max(0.8, words * 0.28))
    n = int(sample_rate * duration)
    t = np.linspace(0.0, duration, num=n, endpoint=False, dtype=np.float32)

    # Subtle syllabic amplitude modulation so the waveform feels alive
    syllable_hz = 3.6
    envelope = 0.5 * (1.0 + np.sin(2.0 * math.pi * syllable_hz * t - math.pi / 2.0))
    # Smooth attack and decay
    ramp = min(int(0.04 * sample_rate), n // 4)
    if ramp > 0:
        envelope[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        envelope[-ramp:] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)

    pitch_wobble = base_freq_hz + 18.0 * np.sin(2.0 * math.pi * 1.1 * t)
    phase = 2.0 * math.pi * np.cumsum(pitch_wobble) / sample_rate
    signal = 0.16 * envelope * (0.75 * np.sin(phase) + 0.25 * np.sin(2.0 * phase))
    return array_to_wav_bytes(signal.astype(np.float32), sample_rate)
