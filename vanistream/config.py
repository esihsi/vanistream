"""Environment-driven configuration for VaniStream."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env_str(key: str, default: str) -> str:
    return os.environ.get(key, default).strip()


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key, "").strip()
    return int(raw) if raw else default


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key, "").strip()
    return float(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    sarvam_api_key: str = ""
    api_base_url: str = "https://api.sarvam.ai"
    mode: str = "auto"  # auto | live | mock

    # Sarvam model IDs
    flash_model: str = "bulbul:v4-flash"
    pro_model: str = "bulbul:v4-pro"
    llm_model: str = "sarvam-105b-conversations"
    prism_model: str = "sarvam-prism"
    stt_model: str = "saaras:v4"

    # Voice & language defaults
    default_language: str = "hi-IN"
    flash_speaker: str = "aparna_hi_customer"
    pro_speaker: str = "aparna_hi_customer"
    speaker_gender: str = "auto"  # auto | female | male
    dict_id: str | None = None

    # Transport & codec
    pro_transport: str = "auto"  # auto | stream | rest
    audio_codec: str = "wav"
    sample_rate: int = 22050

    # Production guardrails
    pro_timeout_sec: float = 90.0
    flash_timeout_sec: float = 20.0
    prism_timeout_sec: float = 1.8
    turn_deadline_sec: float = 35.0
    prism_pro_threshold: float = 0.55
    prism_emotion_score_threshold: float = 1.2
    max_pro_chunk_chars: int = 480
    max_parallel_pro: int = 3
    cb_failure_threshold: int = 2
    cb_cooldown_sec: float = 30.0
    cb_max_cooldown_sec: float = 180.0
    cb_window_sec: float = 60.0
    cb_min_window_requests: int = 6
    cb_failure_rate_threshold: float = 0.5
    cb_jitter_ratio: float = 0.15
    crossfade_ms: int = 45
    warmup_on_start: bool = True
    prewarm_phrases: bool = False

    # Security, quota & ops
    api_token: str | None = None
    session_secret: str | None = None
    rate_limit_rpm: int = 60
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_history_messages: int = 20
    max_history_total_chars: int = 12000
    cache_max_entries: int = 500
    cache_max_bytes: int = 256 * 1024 * 1024  # 256 MB
    cache_mem_max_entries: int = 64
    cache_mem_max_bytes: int = 16 * 1024 * 1024  # 16 MB L1 RAM hot tier
    cache_ttl_sec: float = 86400.0  # 24h
    cache_version: str = "v1"
    telemetry_max_memory: int = 2000
    redact_pii_telemetry: bool = False
    cors_origins: str = ""
    trust_proxy: bool = False

    # Persistence
    cache_dir: Path = Path(".vanistream_cache")
    telemetry_file: Path = Path(".vanistream_cache/telemetry.jsonl")

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def is_live(self) -> bool:
        if self.mode == "mock":
            return False
        if self.mode == "live":
            return True
        return bool(self.sarvam_api_key)

    @property
    def auth_required(self) -> bool:
        return bool(self.api_token)

    @classmethod
    def from_env(cls) -> "Settings":
        dict_id = _env_str("VANISTREAM_DICT_ID", "") or None
        api_token = _env_str("VANISTREAM_API_TOKEN", "") or None
        session_secret = _env_str("VANISTREAM_SESSION_SECRET", "") or None
        redact_raw = _env_str("VANISTREAM_REDACT_PII_TELEMETRY", "false").lower()
        trust_proxy_raw = _env_str("VANISTREAM_TRUST_PROXY", "false").lower()
        warmup_raw = _env_str("VANISTREAM_WARMUP_ON_START", "true").lower()
        prewarm_raw = _env_str("VANISTREAM_PREWARM_PHRASES", "false").lower()
        return cls(
            sarvam_api_key=_env_str("SARVAM_API_KEY", ""),
            api_base_url=_env_str("SARVAM_API_BASE_URL", "https://api.sarvam.ai").rstrip("/"),
            mode=_env_str("VANISTREAM_MODE", "auto").lower(),
            flash_model=_env_str("VANISTREAM_FLASH_MODEL", "bulbul:v4-flash"),
            pro_model=_env_str("VANISTREAM_PRO_MODEL", "bulbul:v4-pro"),
            llm_model=_env_str("VANISTREAM_LLM_MODEL", "sarvam-105b-conversations"),
            prism_model=_env_str("VANISTREAM_PRISM_MODEL", "sarvam-prism"),
            stt_model=_env_str("VANISTREAM_STT_MODEL", "saaras:v4"),
            default_language=_env_str("VANISTREAM_DEFAULT_LANGUAGE", "hi-IN"),
            flash_speaker=_env_str("VANISTREAM_FLASH_SPEAKER", "aparna_hi_customer"),
            pro_speaker=_env_str("VANISTREAM_PRO_SPEAKER", "aparna_hi_customer"),
            speaker_gender=_env_str("VANISTREAM_SPEAKER_GENDER", "auto").lower(),
            dict_id=dict_id,
            pro_transport=_env_str("VANISTREAM_PRO_TRANSPORT", "auto").lower(),
            audio_codec=_env_str("VANISTREAM_AUDIO_CODEC", "wav").lower(),
            sample_rate=_env_int("VANISTREAM_SAMPLE_RATE", 22050),
            pro_timeout_sec=_env_float("VANISTREAM_PRO_TIMEOUT_SEC", 90.0),
            flash_timeout_sec=_env_float("VANISTREAM_FLASH_TIMEOUT_SEC", 20.0),
            prism_timeout_sec=max(0.2, _env_float("VANISTREAM_PRISM_TIMEOUT_SEC", 1.8)),
            turn_deadline_sec=max(2.0, _env_float("VANISTREAM_TURN_DEADLINE_SEC", 35.0)),
            prism_pro_threshold=_env_float("VANISTREAM_PRISM_PRO_THRESHOLD", 0.55),
            prism_emotion_score_threshold=_env_float("VANISTREAM_PRISM_EMOTION_SCORE_THRESHOLD", 1.2),
            max_pro_chunk_chars=_env_int("VANISTREAM_MAX_PRO_CHUNK_CHARS", 480),
            max_parallel_pro=max(1, _env_int("VANISTREAM_MAX_PARALLEL_PRO", 3)),
            cb_failure_threshold=_env_int("VANISTREAM_CB_FAILURE_THRESHOLD", 2),
            cb_cooldown_sec=_env_float("VANISTREAM_CB_COOLDOWN_SEC", 30.0),
            cb_max_cooldown_sec=max(1.0, _env_float("VANISTREAM_CB_MAX_COOLDOWN_SEC", 180.0)),
            cb_window_sec=max(1.0, _env_float("VANISTREAM_CB_WINDOW_SEC", 60.0)),
            cb_min_window_requests=max(1, _env_int("VANISTREAM_CB_MIN_WINDOW_REQUESTS", 6)),
            cb_failure_rate_threshold=min(1.0, max(0.05, _env_float("VANISTREAM_CB_FAILURE_RATE_THRESHOLD", 0.5))),
            cb_jitter_ratio=min(0.5, max(0.0, _env_float("VANISTREAM_CB_JITTER_RATIO", 0.15))),
            crossfade_ms=_env_int("VANISTREAM_CROSSFADE_MS", 45),
            warmup_on_start=warmup_raw in ("1", "true", "yes", "on"),
            prewarm_phrases=prewarm_raw in ("1", "true", "yes", "on"),
            api_token=api_token,
            session_secret=session_secret,
            rate_limit_rpm=max(0, _env_int("VANISTREAM_RATE_LIMIT_RPM", 60)),
            max_upload_bytes=max(1024, _env_int("VANISTREAM_MAX_UPLOAD_BYTES", 10 * 1024 * 1024)),
            max_history_messages=max(2, _env_int("VANISTREAM_MAX_HISTORY_MESSAGES", 20)),
            max_history_total_chars=max(500, _env_int("VANISTREAM_MAX_HISTORY_TOTAL_CHARS", 12000)),
            cache_max_entries=max(0, _env_int("VANISTREAM_CACHE_MAX_ENTRIES", 500)),
            cache_max_bytes=max(0, _env_int("VANISTREAM_CACHE_MAX_BYTES", 256 * 1024 * 1024)),
            cache_mem_max_entries=max(0, _env_int("VANISTREAM_CACHE_MEM_MAX_ENTRIES", 64)),
            cache_mem_max_bytes=max(0, _env_int("VANISTREAM_CACHE_MEM_MAX_BYTES", 16 * 1024 * 1024)),
            cache_ttl_sec=max(0.0, _env_float("VANISTREAM_CACHE_TTL_SEC", 86400.0)),
            cache_version=_env_str("VANISTREAM_CACHE_VERSION", "v1") or "v1",
            telemetry_max_memory=max(50, _env_int("VANISTREAM_TELEMETRY_MAX_MEMORY", 2000)),
            redact_pii_telemetry=redact_raw in ("1", "true", "yes", "on"),
            cors_origins=_env_str("VANISTREAM_CORS_ORIGINS", ""),
            trust_proxy=trust_proxy_raw in ("1", "true", "yes", "on"),
            cache_dir=Path(_env_str("VANISTREAM_CACHE_DIR", ".vanistream_cache")),
            telemetry_file=Path(
                _env_str("VANISTREAM_TELEMETRY_FILE", ".vanistream_cache/telemetry.jsonl")
            ),
            host=_env_str("VANISTREAM_HOST", "0.0.0.0"),
            port=_env_int("VANISTREAM_PORT", 8000),
        )
