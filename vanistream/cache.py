"""Content-addressable audio cache fixing `enable_cached_responses` being a no-op."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CacheKeySpec:
    model: str
    speaker: str
    language_code: str
    text: str
    pace: float = 1.0
    pitch: float = 0.0
    loudness: float = 1.0
    codec: str = "wav"
    sample_rate: int = 22050
    dict_id: str | None = None
    backend: str = ""

    def digest(self) -> str:
        payload = json.dumps(
            {
                "backend": self.backend,
                "model": self.model,
                "speaker": self.speaker,
                "language_code": self.language_code,
                "text": self.text,
                "pace": round(self.pace, 3),
                "pitch": round(self.pitch, 3),
                "loudness": round(self.loudness, 3),
                "codec": self.codec,
                "sample_rate": self.sample_rate,
                "dict_id": self.dict_id or "",
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class AudioCache:
    """Simple disk-backed content-addressable cache with hit/miss counters."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path_for(self, key: str, codec: str) -> Path:
        return self.cache_dir / f"{key}.{codec}"

    def get(self, spec: CacheKeySpec) -> bytes | None:
        path = self._path_for(spec.digest(), spec.codec)
        if path.exists():
            self.hits += 1
            return path.read_bytes()
        self.misses += 1
        return None

    def put(self, spec: CacheKeySpec, audio_bytes: bytes) -> str:
        key = spec.digest()
        path = self._path_for(key, spec.codec)
        tmp = path.with_suffix(f".{spec.codec}.tmp")
        tmp.write_bytes(audio_bytes)
        tmp.replace(path)
        return key

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    def stats(self) -> dict[str, int | float]:
        files = list(f for f in self.cache_dir.glob("*.*") if f.suffix not in (".jsonl", ".tmp"))
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "entries": len(files),
        }
