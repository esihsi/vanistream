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
    """Disk-backed content-addressable cache with LRU eviction and size caps."""

    def __init__(
        self,
        cache_dir: Path | str,
        max_entries: int = 500,
        max_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _path_for(self, key: str, codec: str) -> Path:
        safe_codec = "".join(ch for ch in codec.lower() if ch.isalnum()) or "bin"
        return self.cache_dir / f"{key}.{safe_codec}"

    def _cache_files(self) -> list[Path]:
        return [
            f
            for f in self.cache_dir.glob("*.*")
            if f.is_file() and f.suffix not in (".jsonl", ".tmp")
        ]

    def _evict_if_needed(self) -> None:
        if self.max_entries <= 0 and self.max_bytes <= 0:
            return
        files = self._cache_files()
        sizes: list[tuple[float, int, Path]] = []
        total_bytes = 0
        for f in files:
            try:
                st = f.stat()
            except OSError:
                continue
            sizes.append((st.st_mtime, st.st_size, f))
            total_bytes += st.st_size
        # Evict oldest-accessed entries first (LRU via mtime touch on get)
        sizes.sort(key=lambda item: item[0])
        count = len(sizes)
        for _mtime, fsize, fpath in sizes:
            over_count = self.max_entries > 0 and count > self.max_entries
            over_bytes = self.max_bytes > 0 and total_bytes > self.max_bytes
            if not (over_count or over_bytes):
                break
            try:
                fpath.unlink(missing_ok=True)
                count -= 1
                total_bytes -= fsize
                self.evictions += 1
            except OSError:
                continue

    def get(self, spec: CacheKeySpec) -> bytes | None:
        path = self._path_for(spec.digest(), spec.codec)
        if path.exists():
            data = path.read_bytes()
            if not data or (data.startswith(b"RIFF") and len(data) <= 44):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
                self.misses += 1
                return None
            self.hits += 1
            try:
                path.touch()
            except OSError:
                pass
            return data
        self.misses += 1
        return None

    def put(self, spec: CacheKeySpec, audio_bytes: bytes) -> str:
        if not audio_bytes or (audio_bytes.startswith(b"RIFF") and len(audio_bytes) <= 44):
            return ""
        key = spec.digest()
        path = self._path_for(key, spec.codec)
        tmp = path.with_suffix(f"{path.suffix}.tmp")
        tmp.write_bytes(audio_bytes)
        tmp.replace(path)
        self._evict_if_needed()
        return key

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    def stats(self) -> dict[str, int | float]:
        files = self._cache_files()
        bytes_used = 0
        for f in files:
            try:
                bytes_used += f.stat().st_size
            except OSError:
                continue
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "entries": len(files),
            "bytes_used": bytes_used,
            "evictions": self.evictions,
        }
