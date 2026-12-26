"""Content-addressable audio cache fixing `enable_cached_responses` being a no-op."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections import OrderedDict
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
    version: str = "v1"

    def digest(self) -> str:
        payload = json.dumps(
            {
                "version": self.version,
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
    """Disk-backed content-addressable cache with O(1) in-memory LRU eviction, TTL, and atomic writes."""

    def __init__(
        self,
        cache_dir: Path | str,
        max_entries: int = 500,
        max_bytes: int = 256 * 1024 * 1024,
        ttl_sec: float = 0.0,
        clock=time.time,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.ttl_sec = max(0.0, ttl_sec)
        self._clock = clock
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        # OrderedDict maps cache_key -> (path, byte_size, mtime_epoch); oldest first.
        self._index: OrderedDict[str, tuple[Path, int, float]] = OrderedDict()
        self._total_bytes = 0
        self._load_index()

    def _path_for(self, key: str, codec: str) -> Path:
        safe_codec = "".join(ch for ch in codec.lower() if ch.isalnum()) or "bin"
        return self.cache_dir / f"{key}.{safe_codec}"

    def _load_index(self) -> None:
        entries: list[tuple[float, str, Path, int]] = []
        for f in self.cache_dir.glob("*.*"):
            if not f.is_file() or f.suffix in (".jsonl", ".tmp") or f.name.startswith("."):
                continue
            try:
                st = f.stat()
            except OSError:
                continue
            entries.append((st.st_mtime, f.stem, f, st.st_size))
        entries.sort(key=lambda item: item[0])
        for mtime, key, path, size in entries:
            self._index[key] = (path, size, mtime)
            self._total_bytes += size
        self._evict_if_needed()

    def _remove_entry(self, key: str, *, unlink_file: bool = True, count_eviction: bool = False) -> None:
        item = self._index.pop(key, None)
        if item is None:
            return
        path, size, _mtime = item
        self._total_bytes = max(0, self._total_bytes - size)
        if unlink_file:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if count_eviction:
            self.evictions += 1

    def _evict_if_needed(self) -> None:
        if self.max_entries <= 0 and self.max_bytes <= 0:
            return
        while self._index:
            over_count = self.max_entries > 0 and len(self._index) > self.max_entries
            over_bytes = self.max_bytes > 0 and self._total_bytes > self.max_bytes
            if not (over_count or over_bytes):
                break
            oldest_key = next(iter(self._index))
            self._remove_entry(oldest_key, unlink_file=True, count_eviction=True)

    def get(self, spec: CacheKeySpec) -> bytes | None:
        key = spec.digest()
        entry = self._index.get(key)
        if entry is None:
            self.misses += 1
            return None
        path, _size, inserted_at = entry
        if self.ttl_sec > 0 and (self._clock() - inserted_at) >= self.ttl_sec:
            self._remove_entry(key, unlink_file=True, count_eviction=True)
            self.misses += 1
            return None
        try:
            data = path.read_bytes()
        except OSError:
            self._remove_entry(key, unlink_file=False)
            self.misses += 1
            return None
        if not data or (data.startswith(b"RIFF") and len(data) <= 44):
            self._remove_entry(key, unlink_file=True)
            self.misses += 1
            return None
        self._index.move_to_end(key)
        self.hits += 1
        return data

    def put(self, spec: CacheKeySpec, audio_bytes: bytes) -> str:
        if not audio_bytes or (audio_bytes.startswith(b"RIFF") and len(audio_bytes) <= 44):
            return ""
        key = spec.digest()
        path = self._path_for(key, spec.codec)
        tmp = self.cache_dir / f".{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp.write_bytes(audio_bytes)
            tmp.replace(path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        if key in self._index:
            self._remove_entry(key, unlink_file=False)
        self._index[key] = (path, len(audio_bytes), self._clock())
        self._total_bytes += len(audio_bytes)
        self._index.move_to_end(key)
        self._evict_if_needed()
        return key

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    def stats(self) -> dict[str, int | float]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "entries": len(self._index),
            "bytes_used": self._total_bytes,
            "evictions": self.evictions,
        }
