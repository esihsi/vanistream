"""Two-tier content-addressable audio cache (L1 RAM LRU + L2 disk LRU) with Unicode-normalized keys."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import unicodedata
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_WS_RE = re.compile(r"\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?।۔؟;])\s+")


def normalize_cache_text(text: str) -> str:
    """Canonicalize text for cache hashing without altering spoken prosody or tags."""
    nfc = unicodedata.normalize("NFC", text or "")
    cleaned = _ZERO_WIDTH_RE.sub("", nfc).replace("\u00a0", " ")
    return _WS_RE.sub(" ", cleaned).strip()


def split_cache_clauses(text: str, *, min_chars: int = 12) -> list[str]:
    """Split untagged text into cacheable sentence/clause units, keeping punctuation intact."""
    cleaned = normalize_cache_text(text)
    if not cleaned or "<" in cleaned or "[" in cleaned:
        return [cleaned] if cleaned else []
    raw_parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(cleaned) if p.strip()]
    if len(raw_parts) <= 1:
        return raw_parts
    merged: list[str] = []
    for part in raw_parts:
        if merged and len(merged[-1]) < min_chars:
            merged[-1] = f"{merged[-1]} {part}"
        elif merged and len(part) < min_chars:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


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
                "text": normalize_cache_text(self.text),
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
    """Two-tier content-addressable cache: L1 RAM hot LRU + L2 disk LRU with TTL & atomic writes."""

    def __init__(
        self,
        cache_dir: Path | str,
        max_entries: int = 500,
        max_bytes: int = 256 * 1024 * 1024,
        ttl_sec: float = 0.0,
        clock=time.time,
        *,
        mem_max_entries: int = 64,
        mem_max_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.mem_max_entries = max(0, mem_max_entries)
        self.mem_max_bytes = max(0, mem_max_bytes)
        self.ttl_sec = max(0.0, ttl_sec)
        self._clock = clock
        self.hits = 0
        self.mem_hits = 0
        self.misses = 0
        self.evictions = 0
        # OrderedDict maps cache_key -> (path, byte_size, mtime_epoch); oldest first.
        self._index: OrderedDict[str, tuple[Path, int, float]] = OrderedDict()
        self._total_bytes = 0
        # L1 hot RAM LRU: cache_key -> (audio_bytes, inserted_at)
        self._mem: OrderedDict[str, tuple[bytes, float]] = OrderedDict()
        self._mem_bytes = 0
        # Optional sidecar analysis metadata (avoids re-running numpy analyze_wav on cache hits)
        self._meta: OrderedDict[str, Any] = OrderedDict()
        self._load_index()

    def _path_for(self, key: str, codec: str) -> Path:
        safe_codec = "".join(ch for ch in codec.lower() if ch.isalnum()) or "bin"
        return self.cache_dir / f"{key}.{safe_codec}"

    def _mem_put(self, key: str, data: bytes, inserted_at: float) -> None:
        if self.mem_max_entries <= 0 or self.mem_max_bytes <= 0:
            return
        if len(data) > self.mem_max_bytes:
            return
        old = self._mem.pop(key, None)
        if old is not None:
            self._mem_bytes = max(0, self._mem_bytes - len(old[0]))
        self._mem[key] = (data, inserted_at)
        self._mem_bytes += len(data)
        self._mem.move_to_end(key)
        while self._mem and (len(self._mem) > self.mem_max_entries or self._mem_bytes > self.mem_max_bytes):
            _, (evicted, _) = self._mem.popitem(last=False)
            self._mem_bytes = max(0, self._mem_bytes - len(evicted))

    def _mem_remove(self, key: str) -> None:
        old = self._mem.pop(key, None)
        if old is not None:
            self._mem_bytes = max(0, self._mem_bytes - len(old[0]))

    def get_meta(self, spec: CacheKeySpec) -> Any | None:
        key = spec.digest()
        val = self._meta.get(key)
        if val is not None:
            self._meta.move_to_end(key)
        return val

    def put_meta(self, spec: CacheKeySpec, meta: Any) -> None:
        if self.max_entries <= 0:
            return
        key = spec.digest()
        self._meta[key] = meta
        self._meta.move_to_end(key)
        while len(self._meta) > max(1, self.max_entries):
            self._meta.popitem(last=False)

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
        self._mem_remove(key)
        self._meta.pop(key, None)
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

    def _check_mem(self, key: str) -> bytes | None:
        mem_item = self._mem.get(key)
        if mem_item is None:
            return None
        data, inserted_at = mem_item
        if self.ttl_sec > 0 and (self._clock() - inserted_at) >= self.ttl_sec:
            self._remove_entry(key, unlink_file=True, count_eviction=True)
            return None
        self._mem.move_to_end(key)
        if key in self._index:
            self._index.move_to_end(key)
        self.hits += 1
        self.mem_hits += 1
        return data

    def get(self, spec: CacheKeySpec, *, count_miss: bool = True) -> bytes | None:
        key = spec.digest()
        hot = self._check_mem(key)
        if hot is not None:
            return hot
        entry = self._index.get(key)
        if entry is None:
            if count_miss:
                self.misses += 1
            return None
        path, _size, inserted_at = entry
        if self.ttl_sec > 0 and (self._clock() - inserted_at) >= self.ttl_sec:
            self._remove_entry(key, unlink_file=True, count_eviction=True)
            if count_miss:
                self.misses += 1
            return None
        try:
            data = path.read_bytes()
        except OSError:
            self._remove_entry(key, unlink_file=False)
            if count_miss:
                self.misses += 1
            return None
        if not data or (data.startswith(b"RIFF") and len(data) <= 44):
            self._remove_entry(key, unlink_file=True)
            if count_miss:
                self.misses += 1
            return None
        self._index.move_to_end(key)
        self._mem_put(key, data, inserted_at)
        self.hits += 1
        return data

    async def aget(self, spec: CacheKeySpec, *, count_miss: bool = True) -> bytes | None:
        """Non-blocking cache lookup: L1 RAM served inline, L2 disk offloaded to worker thread."""
        key = spec.digest()
        hot = self._check_mem(key)
        if hot is not None:
            return hot
        entry = self._index.get(key)
        if entry is None:
            if count_miss:
                self.misses += 1
            return None
        path, _size, inserted_at = entry
        if self.ttl_sec > 0 and (self._clock() - inserted_at) >= self.ttl_sec:
            self._remove_entry(key, unlink_file=False, count_eviction=True)
            await asyncio.to_thread(path.unlink, missing_ok=True)
            if count_miss:
                self.misses += 1
            return None
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except OSError:
            self._remove_entry(key, unlink_file=False)
            if count_miss:
                self.misses += 1
            return None
        if not data or (data.startswith(b"RIFF") and len(data) <= 44):
            self._remove_entry(key, unlink_file=False)
            await asyncio.to_thread(path.unlink, missing_ok=True)
            if count_miss:
                self.misses += 1
            return None
        self._index.move_to_end(key)
        self._mem_put(key, data, inserted_at)
        self.hits += 1
        return data

    def _write_disk_atomic(self, key: str, codec: str, audio_bytes: bytes) -> Path:
        path = self._path_for(key, codec)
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
        return path

    def put(self, spec: CacheKeySpec, audio_bytes: bytes) -> str:
        if not audio_bytes or (audio_bytes.startswith(b"RIFF") and len(audio_bytes) <= 44):
            return ""
        key = spec.digest()
        path = self._write_disk_atomic(key, spec.codec, audio_bytes)
        now = self._clock()
        if key in self._index:
            self._remove_entry(key, unlink_file=False)
        self._index[key] = (path, len(audio_bytes), now)
        self._total_bytes += len(audio_bytes)
        self._index.move_to_end(key)
        self._mem_put(key, audio_bytes, now)
        self._evict_if_needed()
        return key

    async def aput(self, spec: CacheKeySpec, audio_bytes: bytes) -> str:
        """Non-blocking atomic write to L2 disk + synchronous L1 RAM promotion."""
        if not audio_bytes or (audio_bytes.startswith(b"RIFF") and len(audio_bytes) <= 44):
            return ""
        key = spec.digest()
        path = await asyncio.to_thread(self._write_disk_atomic, key, spec.codec, audio_bytes)
        now = self._clock()
        if key in self._index:
            self._remove_entry(key, unlink_file=False)
        self._index[key] = (path, len(audio_bytes), now)
        self._total_bytes += len(audio_bytes)
        self._index.move_to_end(key)
        self._mem_put(key, audio_bytes, now)
        self._evict_if_needed()
        return key

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0

    def stats(self) -> dict[str, int | float]:
        return {
            "hits": self.hits,
            "mem_hits": self.mem_hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "entries": len(self._index),
            "mem_entries": len(self._mem),
            "bytes_used": self._total_bytes,
            "mem_bytes_used": self._mem_bytes,
            "evictions": self.evictions,
        }
