"""VaniStream Orchestrator: Speculative Flash-to-Pro Hybrid Streaming Runtime.

Per-turn pipeline:
  1. Sarvam Prism (~45ms) decides whether the turn merits bulbul:v4-pro acting.
  2. Sarvam 105B (or direct script mode) splits the reply into:
       - Beat 1 (Flash runway): full natural opening sentence (~3-5s audio, zero tags)
       - Beat 2+ (Pro payload): expressive tagged lines (<=480 chars each)
  3. Deterministic Pre-TTS Compiler normalizes dates/INR/entities (enable_preprocessing fix).
  4. Content-addressable AudioCache short-circuits repeated phrases (enable_cached_responses fix).
  5. Flash plays Beat 1 immediately while Pro streams/prefetches Beat 2 in parallel.
  6. CircuitBreaker automatically degrades Pro -> Flash on 429/503/timeout.
  7. Active turn registry enables instant barge-in cancellation of upstream HTTP streams.
  8. Lightweight DSP sanity invariants + x-tts-warnings log straight into TelemetryStore.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Protocol

import httpx

from .cache import AudioCache, CacheKeySpec, split_cache_clauses
from .circuit_breaker import CircuitBreaker, KeyedCircuitBreaker
from .compiler import (
    compile_script,
    detect_nested_emotion_conflicts,
    dominant_emotion,
    extract_tags,
    flatten_conflicting_emotions,
    split_flash_and_pro_beats,
    strip_tags,
)
from .config import Settings
from .dsp import (
    AcousticReport,
    WavPCMStream,
    analyze_wav,
    array_to_wav_bytes,
    level_wav_dynamics,
    match_rms_and_crossfade,
    soft_limit_pcm16_bytes,
    soft_limit_peak,
    wav_bytes_to_array,
)
from .languages import (
    detect_language_from_text,
    detect_mixed_indic_scripts,
    get_empty_fallback_text,
    get_static_phrases,
)
from .sarvam_client import (
    MockSarvamClient,
    PrismDecision,
    SarvamAPIError,
    SarvamClient,
    TTSResult,
    infer_speaker_gender,
)
from .telemetry import TelemetryStore, TurnTelemetry

_HOSTILE_TAG_RE = re.compile(r"</?(?:angry|shout)>", re.I)


class CancellationBus(Protocol):
    """Multi-replica cancellation seam (swap InMemoryCancellationBus for Redis Pub/Sub at scale)."""

    def register(self, turn_id: str, owner_id: str, task: asyncio.Task[Any]) -> None: ...
    def unregister(self, turn_id: str, task: asyncio.Task[Any]) -> None: ...
    def is_active(self, turn_id: str) -> bool: ...
    def cancel(self, turn_id: str, *, owner_id: str | None = None) -> int: ...
    def active_count(self) -> int: ...
    def active_count_for_user(self, user_id: str) -> int: ...
    def get_owner(self, turn_id: str) -> str | None: ...
    def all_tasks(self) -> list[asyncio.Task[Any]]: ...


class InMemoryCancellationBus:
    """Single-process turn registry implementing CancellationBus."""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._owners: dict[str, str] = {}

    def register(self, turn_id: str, owner_id: str, task: asyncio.Task[Any]) -> None:
        self._tasks[turn_id] = task
        self._owners[turn_id] = owner_id

    def unregister(self, turn_id: str, task: asyncio.Task[Any]) -> None:
        if self._tasks.get(turn_id) is task:
            del self._tasks[turn_id]
            self._owners.pop(turn_id, None)

    def is_active(self, turn_id: str) -> bool:
        task = self._tasks.get(turn_id)
        return task is not None and not task.done()

    def cancel(self, turn_id: str, *, owner_id: str | None = None) -> int:
        task = self._tasks.get(turn_id)
        if task is None or task.done():
            return 0
        if owner_id is not None and self._owners.get(turn_id) != owner_id:
            return -1
        task.cancel()
        return 1

    def active_count(self) -> int:
        return sum(1 for t in self._tasks.values() if not t.done())

    def active_count_for_user(self, user_id: str) -> int:
        return sum(
            1
            for tid, task in self._tasks.items()
            if not task.done() and self._owners.get(tid) == user_id
        )

    def get_owner(self, turn_id: str) -> str | None:
        task = self._tasks.get(turn_id)
        if task is None or task.done():
            return None
        return self._owners.get(turn_id)

    def all_tasks(self) -> list[asyncio.Task[Any]]:
        return list(self._tasks.values())


@dataclass
class TurnRequest:
    text: str
    mode: str = "vanistream"  # vanistream | raw_pro | flash_only
    language_code: str | None = None
    language_explicit: bool = False  # True when the client supplied language_code
    direct_script: bool = False  # If True, bypass LLM and perform user's text directly
    sanitize_tags: bool = True  # Flatten nested/cross-closed conflicting tags before calling Pro
    flash_speaker: str | None = None
    pro_speaker: str | None = None
    turn_id: str | None = None
    history: list[dict[str, str]] = field(default_factory=list)
    user_id: str = "legacy"
    binary_chunks: bool = False


def should_route_to_pro(
    prism: PrismDecision,
    *,
    prob_threshold: float = 0.55,
    emotion_score_threshold: float = 1.2,
) -> tuple[bool, str]:
    """Decide Flash vs Pro using both Prism binary `noul` and `choice`+`score`.

    Live Finding 10 showed `sarvam-prism` got 8/8 customer-support moods right via
    `choice`+`score` while binary `noul` stayed under 0.55 on all 5 emotional turns.
    """
    if prism.route_to_pro_prob >= prob_threshold:
        return True, "noul"
    if prism.emotion != "neutral" and prism.acting_score >= emotion_score_threshold:
        return True, "emotion_score_rescue"
    return False, "neutral_flash"


def _language_from_history(
    history: list[dict[str, str]] | None,
) -> str | None:
    """Best-effort language recovery from the most recent user/assistant turn.

    Used when the client does not send an explicit language_code, so a
    mid-conversation language switch is carried forward instead of snapping
    back to the static default.
    """
    if not history:
        return None
    for item in reversed(history):
        content = str(item.get("content", "")).strip()
        role = str(item.get("role", "")).strip().lower()
        if role in ("user", "assistant") and content:
            detected = detect_language_from_text(content)
            if detected:
                return detected
    return None


class VaniStreamOrchestrator:
    def __init__(
        self,
        settings: Settings,
        client: SarvamClient | MockSarvamClient | None = None,
        cache: AudioCache | None = None,
        breaker: CircuitBreaker | None = None,
        telemetry: TelemetryStore | None = None,
        cancel_bus: CancellationBus | None = None,
        segment_breakers: KeyedCircuitBreaker | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or (SarvamClient(settings) if settings.is_live else MockSarvamClient(settings))
        self.cache = cache or AudioCache(
            settings.cache_dir,
            max_entries=settings.cache_max_entries,
            max_bytes=settings.cache_max_bytes,
            ttl_sec=settings.cache_ttl_sec,
            mem_max_entries=settings.cache_mem_max_entries,
            mem_max_bytes=settings.cache_mem_max_bytes,
        )
        self.breaker = breaker or CircuitBreaker(
            failure_threshold=settings.cb_failure_threshold,
            cooldown_sec=settings.cb_cooldown_sec,
            window_sec=settings.cb_window_sec,
            min_window_requests=settings.cb_min_window_requests,
            failure_rate_threshold=settings.cb_failure_rate_threshold,
            backoff_factor=2.0,
            max_cooldown_sec=settings.cb_max_cooldown_sec,
            jitter_ratio=settings.cb_jitter_ratio,
        )
        self.segment_breakers = segment_breakers or KeyedCircuitBreaker(
            failure_threshold=max(2, settings.cb_failure_threshold),
            cooldown_sec=min(15.0, settings.cb_cooldown_sec),
            max_cooldown_sec=settings.cb_max_cooldown_sec,
            window_sec=settings.cb_window_sec,
            min_window_requests=settings.cb_min_window_requests,
            failure_rate_threshold=settings.cb_failure_rate_threshold,
            backoff_factor=2.0,
            jitter_ratio=settings.cb_jitter_ratio,
        )
        self.llm_breaker = CircuitBreaker(
            failure_threshold=max(2, settings.cb_failure_threshold),
            cooldown_sec=min(15.0, settings.cb_cooldown_sec),
            window_sec=settings.cb_window_sec,
            min_window_requests=settings.cb_min_window_requests,
            failure_rate_threshold=settings.cb_failure_rate_threshold,
            backoff_factor=2.0,
            max_cooldown_sec=settings.cb_max_cooldown_sec,
            jitter_ratio=settings.cb_jitter_ratio,
        )
        self.stt_breaker = CircuitBreaker(
            failure_threshold=max(2, settings.cb_failure_threshold),
            cooldown_sec=min(15.0, settings.cb_cooldown_sec),
            window_sec=settings.cb_window_sec,
            min_window_requests=settings.cb_min_window_requests,
            failure_rate_threshold=settings.cb_failure_rate_threshold,
            backoff_factor=2.0,
            max_cooldown_sec=settings.cb_max_cooldown_sec,
            jitter_ratio=settings.cb_jitter_ratio,
        )
        self.telemetry = telemetry or TelemetryStore(
            settings.telemetry_file,
            max_memory=settings.telemetry_max_memory,
            redact_pii=settings.redact_pii_telemetry,
        )
        self.cancel_bus: CancellationBus = cancel_bus or InMemoryCancellationBus()
        self._pro_sem = asyncio.Semaphore(max(1, settings.max_parallel_pro))
        self._synth_locks: dict[str, tuple[asyncio.Lock, int]] = {}

    @property
    def active_turns(self) -> int:
        return self.cancel_bus.active_count()

    def active_turns_for_user(self, user_id: str) -> int:
        return self.cancel_bus.active_count_for_user(user_id)

    def get_turn_owner(self, turn_id: str) -> str | None:
        return self.cancel_bus.get_owner(turn_id)

    async def warmup(self) -> float | None:
        """Warm upstream TLS + Sarvam Prism worker without failing startup on transient errors."""
        try:
            return await self.client.warmup()
        except Exception:
            return None

    async def shutdown(self) -> None:
        """Gracefully cancel all active turns and close upstream HTTP connections."""
        pending = self.cancel_bus.all_tasks()
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self.client.aclose()

    def is_turn_active(self, turn_id: str) -> bool:
        return self.cancel_bus.is_active(turn_id)

    def cancel_turn(self, turn_id: str, *, owner_id: str | None = None) -> int:
        """Barge-in: cancel the whole turn, scoped to its owner when owner_id is provided."""
        return self.cancel_bus.cancel(turn_id, owner_id=owner_id)

    def _cache_spec(self, *, text: str, model: str, speaker: str, language_code: str) -> CacheKeySpec:
        return CacheKeySpec(
            model=model,
            speaker=speaker,
            language_code=language_code,
            text=text,
            # Demo tones must never be served as real speech in live mode.
            backend="mock" if isinstance(self.client, MockSarvamClient) else self.settings.api_base_url,
            codec=self.settings.audio_codec,
            sample_rate=self.settings.sample_rate,
            dict_id=self.settings.dict_id,
            version=self.settings.cache_version,
        )

    async def prewarm_phrase_bank(
        self,
        languages: list[str] | None = None,
        *,
        max_phrases: int = 12,
    ) -> int:
        """Pre-warm localized fallback/ack phrases into L1 RAM + L2 disk Flash cache."""
        target_langs = languages or [self.settings.default_language, "en-IN"]
        warmed = 0
        for lang in target_langs:
            for phrase in get_static_phrases(lang):
                if warmed >= max_phrases:
                    return warmed
                spec = self._cache_spec(
                    text=phrase,
                    model=self.settings.flash_model,
                    speaker=self.settings.flash_speaker,
                    language_code=lang,
                )
                if await self.cache.aget(spec, count_miss=False) is not None:
                    continue
                try:
                    await self._synthesize_with_cache(
                        text=phrase,
                        model=self.settings.flash_model,
                        speaker=self.settings.flash_speaker,
                        language_code=lang,
                        prefer_stream=False,
                        timeout_sec=min(10.0, self.settings.flash_timeout_sec),
                    )
                    warmed += 1
                except Exception:
                    continue
        return warmed

    async def _synthesize_with_cache(
        self,
        *,
        text: str,
        model: str,
        speaker: str,
        language_code: str,
        prefer_stream: bool,
        timeout_sec: float | None = None,
        on_chunk: Callable[[bytes], None] | None = None,
    ) -> tuple[TTSResult, bool]:
        spec = self._cache_spec(text=text, model=model, speaker=speaker, language_code=language_code)
        key = spec.digest()
        cached = await self.cache.aget(spec)
        if cached is not None:
            return (
                TTSResult(
                    audio_bytes=cached,
                    codec=self.settings.audio_codec,
                    sample_rate=self.settings.sample_rate,
                    model=model,
                    speaker=speaker,
                    transport="cache",
                    ttfa_ms=1.0,
                    total_ms=1.0,
                ),
                True,
            )

        # Clause-level cache hit for untagged Flash WAV replies (zero extra upstream calls).
        if (
            model == self.settings.flash_model
            and self.settings.audio_codec == "wav"
            and "<" not in text
            and "[" not in text
        ):
            clauses = split_cache_clauses(text)
            if len(clauses) >= 2:
                clause_audios: list[bytes] = []
                all_hit = True
                for clause in clauses:
                    c_spec = self._cache_spec(
                        text=clause, model=model, speaker=speaker, language_code=language_code
                    )
                    c_audio = await self.cache.aget(c_spec, count_miss=False)
                    if c_audio is None:
                        all_hit = False
                        break
                    clause_audios.append(c_audio)
                if all_hit and clause_audios:
                    def _stitch_clauses(parts: list[bytes]) -> bytes:
                        out = parts[0]
                        for nxt in parts[1:]:
                            out = match_rms_and_crossfade(out, nxt, crossfade_ms=20)
                        return out

                    stitched_wav = await asyncio.to_thread(_stitch_clauses, clause_audios)
                    await self.cache.aput(spec, stitched_wav)
                    return (
                        TTSResult(
                            audio_bytes=stitched_wav,
                            codec=self.settings.audio_codec,
                            sample_rate=self.settings.sample_rate,
                            model=model,
                            speaker=speaker,
                            transport="cache_clauses",
                            ttfa_ms=1.5,
                            total_ms=2.0,
                        ),
                        True,
                    )

        lock, refs = self._synth_locks.get(key, (asyncio.Lock(), 0))
        self._synth_locks[key] = (lock, refs + 1)
        try:
            async with lock:
                # Re-check after acquiring single-flight lock so concurrent identical turns reuse audio.
                cached = await self.cache.aget(spec, count_miss=False)
                if cached is not None:
                    return (
                        TTSResult(
                            audio_bytes=cached,
                            codec=self.settings.audio_codec,
                            sample_rate=self.settings.sample_rate,
                            model=model,
                            speaker=speaker,
                            transport="cache",
                            ttfa_ms=1.0,
                            total_ms=1.0,
                        ),
                        True,
                    )

                model_cap = self.settings.pro_timeout_sec if "pro" in model else self.settings.flash_timeout_sec
                call_timeout = min(model_cap, max(1.0, timeout_sec)) if timeout_sec is not None else None
                call_kw: dict[str, Any] = {}
                if call_timeout is not None:
                    call_kw["timeout_sec"] = call_timeout

                if prefer_stream:
                    try:
                        res = await self.client.tts_stream(
                            text=text,
                            model=model,
                            speaker=speaker,
                            language_code=language_code,
                            on_chunk=on_chunk,
                            **call_kw,
                        )
                    except SarvamAPIError as exc:
                        # If /stream is disabled on bulbul:v4-pro (HTTP 400/404), auto-fallback to REST
                        if exc.status_code in (400, 404, 405, 501):
                            res = await self.client.tts_rest(
                                text=text,
                                model=model,
                                speaker=speaker,
                                language_code=language_code,
                                **call_kw,
                            )
                        else:
                            raise
                else:
                    res = await self.client.tts_rest(
                        text=text,
                        model=model,
                        speaker=speaker,
                        language_code=language_code,
                        **call_kw,
                    )

                await self.cache.aput(spec, res.audio_bytes)
                return res, False
        finally:
            cur_lock, cur_refs = self._synth_locks[key]
            if cur_refs <= 1:
                self._synth_locks.pop(key, None)
            else:
                self._synth_locks[key] = (cur_lock, cur_refs - 1)

    def _safe_analyze(self, audio_bytes: bytes, source_text: str) -> AcousticReport | None:
        if self.settings.audio_codec != "wav" or not audio_bytes:
            return None
        try:
            return analyze_wav(audio_bytes, source_text)
        except Exception:
            return None

    async def run_turn_events(self, req: TurnRequest) -> AsyncIterator[dict[str, Any]]:
        """Yield stage events for SSE/WS. The turn runs as one task, so it has one kill switch."""
        turn_id = req.turn_id or uuid.uuid4().hex[:10]
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        task = asyncio.create_task(self._run_turn(req, turn_id, queue.put_nowait))
        task.add_done_callback(lambda _: queue.put_nowait(None))
        self.cancel_bus.register(turn_id, req.user_id, task)
        try:
            while (event := await queue.get()) is not None:
                yield event
            if not task.cancelled():
                task.result()
        finally:
            # Also reached when the HTTP/WS client disconnects: stop spending quota.
            task.cancel()
            self.cancel_bus.unregister(turn_id, task)

    async def _run_turn(
        self, req: TurnRequest, turn_id: str, emit: Callable[[dict[str, Any]], None]
    ) -> None:
        cfg = self.settings
        # Language resolution: explicit client choice > auto-detect from user text
        # > last language used in conversation history > static default.
        # This lets a user switch languages mid-conversation without resetting.
        lang = cfg.default_language
        language_explicit = bool(req.language_explicit and req.language_code)
        if language_explicit:
            lang = req.language_code
        else:
            detected = detect_language_from_text(req.text)
            if detected:
                lang = detected
            else:
                hist_lang = _language_from_history(req.history)
                if hist_lang:
                    lang = hist_lang
        flash_speaker = req.flash_speaker or cfg.flash_speaker
        pro_speaker = req.pro_speaker or cfg.pro_speaker
        t0 = time.perf_counter()

        def elapsed() -> float:
            return (time.perf_counter() - t0) * 1000.0

        rec = TurnTelemetry(
            turn_id=turn_id, timestamp=time.time(), mode=req.mode, live_api=cfg.is_live,
            user_text=req.text, language_code=lang, prism_route="flash",
            prism_pro_probability=0.0, prism_emotion="neutral", prism_latency_ms=0.0,
            llm_latency_ms=0.0, flash_ttfa_ms=None, pro_ttfa_ms=None, perceived_ttfa_ms=0.0,
            total_turn_ms=0.0, cache_hit_opener=False, cache_hit_pro=False,
            pro_transport="skipped", user_id=req.user_id,
        )
        deadline_mono = time.monotonic() + cfg.turn_deadline_sec

        def remaining_sec() -> float:
            return max(0.5, deadline_mono - time.monotonic())

        seg_key = f"{cfg.pro_model}:{lang}"
        tasks: list[asyncio.Task[Any]] = []
        probe_claimed = False
        seg_probe_claimed = False
        llm_probe_claimed = False
        llm_probe_settled = False
        probe_settled = False
        emit({"event": "turn_started", "turn_id": turn_id, "user_id": req.user_id, "mode": req.mode,
              "live_api": cfg.is_live, "breaker": self.breaker.snapshot().state})
        try:
            prefer_pro_stream = cfg.pro_transport in ("auto", "stream")

            def start(text: str, pro: bool):
                """Start synthesis; raw PCM lands in a queue and DSP limiting runs off-loop."""
                feed: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
                wav = WavPCMStream()
                pending = bytearray()
                first_audio: list[float] = []

                def flush() -> None:
                    if pending:
                        feed.put_nowait({"raw_pcm": bytes(pending),
                                         "sample_rate": wav.sample_rate, "channels": wav.channels})
                        pending.clear()

                def on_chunk(data: bytes) -> None:
                    pending.extend(wav.feed(data))
                    # Batch to about 100 ms so SSE/WS isn't flooded with tiny frames.
                    if pending and len(pending) >= wav.sample_rate * wav.channels // 5:
                        if not first_audio:
                            first_audio.append(elapsed())
                        flush()

                async def job():
                    async def _call():
                        return await self._synthesize_with_cache(
                            text=text, model=cfg.pro_model if pro else cfg.flash_model,
                            speaker=pro_speaker if pro else flash_speaker, language_code=lang,
                            prefer_stream=prefer_pro_stream if pro else True,
                            timeout_sec=remaining_sec(),
                            on_chunk=on_chunk if cfg.audio_codec == "wav" else None)

                    if pro:
                        async with self._pro_sem:
                            res, cached = await _call()
                    else:
                        res, cached = await _call()
                    if pending and not first_audio:
                        first_audio.append(elapsed())
                    flush()
                    return res, cached, first_audio[0] if first_audio else elapsed()

                task = asyncio.create_task(job())
                task.add_done_callback(lambda _: feed.put_nowait(None))
                tasks.append(task)
                return task, feed

            async def _emit_audio_chunk(
                *, index: int, seg_name: str, seg_model: str, target_emo: str, part: dict[str, Any]
            ) -> None:
                safe_pcm = await asyncio.to_thread(
                    soft_limit_pcm16_bytes, part["raw_pcm"], ceiling=0.891
                )
                payload_chunk: dict[str, Any] = {
                    "event": "audio_chunk",
                    "turn_id": turn_id,
                    "index": index,
                    "segment": seg_name,
                    "model": seg_model,
                    "target_emotion": target_emo,
                    "sample_rate": part["sample_rate"],
                    "channels": part["channels"],
                }
                if req.binary_chunks:
                    payload_chunk["pcm_bytes"] = safe_pcm
                else:
                    payload_chunk["pcm_b64"] = base64.b64encode(safe_pcm).decode("ascii")
                emit(payload_chunk)

            # P0.1: Run Prism and 105B in parallel (zero sequential Prism RTT before LLM start).
            # Neutral prompt framing avoids <angry>/<shout> mirroring; tags are stripped if Prism routes Flash.
            global_open = self.breaker.snapshot().state == "open"
            seg_open = self.segment_breakers.snapshot(seg_key).state == "open"
            speculative_pro_tags = (req.mode != "flash_only") and not (global_open or seg_open)
            async def _bounded_prism() -> PrismDecision:
                return await asyncio.wait_for(
                    self.client.decide_routing(req.text), timeout=remaining_sec()
                )

            prism_task = asyncio.create_task(_bounded_prism())
            tasks.append(prism_task)
            llm_task: asyncio.Task[tuple[str, str, float]] | None = None
            llm_circuit_blocked = False
            if not req.direct_script:
                llm_before = self.llm_breaker.snapshot().state
                if self.llm_breaker.allow_request():
                    llm_probe_claimed = llm_before == "half_open"
                    active_speaker = pro_speaker if speculative_pro_tags else flash_speaker
                    speaker_gender = infer_speaker_gender(active_speaker, cfg.speaker_gender)
                    llm_task = asyncio.create_task(
                        self.client.compose_two_beat_reply(
                            user_text=req.text,
                            emotion="neutral",
                            language_code=lang,
                            use_pro_tags=speculative_pro_tags,
                            speaker_gender=speaker_gender,
                            history=req.history or None,
                            language_explicitly_set=language_explicit,
                            timeout_sec=remaining_sec(),
                        )
                    )
                    tasks.append(llm_task)
                else:
                    llm_circuit_blocked = True

            async def _collect_llm() -> str:
                nonlocal llm_probe_settled
                assert llm_task is not None
                try:
                    opener, beat2, rec.llm_latency_ms = await llm_task
                    self.llm_breaker.record_success()
                    llm_probe_settled = True
                    rec.llm_attempts = int(getattr(self.client, "last_llm_attempts", 0) or 0)
                    return f"{opener} {beat2}".strip()
                except (SarvamAPIError, httpx.HTTPError) as exc:
                    status = getattr(exc, "status_code", None)
                    retry_after = getattr(exc, "retry_after_sec", None)
                    self.llm_breaker.record_failure(status, retry_after)
                    llm_probe_settled = True
                    rec.degraded_reason = rec.degraded_reason or f"llm_fallback_{status or 'network'}"
                    emit({
                        "event": "warning",
                        "stage": "llm",
                        "message": f"Sarvam 105B error ({status or 'network'}); speaking safe Flash fallback ({lang}).",
                    })
                    return ""

            # If 105B finishes before a slow/cold Prism spike, launch & stream the untagged
            # Flash opener immediately instead of waiting on Prism in silence.
            early_llm_done = False
            early_raw = ""
            early_opener_text = ""
            early_opener_job = None
            early_opener_sent = 0
            early_opener_done = False
            if req.mode == "vanistream" and llm_task is not None:
                done_first, _ = await asyncio.wait(
                    {prism_task, llm_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if llm_task in done_first and prism_task not in done_first:
                    early_raw = await _collect_llm()
                    early_llm_done = True
                    if early_raw:
                        e_opener, e_beats = split_flash_and_pro_beats(
                            early_raw, language_code=lang, max_pro_chars=cfg.max_pro_chunk_chars
                        )
                        e_full = compile_script(
                            early_raw, language_code=lang, max_chars=cfg.max_pro_chunk_chars
                        )
                        if (
                            e_opener.text
                            and e_beats
                            and e_full
                            and not e_full[0].tags
                            and not _HOSTILE_TAG_RE.search(e_opener.text)
                        ):
                            early_opener_text = e_opener.text
                            early_opener_job = start(early_opener_text, False)
                            _, early_feed = early_opener_job
                            while not prism_task.done() and not early_opener_done:
                                get_task = asyncio.create_task(early_feed.get())
                                wait_done, _ = await asyncio.wait(
                                    {prism_task, get_task}, return_when=asyncio.FIRST_COMPLETED
                                )
                                if get_task in wait_done:
                                    part = get_task.result()
                                    if part is None:
                                        early_opener_done = True
                                    else:
                                        if not rec.perceived_ttfa_ms:
                                            rec.perceived_ttfa_ms = round(elapsed(), 1)
                                        early_opener_sent += 1
                                        await _emit_audio_chunk(
                                            index=0,
                                            seg_name="flash_opener",
                                            seg_model=cfg.flash_model,
                                            target_emo="neutral",
                                            part=part,
                                        )
                                else:
                                    get_task.cancel()
                                    with contextlib.suppress(asyncio.CancelledError):
                                        await get_task

            try:
                prism = await prism_task
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                tagged = "<" in req.text or "[" in req.text
                prism = PrismDecision(0.6 if tagged else 0.3, "neutral", {"neutral": 1.0}, 2.0, 0.0)
                emit({"event": "warning", "stage": "prism", "message": str(exc)})

            noul_route = "pro" if prism.route_to_pro_prob >= cfg.prism_pro_threshold else "flash"
            route_reason = "override"
            if req.mode == "raw_pro":
                use_pro = True
            elif req.mode == "flash_only":
                use_pro = False
            else:
                use_pro, route_reason = should_route_to_pro(
                    prism,
                    prob_threshold=cfg.prism_pro_threshold,
                    emotion_score_threshold=cfg.prism_emotion_score_threshold,
                )
            if use_pro:
                before_state = self.breaker.snapshot().state
                if self.breaker.allow_request():
                    probe_claimed = before_state == "half_open"
                    seg_before = self.segment_breakers.snapshot(seg_key).state
                    if self.segment_breakers.allow_request(seg_key):
                        seg_probe_claimed = seg_before == "half_open"
                    else:
                        if probe_claimed:
                            self.breaker.release_probe()
                            probe_claimed = False
                        use_pro = False
                        route_reason = "segment_circuit_open"
                        rec.degraded_reason = f"segment_circuit_open({seg_key},{self.segment_breakers.snapshot(seg_key).retry_after_sec}s)"
                else:
                    use_pro = False
                    route_reason = "circuit_open"
                    rec.degraded_reason = f"circuit_open({self.breaker.snapshot().retry_after_sec}s)"
            rec.prism_route = "pro" if use_pro else "flash"
            rec.prism_pro_probability = prism.route_to_pro_prob
            rec.prism_emotion = prism.emotion
            rec.prism_latency_ms = prism.latency_ms
            emit({"event": "prism_decision", "turn_id": turn_id, "route": rec.prism_route,
                  "noul_route": noul_route, "route_reason": route_reason,
                  "pro_probability": prism.route_to_pro_prob, "emotion": prism.emotion,
                  "emotion_probabilities": prism.emotion_probabilities,
                  "acting_score": prism.acting_score, "latency_ms": prism.latency_ms,
                  "degraded_reason": rec.degraded_reason})

            if req.direct_script:
                raw = req.text
            elif llm_circuit_blocked:
                raw = ""
                rec.degraded_reason = rec.degraded_reason or f"llm_circuit_open({self.llm_breaker.snapshot().retry_after_sec}s)"
                emit({
                    "event": "warning",
                    "stage": "llm",
                    "message": f"Sarvam 105B breaker open; speaking safe Flash fallback ({lang}).",
                })
            else:
                raw = early_raw if early_llm_done else await _collect_llm()
                if raw and prism.emotion in ("angry", "fear"):
                    raw = _HOSTILE_TAG_RE.sub("", raw).strip()

            if not req.direct_script:
                if not raw:
                    use_pro = False
                    if probe_claimed and not probe_settled:
                        self.breaker.release_probe()
                        probe_claimed = False
                    if seg_probe_claimed and not probe_settled:
                        self.segment_breakers.release_probe(seg_key)
                        seg_probe_claimed = False
                    rec.prism_route = "flash"
                    is_empty_reply = not llm_circuit_blocked and not (rec.degraded_reason or "").startswith("llm_fallback_")
                    rec.degraded_reason = rec.degraded_reason or "llm_empty_fallback"
                    raw = get_empty_fallback_text(lang)
                    if is_empty_reply:
                        diag = getattr(self.client, "last_llm_empty_diag", None)
                        diag_str = (
                            f" req={diag.get('request_id') or '—'} finish={diag.get('finish_reason')} "
                            f"len={diag.get('content_len')} keys={diag.get('keys')} attempts={diag.get('attempts')}"
                            if isinstance(diag, dict)
                            else ""
                        )
                        emit({
                            "event": "warning",
                            "stage": "llm",
                            "message": f"Sarvam 105B returned an empty reply; speaking safe Flash fallback ({lang}).{diag_str}",
                        })
                else:
                    indic_scripts, spliced_tokens = detect_mixed_indic_scripts(raw)
                    if len(indic_scripts) >= 2 or spliced_tokens:
                        detail = f"scripts={indic_scripts}"
                        if spliced_tokens:
                            detail += f" spliced_tokens={spliced_tokens[:3]}"
                        emit({
                            "event": "warning",
                            "stage": "script_mix",
                            "message": f"Sarvam 105B mixed Indic scripts ({detail}).",
                        })

            limit = cfg.max_pro_chunk_chars
            opener_chunk, beats = split_flash_and_pro_beats(raw, language_code=lang, max_pro_chars=limit)
            full = compile_script(raw, language_code=lang, max_chars=limit)
            raw_tags, unknown = extract_tags(raw)
            nested_conflicts = detect_nested_emotion_conflicts(raw)

            sanitized_winners: list[str] = []
            demoted_to_flash = 0
            plan: list[tuple[str, str, bool]] = []
            actual_opener_text = opener_chunk.text if use_pro else strip_tags(opener_chunk.text)

            def _push_flash_cont(piece: str) -> None:
                if not piece:
                    return
                if (
                    plan
                    and plan[-1][0] == "flash_continuation"
                    and len(plan[-1][1]) + 1 + len(piece) <= limit
                ):
                    plan[-1] = ("flash_continuation", f"{plan[-1][1]} {piece}", False)
                else:
                    plan.append(("flash_continuation", piece, False))

            if req.mode == "raw_pro" and use_pro:
                # A fair baseline speaks the whole script, packed up to the request limit.
                packed: list[str] = []
                for chunk in full:
                    if packed and len(packed[-1]) + 1 + len(chunk.text) <= limit:
                        packed[-1] += " " + chunk.text
                    else:
                        packed.append(chunk.text)
                plan = [("pro_full", text, True) for text in packed]
            else:
                # Preserve sole acted beat in Sentence 1 when Pro is selected and tail beats are untagged (f211f88e21).
                promote_opener_to_pro = False
                promoted_opener_text = ""
                if use_pro and len(full) >= 2 and full[0].tags and all(not b.tags for b in beats):
                    cand = full[0].text
                    if req.sanitize_tags:
                        cand, win = flatten_conflicting_emotions(cand)
                        if win:
                            sanitized_winners.append(win)
                    if extract_tags(cand)[0]:
                        promote_opener_to_pro = True
                        promoted_opener_text = cand
                        actual_opener_text = ""

                if not promote_opener_to_pro and actual_opener_text:
                    plan.append(("flash_opener", actual_opener_text, False))

                if use_pro:
                    prepared: list[tuple[str, bool]] = []
                    if promote_opener_to_pro:
                        prepared.append((promoted_opener_text, True))
                    for beat in beats:
                        beat_text = beat.text
                        if req.sanitize_tags:
                            beat_text, winner = flatten_conflicting_emotions(beat_text)
                            if winner:
                                sanitized_winners.append(winner)
                        beat_tags, _ = extract_tags(beat_text)
                        if beat_tags:
                            prepared.append((beat_text, True))
                        else:
                            plain = strip_tags(beat_text)
                            if plain:
                                prepared.append((plain, False))
                                demoted_to_flash += 1
                    pro_count = sum(1 for _, is_p in prepared if is_p)
                    pro_idx = 0
                    for text_item, is_p in prepared:
                        if is_p:
                            pro_idx += 1
                            name = "pro_expressive" if pro_count == 1 else f"pro_beat_{pro_idx}"
                            plan.append((name, text_item, True))
                        else:
                            _push_flash_cont(text_item)
                else:
                    for beat in beats:
                        _push_flash_cont(strip_tags(beat.text))

            # Record only tags actually synthesized on Pro (never speculative tags stripped for Flash).
            sent_tags: list[str] = []
            for _, seg_text, seg_is_pro in plan:
                if seg_is_pro:
                    seg_t, _ = extract_tags(seg_text)
                    for t in seg_t:
                        if t not in sent_tags:
                            sent_tags.append(t)
            rec.tags_used = sent_tags

            pro_beat_count = sum(1 for _, _, is_p in plan if is_p)
            emit({"event": "script_compiled", "turn_id": turn_id,
                  "llm_latency_ms": rec.llm_latency_ms, "llm_attempts": rec.llm_attempts,
                  "parallel_prism": not req.direct_script,
                  "full_text": raw,
                  "flash_opener": actual_opener_text,
                  "pro_beats": [t for _, t, is_p in plan if is_p],
                  "demoted_to_flash": demoted_to_flash,
                  "normalizations": full[0].normalized_changes if full else [],
                  "tags": rec.tags_used, "raw_tags": raw_tags, "unknown_tags": unknown,
                  "nested_tag_conflicts": nested_conflicts,
                  "sanitized_to": sanitized_winners})

            # Everything starts now, in parallel; audio is relayed in speaking order.
            jobs = [
                (
                    early_opener_job
                    if (idx == 0 and early_opener_job is not None and name == "flash_opener" and text == early_opener_text)
                    else start(text, pro)
                )
                for idx, (name, text, pro) in enumerate(plan)
            ]
            stitched: bytes | None = None
            opener_ready: float | None = None
            opener_ms = 0.0
            for index, ((name, text, pro), job) in enumerate(zip(plan, jobs)):
                reused_early = (
                    index == 0
                    and early_opener_job is not None
                    and job is early_opener_job
                )
                sent = early_opener_sent if reused_early else 0

                async def relay(running, *, pre_done: bool = False):
                    nonlocal sent
                    task, feed = running
                    target_emo = dominant_emotion(text)
                    seg_model = cfg.pro_model if pro else cfg.flash_model
                    if not pre_done:
                        while (part := await feed.get()) is not None:
                            if not rec.perceived_ttfa_ms:
                                rec.perceived_ttfa_ms = round(elapsed(), 1)
                            sent += 1
                            await _emit_audio_chunk(
                                index=index,
                                seg_name=name,
                                seg_model=seg_model,
                                target_emo=target_emo,
                                part=part,
                            )
                    return await task

                try:
                    degraded = None
                    try:
                        res, cached, ready = await relay(
                            job, pre_done=(early_opener_done if reused_early else False)
                        )
                        if pro and not cached:
                            self.breaker.record_success()
                            self.segment_breakers.record_success(seg_key)
                            probe_settled = True
                    except (SarvamAPIError, httpx.HTTPError) as exc:
                        if not pro:
                            raise
                        status = getattr(exc, "status_code", None)
                        retry_after = getattr(exc, "retry_after_sec", None)
                        self.breaker.record_failure(status, retry_after)
                        self.segment_breakers.record_failure(seg_key, status, retry_after)
                        probe_settled = True
                        degraded = rec.degraded_reason = f"pro_fallback_{status or 'network'}"
                        rec.pro_transport = "fallback_flash"
                        if sent:
                            raise  # Part of this line was heard; replaying it would repeat words.
                        name, text, pro = "flash_fallback", strip_tags(text), False
                        res, cached, ready = await relay(start(text, False))
                except Exception as exc:
                    rec.degraded_reason = f"segment_{index}_failed"
                    emit({"event": "error", "turn_id": turn_id, "message": str(exc)})
                    continue

                ttfa = res.pcm_ttfa_ms or res.ttfa_ms
                meta_spec = self._cache_spec(
                    text=text, model=res.model, speaker=res.speaker, language_code=lang
                )
                report = self.cache.get_meta(meta_spec) if cached else None
                if report is None:
                    report = await asyncio.to_thread(self._safe_analyze, res.audio_bytes, strip_tags(text))
                    if report is not None:
                        self.cache.put_meta(meta_spec, report)
                if not rec.perceived_ttfa_ms:
                    rec.perceived_ttfa_ms = round(ready, 1)
                rec.warnings.extend(res.warnings)
                if res.request_id:
                    rec.request_ids.append(res.request_id)
                if report:
                    rec.anomalies.extend(report.anomalies)

                runway = None
                if name == "flash_opener":
                    opener_ready, opener_ms = ready, report.duration_sec * 1000.0 if report else 0.0
                    rec.flash_ttfa_ms, rec.cache_hit_opener = ttfa, cached
                elif pro:
                    if rec.pro_ttfa_ms is None:
                        rec.pro_ttfa_ms, rec.pro_transport = ttfa, res.transport
                        if opener_ready is not None and opener_ms:
                            # Full clips are buffered, so compare when the clip is ready.
                            runway = rec.runway_margin_ms = round(opener_ms - (ready - opener_ready), 1)
                    rec.cache_hit_pro = rec.cache_hit_pro or cached

                stitched_b64 = None
                if cfg.audio_codec == "wav":
                    if stitched is None:
                        stitched = res.audio_bytes
                    else:
                        try:
                            target_emo = dominant_emotion(text)
                            stitched = await asyncio.to_thread(
                                match_rms_and_crossfade,
                                stitched,
                                res.audio_bytes,
                                crossfade_ms=cfg.crossfade_ms,
                                target_emotion=target_emo,
                            )
                            if pro and not req.binary_chunks:
                                stitched_b64 = base64.b64encode(stitched).decode("ascii")
                        except Exception:
                            pass

                playback_bytes = res.audio_bytes
                client_fixed = False
                if cfg.audio_codec == "wav" and report and (report.is_clipped or report.peak_amplitude > 0.891):
                    try:
                        if report.is_clipped:
                            playback_bytes = await asyncio.to_thread(
                                level_wav_dynamics, res.audio_bytes, ceiling=0.891
                            )
                        else:
                            def _limit_only(raw_wav: bytes) -> bytes:
                                samples, sr = wav_bytes_to_array(raw_wav)
                                return array_to_wav_bytes(soft_limit_peak(samples, ceiling=0.891), sr)

                            playback_bytes = await asyncio.to_thread(_limit_only, res.audio_bytes)
                        client_fixed = True
                    except Exception:
                        playback_bytes = res.audio_bytes

                seg_evt: dict[str, Any] = {
                    "event": "audio_segment", "turn_id": turn_id, "segment": name,
                    "index": index, "model": res.model,
                    "transport": "fallback_flash" if degraded else res.transport,
                    "cache_hit": cached, "degraded_reason": degraded, "ttfa_ms": ttfa,
                    "ready_ms": round(ready, 1), "first_byte_ms": res.ttfa_ms,
                    "first_chunk_bytes": res.first_chunk_bytes, "chunk_count": res.chunk_count,
                    "total_ms": res.total_ms, "runway_margin_ms": runway,
                    "emotion_isolated": pro and pro_beat_count > 1, "request_id": res.request_id,
                    "warnings": res.warnings, "text": text,
                    "acoustic": report.__dict__ if report else None,
                    "client_fixed": client_fixed,
                    "codec": res.codec,
                    "sample_rate": res.sample_rate, "streamed": sent > 0,
                }
                if not req.binary_chunks:
                    seg_evt["audio_b64"] = base64.b64encode(playback_bytes).decode("ascii")
                    seg_evt["stitched_b64"] = stitched_b64
                emit(seg_evt)
        except asyncio.CancelledError:
            rec.cancelled, rec.pro_transport = True, "cancelled"
            emit({"event": "turn_cancelled", "turn_id": turn_id})
        except Exception as exc:
            rec.degraded_reason = "turn_failed"
            emit({"event": "error", "turn_id": turn_id, "message": str(exc)})
        finally:
            if probe_claimed and not probe_settled:
                self.breaker.release_probe()
            if seg_probe_claimed and not probe_settled:
                self.segment_breakers.release_probe(seg_key)
            if llm_probe_claimed and not llm_probe_settled:
                self.llm_breaker.release_probe()
            for job in tasks:
                job.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        rec.total_turn_ms = round(elapsed(), 1)
        rec.perceived_ttfa_ms = rec.perceived_ttfa_ms or rec.total_turn_ms
        self.telemetry.record(rec)
        emit({"event": "turn_complete", "turn_id": turn_id, "telemetry": rec.to_dict(),
              "cache": self.cache.stats(), "breaker": self.breaker.snapshot().__dict__,
              "segment_breakers": self.segment_breakers.snapshots(),
              "llm_breaker": self.llm_breaker.snapshot().__dict__,
              "stt_breaker": self.stt_breaker.snapshot().__dict__,
              "summary": self.telemetry.summary(user_id=req.user_id)})
