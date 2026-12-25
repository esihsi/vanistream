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
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator

from .cache import AudioCache, CacheKeySpec
from .circuit_breaker import CircuitBreaker
from .compiler import (
    compile_script,
    extract_tags,
    split_flash_and_pro_beats,
    strip_tags,
)
from .config import Settings
from .dsp import AcousticReport, analyze_wav, match_rms_and_crossfade
from .sarvam_client import (
    MockSarvamClient,
    PrismDecision,
    SarvamAPIError,
    SarvamClient,
    TTSResult,
)
from .telemetry import TelemetryStore, TurnTelemetry


@dataclass
class TurnRequest:
    text: str
    mode: str = "vanistream"  # vanistream | raw_pro | flash_only
    language_code: str | None = None
    direct_script: bool = False  # If True, bypass LLM and perform user's text directly
    flash_speaker: str | None = None
    pro_speaker: str | None = None
    turn_id: str | None = None


class VaniStreamOrchestrator:
    def __init__(
        self,
        settings: Settings,
        client: SarvamClient | MockSarvamClient | None = None,
        cache: AudioCache | None = None,
        breaker: CircuitBreaker | None = None,
        telemetry: TelemetryStore | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or (SarvamClient(settings) if settings.is_live else MockSarvamClient(settings))
        self.cache = cache or AudioCache(settings.cache_dir)
        self.breaker = breaker or CircuitBreaker(
            failure_threshold=settings.cb_failure_threshold,
            cooldown_sec=settings.cb_cooldown_sec,
        )
        self.telemetry = telemetry or TelemetryStore(settings.telemetry_file)
        self._active_tasks: dict[str, set[asyncio.Task[Any]]] = {}

    def _register_task(self, turn_id: str, task: asyncio.Task[Any]) -> None:
        self._active_tasks.setdefault(turn_id, set()).add(task)

        def _cleanup(t: asyncio.Task[Any]) -> None:
            bucket = self._active_tasks.get(turn_id)
            if bucket is not None:
                bucket.discard(t)
                if not bucket:
                    self._active_tasks.pop(turn_id, None)

        task.add_done_callback(_cleanup)

    def cancel_turn(self, turn_id: str) -> int:
        """Abort all in-flight upstream synthesis tasks for a turn (barge-in)."""
        tasks = list(self._active_tasks.get(turn_id, set()))
        cancelled = 0
        for t in tasks:
            if not t.done():
                t.cancel()
                cancelled += 1
        return cancelled

    async def _synthesize_with_cache(
        self,
        *,
        text: str,
        model: str,
        speaker: str,
        language_code: str,
        prefer_stream: bool,
    ) -> tuple[TTSResult, bool]:
        spec = CacheKeySpec(
            model=model,
            speaker=speaker,
            language_code=language_code,
            text=text,
            codec=self.settings.audio_codec,
            sample_rate=self.settings.sample_rate,
            dict_id=self.settings.dict_id,
        )
        cached = self.cache.get(spec)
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

        if prefer_stream:
            try:
                res = await self.client.tts_stream(
                    text=text,
                    model=model,
                    speaker=speaker,
                    language_code=language_code,
                )
            except SarvamAPIError as exc:
                # If /stream is disabled on bulbul:v4-pro (HTTP 400/404), auto-fallback to REST
                if exc.status_code in (400, 404, 405, 501):
                    res = await self.client.tts_rest(
                        text=text,
                        model=model,
                        speaker=speaker,
                        language_code=language_code,
                    )
                else:
                    raise
        else:
            res = await self.client.tts_rest(
                text=text,
                model=model,
                speaker=speaker,
                language_code=language_code,
            )

        self.cache.put(spec, res.audio_bytes)
        return res, False

    def _safe_analyze(self, audio_bytes: bytes, source_text: str) -> AcousticReport | None:
        if self.settings.audio_codec != "wav" or not audio_bytes:
            return None
        try:
            return analyze_wav(audio_bytes, source_text)
        except Exception:
            return None

    async def run_turn_events(self, req: TurnRequest) -> AsyncIterator[dict[str, Any]]:
        """Yield real-time JSON-serializable stage events for SSE streaming to the UI."""
        turn_id = req.turn_id or uuid.uuid4().hex[:10]
        lang = req.language_code or self.settings.default_language
        flash_speaker = req.flash_speaker or self.settings.flash_speaker
        pro_speaker = req.pro_speaker or self.settings.pro_speaker
        turn_t0 = time.perf_counter()

        yield {
            "event": "turn_started",
            "turn_id": turn_id,
            "mode": req.mode,
            "live_api": self.settings.is_live,
            "breaker": self.breaker.snapshot().state,
        }

        # 1. Sarvam Prism routing decision
        try:
            prism = await self.client.decide_routing(req.text)
        except Exception as exc:
            prism = PrismDecision(
                route_to_pro_prob=0.6 if ("<" in req.text or "[" in req.text) else 0.3,
                emotion="neutral",
                emotion_probabilities={"neutral": 1.0},
                acting_score=2.0,
                latency_ms=0.0,
            )
            yield {"event": "warning", "stage": "prism", "message": str(exc)}

        # Override routing only when mode forces raw_pro or flash_only
        if req.mode == "raw_pro":
            use_pro = True
        elif req.mode == "flash_only":
            use_pro = False
        else:
            use_pro = prism.route_to_pro_prob >= self.settings.prism_pro_threshold

        # Circuit breaker gate
        degraded_reason: str | None = None
        if use_pro and not self.breaker.allow_request():
            use_pro = False
            degraded_reason = f"circuit_open({self.breaker.snapshot().retry_after_sec}s)"

        yield {
            "event": "prism_decision",
            "turn_id": turn_id,
            "route": "pro" if use_pro else "flash",
            "pro_probability": prism.route_to_pro_prob,
            "emotion": prism.emotion,
            "emotion_probabilities": prism.emotion_probabilities,
            "acting_score": prism.acting_score,
            "latency_ms": prism.latency_ms,
            "degraded_reason": degraded_reason,
        }

        # 2. Compose or directly compile beats
        llm_latency_ms = 0.0
        if req.direct_script:
            raw_script = req.text
        else:
            opener_raw, beat2_raw, llm_latency_ms = await self.client.compose_two_beat_reply(
                user_text=req.text,
                emotion=prism.emotion,
                language_code=lang,
                use_pro_tags=use_pro,
            )
            raw_script = f"{opener_raw} {beat2_raw}".strip()

        flash_opener, pro_beats = split_flash_and_pro_beats(
            raw_script,
            language_code=lang,
            max_pro_chars=self.settings.max_pro_chunk_chars,
        )
        full_compiled = compile_script(
            raw_script,
            language_code=lang,
            max_chars=self.settings.max_pro_chunk_chars,
        )
        all_tags, unknown_tags = extract_tags(raw_script)

        yield {
            "event": "script_compiled",
            "turn_id": turn_id,
            "llm_latency_ms": llm_latency_ms,
            "full_text": raw_script,
            "flash_opener": flash_opener.text,
            "pro_beats": [b.text for b in pro_beats],
            "normalizations": flash_opener.normalized_changes,
            "tags": all_tags,
            "unknown_tags": unknown_tags,
        }

        prefer_pro_stream = self.settings.pro_transport in ("auto", "stream")
        warnings: list[str] = []
        request_ids: list[str] = []
        anomalies: list[str] = []
        flash_ttfa_ms: float | None = None
        pro_ttfa_ms: float | None = None
        perceived_ttfa_ms: float = 0.0
        cache_hit_opener = False
        cache_hit_pro = False
        pro_transport = "skipped"
        cancelled = False
        runway_margin_ms: float | None = None

        # MODE A: Raw Pro baseline (shows judges the awkward dead air!)
        if req.mode == "raw_pro":
            target_text = full_compiled[0].text if full_compiled else raw_script
            pro_task = asyncio.create_task(
                self._synthesize_with_cache(
                    text=target_text,
                    model=self.settings.pro_model,
                    speaker=pro_speaker,
                    language_code=lang,
                    prefer_stream=prefer_pro_stream,
                )
            )
            self._register_task(turn_id, pro_task)
            try:
                pro_res, cache_hit_pro = await pro_task
                pro_ttfa_ms = pro_res.ttfa_ms
                perceived_ttfa_ms = (time.perf_counter() - turn_t0) * 1000.0
                pro_transport = pro_res.transport
                warnings.extend(pro_res.warnings)
                if pro_res.request_id:
                    request_ids.append(pro_res.request_id)
                report = self._safe_analyze(pro_res.audio_bytes, strip_tags(target_text))
                if report:
                    anomalies.extend(report.anomalies)
                self.breaker.record_success()
                yield {
                    "event": "audio_segment",
                    "turn_id": turn_id,
                    "segment": "pro_full",
                    "index": 0,
                    "model": pro_res.model,
                    "transport": pro_res.transport,
                    "cache_hit": cache_hit_pro,
                    "ttfa_ms": pro_res.ttfa_ms,
                    "total_ms": pro_res.total_ms,
                    "request_id": pro_res.request_id,
                    "warnings": pro_res.warnings,
                    "text": target_text,
                    "acoustic": report.__dict__ if report else None,
                    "audio_b64": base64.b64encode(pro_res.audio_bytes).decode("ascii"),
                    "codec": pro_res.codec,
                    "sample_rate": pro_res.sample_rate,
                }
            except asyncio.CancelledError:
                cancelled = True
                pro_transport = "cancelled"
                yield {"event": "turn_cancelled", "turn_id": turn_id}
            except SarvamAPIError as exc:
                self.breaker.record_failure(exc.status_code, exc.retry_after_sec)
                degraded_reason = f"raw_pro_error_{exc.status_code}"
                pro_transport = "error"
                yield {"event": "error", "turn_id": turn_id, "message": str(exc)}

        # MODE B: Flash-only OR VaniStream Hybrid (Flash S1 runway + parallel isolated Pro beats)
        else:
            # Start ALL emotion-isolated Pro beats IN PARALLEL with Flash Beat 1!
            pro_tasks: list[tuple[str, asyncio.Task[Any]]] = []
            if use_pro and pro_beats:
                for beat in pro_beats:
                    task = asyncio.create_task(
                        self._synthesize_with_cache(
                            text=beat.text,
                            model=self.settings.pro_model,
                            speaker=pro_speaker,
                            language_code=lang,
                            prefer_stream=prefer_pro_stream,
                        )
                    )
                    self._register_task(turn_id, task)
                    pro_tasks.append((beat.text, task))

            opener_text = flash_opener.text or strip_tags(raw_script)
            flash_task = asyncio.create_task(
                self._synthesize_with_cache(
                    text=opener_text,
                    model=self.settings.flash_model,
                    speaker=flash_speaker,
                    language_code=lang,
                    prefer_stream=True,
                )
            )
            self._register_task(turn_id, flash_task)

            opener_audio: bytes | None = None
            opener_duration_ms = 0.0
            try:
                flash_res, cache_hit_opener = await flash_task
                flash_ttfa_ms = flash_res.pcm_ttfa_ms or flash_res.ttfa_ms
                perceived_ttfa_ms = (time.perf_counter() - turn_t0) * 1000.0
                opener_audio = flash_res.audio_bytes
                warnings.extend(flash_res.warnings)
                if flash_res.request_id:
                    request_ids.append(flash_res.request_id)
                report_f = self._safe_analyze(flash_res.audio_bytes, opener_text)
                if report_f:
                    opener_duration_ms = report_f.duration_sec * 1000.0
                    anomalies.extend(report_f.anomalies)
                yield {
                    "event": "audio_segment",
                    "turn_id": turn_id,
                    "segment": "flash_opener",
                    "index": 0,
                    "model": flash_res.model,
                    "transport": flash_res.transport,
                    "cache_hit": cache_hit_opener,
                    "ttfa_ms": flash_res.pcm_ttfa_ms or flash_res.ttfa_ms,
                    "first_byte_ms": flash_res.ttfa_ms,
                    "first_chunk_bytes": flash_res.first_chunk_bytes,
                    "chunk_count": flash_res.chunk_count,
                    "total_ms": flash_res.total_ms,
                    "request_id": flash_res.request_id,
                    "warnings": flash_res.warnings,
                    "text": opener_text,
                    "acoustic": report_f.__dict__ if report_f else None,
                    "audio_b64": base64.b64encode(flash_res.audio_bytes).decode("ascii"),
                    "codec": flash_res.codec,
                    "sample_rate": flash_res.sample_rate,
                }
            except asyncio.CancelledError:
                cancelled = True
                for _, pt in pro_tasks:
                    if not pt.done():
                        pt.cancel()
                pro_transport = "cancelled"
                yield {"event": "turn_cancelled", "turn_id": turn_id}

            # Now collect each emotion-isolated Pro beat in order (all already running in parallel!)
            if not cancelled and pro_tasks:
                stitched_running = opener_audio
                for beat_idx, (beat_text, pro_task) in enumerate(pro_tasks, start=1):
                    try:
                        pro_res, beat_cached = await pro_task
                        beat_ttfa = pro_res.pcm_ttfa_ms or pro_res.ttfa_ms
                        if pro_ttfa_ms is None:
                            pro_ttfa_ms = beat_ttfa
                            pro_transport = pro_res.transport
                            runway_margin_ms = (
                                round(opener_duration_ms - beat_ttfa, 1) if opener_duration_ms else None
                            )
                        cache_hit_pro = cache_hit_pro or beat_cached
                        warnings.extend(pro_res.warnings)
                        if pro_res.request_id:
                            request_ids.append(pro_res.request_id)
                        report_p = self._safe_analyze(pro_res.audio_bytes, strip_tags(beat_text))
                        if report_p:
                            anomalies.extend(report_p.anomalies)
                        self.breaker.record_success()

                        stitched_b64: str | None = None
                        if stitched_running and self.settings.audio_codec == "wav":
                            try:
                                stitched_running = match_rms_and_crossfade(
                                    stitched_running,
                                    pro_res.audio_bytes,
                                    crossfade_ms=self.settings.crossfade_ms,
                                )
                                stitched_b64 = base64.b64encode(stitched_running).decode("ascii")
                            except Exception:
                                stitched_b64 = None

                        yield {
                            "event": "audio_segment",
                            "turn_id": turn_id,
                            "segment": "pro_expressive" if len(pro_tasks) == 1 else f"pro_beat_{beat_idx}",
                            "index": beat_idx,
                            "model": pro_res.model,
                            "transport": pro_res.transport,
                            "cache_hit": beat_cached,
                            "ttfa_ms": beat_ttfa,
                            "first_byte_ms": pro_res.ttfa_ms,
                            "first_chunk_bytes": pro_res.first_chunk_bytes,
                            "chunk_count": pro_res.chunk_count,
                            "total_ms": pro_res.total_ms,
                            "runway_margin_ms": runway_margin_ms if beat_idx == 1 else None,
                            "emotion_isolated": len(pro_tasks) > 1,
                            "request_id": pro_res.request_id,
                            "warnings": pro_res.warnings,
                            "text": beat_text,
                            "acoustic": report_p.__dict__ if report_p else None,
                            "audio_b64": base64.b64encode(pro_res.audio_bytes).decode("ascii"),
                            "stitched_b64": stitched_b64,
                            "codec": pro_res.codec,
                            "sample_rate": pro_res.sample_rate,
                        }
                    except asyncio.CancelledError:
                        cancelled = True
                        pro_transport = "cancelled"
                        yield {"event": "turn_cancelled", "turn_id": turn_id}
                        break
                    except SarvamAPIError as exc:
                        # Graceful mid-turn degradation to Flash!
                        self.breaker.record_failure(exc.status_code, exc.retry_after_sec)
                        degraded_reason = f"pro_fallback_{exc.status_code or 'timeout'}"
                        pro_transport = "fallback_flash"
                        fb_res, _ = await self._synthesize_with_cache(
                            text=strip_tags(beat_text),
                            model=self.settings.flash_model,
                            speaker=flash_speaker,
                            language_code=lang,
                            prefer_stream=True,
                        )
                        yield {
                            "event": "audio_segment",
                            "turn_id": turn_id,
                            "segment": "flash_fallback",
                            "index": beat_idx,
                            "model": fb_res.model,
                            "transport": "fallback_flash",
                            "cache_hit": False,
                            "degraded_reason": degraded_reason,
                            "ttfa_ms": fb_res.pcm_ttfa_ms or fb_res.ttfa_ms,
                            "total_ms": fb_res.total_ms,
                            "request_id": fb_res.request_id,
                            "warnings": fb_res.warnings,
                            "text": strip_tags(beat_text),
                            "audio_b64": base64.b64encode(fb_res.audio_bytes).decode("ascii"),
                            "codec": fb_res.codec,
                            "sample_rate": fb_res.sample_rate,
                        }
            elif not cancelled and pro_beats:
                # Prism routed the entire turn to Flash (saving Pro cost + latency!)
                second_text = strip_tags(" ".join(b.text for b in pro_beats))
                if second_text:
                    f2_res, f2_cached = await self._synthesize_with_cache(
                        text=second_text,
                        model=self.settings.flash_model,
                        speaker=flash_speaker,
                        language_code=lang,
                        prefer_stream=False,
                    )
                    yield {
                        "event": "audio_segment",
                        "turn_id": turn_id,
                        "segment": "flash_continuation",
                        "index": 1,
                        "model": f2_res.model,
                        "transport": f2_res.transport,
                        "cache_hit": f2_cached,
                        "ttfa_ms": f2_res.ttfa_ms,
                        "total_ms": f2_res.total_ms,
                        "request_id": f2_res.request_id,
                        "warnings": f2_res.warnings,
                        "text": second_text,
                        "audio_b64": base64.b64encode(f2_res.audio_bytes).decode("ascii"),
                        "codec": f2_res.codec,
                        "sample_rate": f2_res.sample_rate,
                    }

        total_turn_ms = round((time.perf_counter() - turn_t0) * 1000.0, 1)
        record = TurnTelemetry(
            turn_id=turn_id,
            timestamp=time.time(),
            mode=req.mode,
            live_api=self.settings.is_live,
            user_text=req.text,
            language_code=lang,
            prism_route="pro" if use_pro else "flash",
            prism_pro_probability=prism.route_to_pro_prob,
            prism_emotion=prism.emotion,
            prism_latency_ms=prism.latency_ms,
            llm_latency_ms=llm_latency_ms,
            flash_ttfa_ms=flash_ttfa_ms,
            pro_ttfa_ms=pro_ttfa_ms,
            perceived_ttfa_ms=round(perceived_ttfa_ms or total_turn_ms, 1),
            total_turn_ms=total_turn_ms,
            cache_hit_opener=cache_hit_opener,
            cache_hit_pro=cache_hit_pro,
            pro_transport=pro_transport,
            degraded_reason=degraded_reason,
            cancelled=cancelled,
            warnings=warnings,
            request_ids=request_ids,
            anomalies=anomalies,
            tags_used=all_tags,
            runway_margin_ms=runway_margin_ms,
        )
        self.telemetry.record(record)

        yield {
            "event": "turn_complete",
            "turn_id": turn_id,
            "telemetry": record.to_dict(),
            "cache": self.cache.stats(),
            "breaker": self.breaker.snapshot().__dict__,
            "summary": self.telemetry.summary(),
        }
