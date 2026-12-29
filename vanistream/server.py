"""Production-hardened FastAPI server for VaniStream.

Features:
  - Optional Bearer token auth (`VANISTREAM_API_TOKEN`) protecting Sarvam quota
  - Per-IP sliding-window rate limiting (`VANISTREAM_RATE_LIMIT_RPM`)
  - Upload byte cap on `/api/transcribe` (`VANISTREAM_MAX_UPLOAD_BYTES`)
  - Security headers + `X-Request-ID` tracing middleware
  - Liveness (`/api/health`), readiness (`/api/ready`), and Prometheus (`/metrics`)
  - Graceful shutdown cancelling in-flight upstream synthesis streams
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import struct
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .config import Settings
from .languages import SUPPORTED_LANGUAGES, list_languages_payload, normalize_language_code
from .orchestrator import TurnRequest, VaniStreamOrchestrator
from .sarvam_client import MockSarvamClient, trim_history_budget
from .security import (
    TURN_ID_RE,
    USER_COOKIE_NAME,
    USER_HEADER_NAME,
    USER_ID_RESPONSE_HEADER,
    SlidingWindowRateLimiter,
    resolve_user_identity,
    verify_bearer_token,
)

WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"
logger = logging.getLogger("vanistream")


def _pack_pcm_frame(index: int, sample_rate: int, pcm_bytes: bytes) -> bytes:
    """Pack raw PCM16 into an 8-byte binary WS frame: b'VS01' + seg_idx(u8) + sr(u24be) + pcm16."""
    return (
        struct.pack("!4sB", b"VS01", index & 0xFF)
        + (max(0, sample_rate) & 0xFFFFFF).to_bytes(3, "big")
        + pcm_bytes
    )


class SynthesizePayload(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    mode: str = Field("vanistream", pattern="^(vanistream|raw_pro|flash_only)$")
    language_code: str | None = Field(default=None, max_length=16)
    direct_script: bool = False
    sanitize_tags: bool = True
    flash_speaker: str | None = Field(default=None, max_length=80)
    pro_speaker: str | None = Field(default=None, max_length=80)
    turn_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    history: list[dict[str, str]] = Field(default_factory=list, max_length=100)

    @field_validator("text")
    @classmethod
    def _reject_blank_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty or whitespace only")
        return stripped

    @field_validator("language_code")
    @classmethod
    def _validate_language(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return normalize_language_code(value)

    @field_validator("history")
    @classmethod
    def _sanitize_history(cls, value: list[dict[str, str]]) -> list[dict[str, str]]:
        return trim_history_budget(
            value,
            max_messages=20,
            max_chars_per_msg=2000,
            max_total_chars=12000,
        )


def _client_ip(request: Request, trust_proxy: bool = False) -> str:
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _format_prometheus(orch: VaniStreamOrchestrator) -> str:
    s = orch.telemetry.summary()
    c = orch.cache.stats()
    b = orch.breaker.snapshot()
    state_val = {"closed": 0, "half_open": 1, "open": 2}.get(b.state, -1)
    lines = [
        "# HELP vanistream_turns_total Total recorded turns.",
        "# TYPE vanistream_turns_total counter",
        f'vanistream_turns_total{{mode="vanistream"}} {s["vanistream_turns"]}',
        f'vanistream_turns_total{{mode="raw_pro"}} {s["raw_pro_turns"]}',
        "# HELP vanistream_active_turns Currently running turns.",
        "# TYPE vanistream_active_turns gauge",
        f"vanistream_active_turns {orch.active_turns}",
        "# HELP vanistream_cache_requests_total Audio cache lookups.",
        "# TYPE vanistream_cache_requests_total counter",
        f'vanistream_cache_requests_total{{result="hit"}} {c["hits"]}',
        f'vanistream_cache_requests_total{{result="miss"}} {c["misses"]}',
        "# HELP vanistream_cache_bytes_used Disk bytes used by audio cache.",
        "# TYPE vanistream_cache_bytes_used gauge",
        f'vanistream_cache_bytes_used {c["bytes_used"]}',
        "# HELP vanistream_cache_evictions_total LRU evictions performed.",
        "# TYPE vanistream_cache_evictions_total counter",
        f'vanistream_cache_evictions_total {c["evictions"]}',
        "# HELP vanistream_breaker_state Circuit breaker state (0=closed,1=half_open,2=open).",
        "# TYPE vanistream_breaker_state gauge",
        f"vanistream_breaker_state {state_val}",
        "# HELP vanistream_warnings_total Upstream TTS warnings observed.",
        "# TYPE vanistream_warnings_total counter",
        f'vanistream_warnings_total {s["warnings_logged"]}',
        "# HELP vanistream_anomalies_total DSP acoustic anomalies observed.",
        "# TYPE vanistream_anomalies_total counter",
        f'vanistream_anomalies_total {s["anomalies_logged"]}',
        "# HELP vanistream_degraded_fallbacks_total Pro->Flash degraded fallbacks.",
        "# TYPE vanistream_degraded_fallbacks_total counter",
        f'vanistream_degraded_fallbacks_total {s["degraded_fallbacks"]}',
        "# HELP vanistream_barge_ins_total Cancelled turns via barge-in.",
        "# TYPE vanistream_barge_ins_total counter",
        f'vanistream_barge_ins_total {s["cancelled_barge_ins"]}',
        "# HELP vanistream_unique_users Unique user identities observed.",
        "# TYPE vanistream_unique_users gauge",
        f'vanistream_unique_users {s.get("unique_users", 0)}',
    ]
    if s["vanistream_ttfa_p50_ms"] is not None:
        lines.extend([
            "# HELP vanistream_perceived_ttfa_ms Perceived TTFA percentiles.",
            "# TYPE vanistream_perceived_ttfa_ms gauge",
            f'vanistream_perceived_ttfa_ms{{quantile="0.5"}} {s["vanistream_ttfa_p50_ms"]}',
            f'vanistream_perceived_ttfa_ms{{quantile="0.95"}} {s["vanistream_ttfa_p95_ms"]}',
        ])
    return "\n".join(lines) + "\n"


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    cfg = custom_settings or Settings.from_env()
    session_secret = cfg.session_secret or secrets.token_urlsafe(32)
    orch = VaniStreamOrchestrator(cfg)
    limiter = SlidingWindowRateLimiter(max_requests=cfg.rate_limit_rpm, window_sec=60.0)
    ip_ceiling = max(cfg.rate_limit_rpm * 3, cfg.rate_limit_rpm) if cfg.rate_limit_rpm > 0 else 0
    ip_limiter = SlidingWindowRateLimiter(max_requests=ip_ceiling, window_sec=60.0)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        warmup_task: asyncio.Task[None] | None = None
        if cfg.is_live and (cfg.warmup_on_start or cfg.prewarm_phrases):
            async def _run_warmup() -> None:
                if cfg.warmup_on_start:
                    ms = await orch.warmup()
                    if ms is not None:
                        logger.info("Warm-up completed (Prism/TLS ready in %.1f ms)", ms)
                if cfg.prewarm_phrases:
                    n = await orch.prewarm_phrase_bank()
                    logger.info("Pre-warmed %d static fallback/ack phrases into cache", n)

            warmup_task = asyncio.create_task(_run_warmup())
        try:
            yield
        finally:
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
                await asyncio.gather(warmup_task, return_exceptions=True)
            await orch.shutdown()

    application = FastAPI(
        title="VaniStream",
        version="0.2.0",
        description="Production-hardened Flash-to-Pro hybrid expressive TTS runtime for Sarvam Bulbul v4 Pro.",
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.session_secret = session_secret
    application.state.orchestrator = orch
    application.state.limiter = limiter
    application.state.ip_limiter = ip_limiter

    if cfg.cors_origins:
        origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
        if origins:
            application.add_middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_credentials=False,
                allow_methods=["GET", "POST"],
                allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-VaniStream-User"],
                expose_headers=["X-Request-ID", USER_ID_RESPONSE_HEADER],
            )

    @application.middleware("http")
    async def security_and_trace_headers(request: Request, call_next):
        req_id = request.headers.get("x-request-id") or f"vs-{uuid.uuid4().hex[:12]}"
        path = request.url.path
        skip_cookie = path in ("/api/health", "/api/ready", "/metrics")
        user_id: str | None = None
        new_cookie: str | None = None
        if not skip_cookie:
            user_id, new_cookie = resolve_user_identity(
                cookie_token=request.cookies.get(USER_COOKIE_NAME),
                header_value=request.headers.get(USER_HEADER_NAME),
                signing_secret=session_secret,
                allow_unsigned_header=not cfg.auth_required,
            )
            request.state.user_id = user_id
        else:
            request.state.user_id = "system"
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if user_id:
            response.headers[USER_ID_RESPONSE_HEADER] = user_id
        if new_cookie:
            proto = request.url.scheme
            if cfg.trust_proxy:
                fwd_proto = request.headers.get("x-forwarded-proto", "")
                if fwd_proto:
                    proto = fwd_proto.split(",")[0].strip().lower()
            response.set_cookie(
                key=USER_COOKIE_NAME,
                value=new_cookie,
                max_age=30 * 24 * 3600,
                httponly=True,
                samesite="lax",
                secure=(proto == "https"),
                path="/",
            )
        return response

    def require_auth(request: Request) -> None:
        if not verify_bearer_token(cfg.api_token, request.headers.get("authorization")):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def check_rate_limit(request: Request) -> None:
        uid = getattr(request.state, "user_id", "unknown")
        allowed_user, retry_user = limiter.allow(f"u:{uid}")
        if not allowed_user:
            raise HTTPException(
                status_code=429,
                detail="Per-user rate limit exceeded. Slow down and retry.",
                headers={"Retry-After": str(int(retry_user))},
            )
        ip = _client_ip(request, trust_proxy=cfg.trust_proxy)
        allowed_ip, retry_ip = ip_limiter.allow(f"ip:{ip}")
        if not allowed_ip:
            raise HTTPException(
                status_code=429,
                detail="Network rate limit exceeded. Slow down and retry.",
                headers={"Retry-After": str(int(retry_ip))},
            )

    @application.get("/", include_in_schema=False)
    async def serve_ui():
        if not WEB_INDEX.exists():
            raise HTTPException(status_code=404, detail="web/index.html not found")
        return FileResponse(WEB_INDEX)

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": application.version,
            "live_api": cfg.is_live,
            "mode": cfg.mode,
            "auth_required": cfg.auth_required,
            "active_turns": orch.active_turns,
            "models": {
                "flash": cfg.flash_model,
                "pro": cfg.pro_model,
                "llm": cfg.llm_model,
                "prism": cfg.prism_model,
                "stt": cfg.stt_model,
            },
            "speakers": {
                "flash": cfg.flash_speaker,
                "pro": cfg.pro_speaker,
            },
            "default_language": cfg.default_language,
            "supported_languages": [s.code for s in SUPPORTED_LANGUAGES],
            "limits": {
                "rate_limit_rpm": cfg.rate_limit_rpm,
                "max_upload_bytes": cfg.max_upload_bytes,
                "max_parallel_pro": cfg.max_parallel_pro,
            },
            "cache": orch.cache.stats(),
            "breaker": orch.breaker.snapshot().__dict__,
            "segment_breakers": orch.segment_breakers.snapshots(),
            "llm_breaker": orch.llm_breaker.snapshot().__dict__,
            "stt_breaker": orch.stt_breaker.snapshot().__dict__,
        }

    @application.get("/api/ready")
    async def ready():
        checks: dict[str, bool] = {}
        checks["cache_dir_writable"] = cfg.cache_dir.exists() and cfg.cache_dir.is_dir()
        checks["live_key_configured"] = (not cfg.is_live) or bool(cfg.sarvam_api_key)
        checks["breaker_not_stuck"] = True  # Flash fallback keeps service ready even when Pro breaker opens
        all_ok = all(checks.values())
        payload = {
            "ready": all_ok,
            "degraded": orch.breaker.snapshot().state == "open",
            "checks": checks,
        }
        return JSONResponse(status_code=200 if all_ok else 503, content=payload)

    @application.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_auth)])
    async def metrics() -> str:
        return _format_prometheus(orch)

    @application.get("/api/me")
    async def me(request: Request) -> dict[str, Any]:
        uid = getattr(request.state, "user_id", "unknown")
        return {
            "user_id": uid,
            "active_turns": orch.active_turns_for_user(uid),
            "rate_limit_rpm": cfg.rate_limit_rpm,
        }

    @application.post(
        "/api/synthesize/stream",
        dependencies=[Depends(require_auth), Depends(check_rate_limit)],
    )
    async def synthesize_stream(request: Request, payload: SynthesizePayload) -> StreamingResponse:
        if payload.turn_id and orch.is_turn_active(payload.turn_id):
            raise HTTPException(status_code=409, detail=f"Turn '{payload.turn_id}' is already active.")
        req = TurnRequest(
            text=payload.text,
            mode=payload.mode,
            language_code=payload.language_code,
            language_explicit=payload.language_code is not None,
            direct_script=payload.direct_script,
            sanitize_tags=payload.sanitize_tags,
            flash_speaker=payload.flash_speaker,
            pro_speaker=payload.pro_speaker,
            turn_id=payload.turn_id,
            history=payload.history,
            user_id=getattr(request.state, "user_id", "legacy"),
        )

        async def event_gen():
            async for evt in orch.run_turn_events(req):
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.websocket("/ws/turn")
    async def ws_turn(websocket: WebSocket) -> None:
        """Binary PCM16 WebSocket endpoint: zero base64 overhead + in-band {'type': 'cancel'} barge-in."""
        auth_hdr = websocket.headers.get("authorization")
        qp_token = websocket.query_params.get("token")
        candidate = auth_hdr or (f"Bearer {qp_token}" if qp_token else None)
        if not verify_bearer_token(cfg.api_token, candidate):
            await websocket.close(code=4401)
            return
        user_id, _ = resolve_user_identity(
            cookie_token=websocket.cookies.get(USER_COOKIE_NAME),
            header_value=websocket.headers.get(USER_HEADER_NAME),
            signing_secret=session_secret,
            allow_unsigned_header=not cfg.auth_required,
        )
        ip = websocket.client.host if websocket.client else "unknown"
        if cfg.trust_proxy:
            fwd = websocket.headers.get("x-forwarded-for")
            if fwd:
                ip = fwd.split(",")[0].strip()
        await websocket.accept()
        try:
            raw_msg = await websocket.receive_json()
        except WebSocketDisconnect:
            return
        except Exception:
            await websocket.send_json({"event": "error", "message": "Invalid JSON turn payload."})
            await websocket.close(code=1003)
            return
        allowed_u, retry_u = limiter.allow(f"u:{user_id}")
        allowed_ip, retry_ip = ip_limiter.allow(f"ip:{ip}")
        if not allowed_u or not allowed_ip:
            await websocket.send_json({
                "event": "error",
                "status_code": 429,
                "message": "Rate limit exceeded.",
                "retry_after_sec": int(retry_u if not allowed_u else retry_ip),
            })
            await websocket.close(code=4429)
            return
        try:
            payload = SynthesizePayload.model_validate(raw_msg)
        except Exception as exc:
            await websocket.send_json({"event": "error", "message": f"Validation error: {exc}"})
            await websocket.close(code=1003)
            return
        turn_id = payload.turn_id or uuid.uuid4().hex[:10]
        if orch.is_turn_active(turn_id):
            await websocket.send_json({"event": "error", "message": f"Turn '{turn_id}' is already active."})
            await websocket.close(code=4409)
            return
        req = TurnRequest(
            text=payload.text,
            mode=payload.mode,
            language_code=payload.language_code,
            language_explicit=payload.language_code is not None,
            direct_script=payload.direct_script,
            sanitize_tags=payload.sanitize_tags,
            flash_speaker=payload.flash_speaker,
            pro_speaker=payload.pro_speaker,
            turn_id=turn_id,
            history=payload.history,
            user_id=user_id,
            binary_chunks=True,
        )

        async def _listen_control() -> None:
            while True:
                try:
                    msg = await websocket.receive_json()
                except Exception:
                    orch.cancel_turn(turn_id, owner_id=user_id)
                    return
                if isinstance(msg, dict) and str(msg.get("type") or "").lower() == "cancel":
                    orch.cancel_turn(turn_id, owner_id=user_id)
                    return

        ctrl_task = asyncio.create_task(_listen_control())
        try:
            async for evt in orch.run_turn_events(req):
                if evt.get("event") == "audio_chunk" and "pcm_bytes" in evt:
                    frame = _pack_pcm_frame(
                        int(evt.get("index", 0)),
                        int(evt.get("sample_rate", cfg.sample_rate)),
                        evt["pcm_bytes"],
                    )
                    await websocket.send_bytes(frame)
                else:
                    await websocket.send_json(evt)
        except WebSocketDisconnect:
            orch.cancel_turn(turn_id, owner_id=user_id)
        finally:
            ctrl_task.cancel()
            await asyncio.gather(ctrl_task, return_exceptions=True)

    @application.post("/api/cancel/{turn_id}", dependencies=[Depends(require_auth)])
    async def cancel_turn(request: Request, turn_id: str) -> dict[str, Any]:
        if not TURN_ID_RE.match(turn_id):
            raise HTTPException(status_code=400, detail="Invalid turn_id format.")
        uid = getattr(request.state, "user_id", "unknown")
        cancelled = orch.cancel_turn(turn_id, owner_id=uid)
        if cancelled < 0:
            raise HTTPException(status_code=403, detail="Cannot cancel another user's turn.")
        return {"turn_id": turn_id, "user_id": uid, "cancelled_tasks": cancelled}

    @application.post(
        "/api/transcribe",
        dependencies=[Depends(require_auth), Depends(check_rate_limit)],
    )
    async def transcribe_audio(
        file: UploadFile = File(...),
        language_code: str = "unknown",
    ) -> dict[str, Any]:
        raw = await file.read(cfg.max_upload_bytes + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        if len(raw) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Audio upload exceeds {cfg.max_upload_bytes} bytes limit.",
            )
        stt_before = orch.stt_breaker.snapshot().state
        if not orch.stt_breaker.allow_request():
            wait_s = max(1, int(orch.stt_breaker.snapshot().retry_after_sec))
            raise HTTPException(
                status_code=503,
                detail="STT service temporarily unavailable (circuit open). Retry shortly.",
                headers={"Retry-After": str(wait_s)},
            )
        stt_probe = stt_before == "half_open"
        stt_settled = False
        try:
            res = await orch.client.transcribe(
                raw,
                filename=file.filename or "audio.wav",
                language_code=language_code,
                mode="codemix",
            )
            orch.stt_breaker.record_success()
            stt_settled = True
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            retry_after = getattr(exc, "retry_after_sec", None)
            if status in (400, 401, 403, 413, 422):
                orch.stt_breaker.release_probe()
                stt_settled = True
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            orch.stt_breaker.record_failure(status, retry_after)
            stt_settled = True
            if status == 429:
                raise HTTPException(status_code=429, detail=str(exc)) from exc
            raise HTTPException(status_code=502, detail=f"Upstream STT error: {exc}") from exc
        finally:
            if stt_probe and not stt_settled:
                orch.stt_breaker.release_probe()
        return {
            "transcript": res.transcript,
            "language_code": res.language_code,
            "latency_ms": res.latency_ms,
            "request_id": res.request_id,
        }

    @application.post("/api/simulate/429", dependencies=[Depends(require_auth)])
    async def simulate_429() -> dict[str, Any]:
        """Demo-mode hook to trigger one simulated 429 and watch Pro -> Flash degradation."""
        if isinstance(orch.client, MockSarvamClient):
            orch.client.inject_429_once = True
            return {"armed": True, "message": "Next Pro call will return a simulated 429."}
        raise HTTPException(status_code=400, detail="Only available in mock/demo mode.")

    def _resolve_scope(request: Request, scope: str) -> tuple[str, str | None]:
        clean = (scope or "me").strip().lower()
        if clean not in ("me", "all"):
            raise HTTPException(status_code=400, detail="scope must be 'me' or 'all'.")
        if clean == "all":
            return "all", None
        return "me", getattr(request.state, "user_id", "unknown")

    @application.get("/api/telemetry", dependencies=[Depends(require_auth)])
    async def telemetry(request: Request, limit: int = 30, scope: str = "me") -> dict[str, Any]:
        clamped = max(1, min(limit, 200))
        uid = getattr(request.state, "user_id", "unknown")
        resolved_scope, filter_uid = _resolve_scope(request, scope)
        return {
            "user_id": uid,
            "scope": resolved_scope,
            "user_active_turns": orch.active_turns_for_user(uid),
            "summary": orch.telemetry.summary(user_id=filter_uid),
            "cache": orch.cache.stats(),
            "breaker": orch.breaker.snapshot().__dict__,
            "segment_breakers": orch.segment_breakers.snapshots(),
            "llm_breaker": orch.llm_breaker.snapshot().__dict__,
            "stt_breaker": orch.stt_breaker.snapshot().__dict__,
            "events": orch.telemetry.list_events(limit=clamped, user_id=filter_uid),
        }

    @application.get("/api/languages")
    async def languages() -> dict[str, Any]:
        return {
            "default_language": cfg.default_language,
            "languages": list_languages_payload(),
        }

    @application.get("/api/feedback.md", response_class=PlainTextResponse, dependencies=[Depends(require_auth)])
    async def feedback_markdown(request: Request, scope: str = "me") -> str:
        _, filter_uid = _resolve_scope(request, scope)
        return orch.telemetry.export_feedback_markdown(user_id=filter_uid)

    @application.get("/api/bug-report.json", dependencies=[Depends(require_auth)])
    async def bug_report_json(request: Request, scope: str = "me") -> dict[str, Any]:
        _, filter_uid = _resolve_scope(request, scope)
        models = {
            "flash": cfg.flash_model,
            "pro": cfg.pro_model,
            "llm": cfg.llm_model,
            "prism": cfg.prism_model,
            "stt": cfg.stt_model,
        }
        return orch.telemetry.export_bug_bundle(models=models, user_id=filter_uid)

    return application


settings = Settings.from_env()
app = create_app(settings)
orchestrator = app.state.orchestrator
