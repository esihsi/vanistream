"""FastAPI server exposing VaniStream SSE waterfall, STT, barge-in cancel, and telemetry."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings
from .orchestrator import TurnRequest, VaniStreamOrchestrator
from .sarvam_client import MockSarvamClient

settings = Settings.from_env()
orchestrator = VaniStreamOrchestrator(settings)
WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    await orchestrator.client.aclose()


app = FastAPI(
    title="VaniStream",
    version="0.1.0",
    description="Real-time Flash-to-Pro hybrid expressive TTS streaming runtime for Sarvam Bulbul v4 Pro.",
    lifespan=lifespan,
)


class SynthesizePayload(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    mode: str = Field("vanistream", pattern="^(vanistream|raw_pro|flash_only)$")
    language_code: str | None = None
    direct_script: bool = False
    flash_speaker: str | None = None
    pro_speaker: str | None = None
    turn_id: str | None = None


@app.get("/", include_in_schema=False)
async def serve_ui():
    if not WEB_INDEX.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(WEB_INDEX)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "live_api": settings.is_live,
        "mode": settings.mode,
        "models": {
            "flash": settings.flash_model,
            "pro": settings.pro_model,
            "llm": settings.llm_model,
            "prism": settings.prism_model,
            "stt": settings.stt_model,
        },
        "speakers": {
            "flash": settings.flash_speaker,
            "pro": settings.pro_speaker,
        },
        "cache": orchestrator.cache.stats(),
        "breaker": orchestrator.breaker.snapshot().__dict__,
    }


@app.post("/api/synthesize/stream")
async def synthesize_stream(payload: SynthesizePayload) -> StreamingResponse:
    req = TurnRequest(
        text=payload.text,
        mode=payload.mode,
        language_code=payload.language_code,
        direct_script=payload.direct_script,
        flash_speaker=payload.flash_speaker,
        pro_speaker=payload.pro_speaker,
        turn_id=payload.turn_id,
    )

    async def event_gen():
        async for evt in orchestrator.run_turn_events(req):
            yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/cancel/{turn_id}")
async def cancel_turn(turn_id: str) -> dict[str, Any]:
    cancelled = orchestrator.cancel_turn(turn_id)
    return {"turn_id": turn_id, "cancelled_tasks": cancelled}


@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language_code: str = "unknown",
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    res = await orchestrator.client.transcribe(
        raw,
        filename=file.filename or "audio.wav",
        language_code=language_code,
        mode="codemix",
    )
    return {
        "transcript": res.transcript,
        "language_code": res.language_code,
        "latency_ms": res.latency_ms,
        "request_id": res.request_id,
    }


@app.post("/api/simulate/429")
async def simulate_429() -> dict[str, Any]:
    """Demo-mode hook to trigger one simulated 429 and watch Pro -> Flash degradation."""
    if isinstance(orchestrator.client, MockSarvamClient):
        orchestrator.client.inject_429_once = True
        return {"armed": True, "message": "Next Pro call will return a simulated 429."}
    raise HTTPException(status_code=400, detail="Only available in mock/demo mode.")


@app.get("/api/telemetry")
async def telemetry(limit: int = 30) -> dict[str, Any]:
    return {
        "summary": orchestrator.telemetry.summary(),
        "cache": orchestrator.cache.stats(),
        "breaker": orchestrator.breaker.snapshot().__dict__,
        "events": orchestrator.telemetry.list_events(limit=limit),
    }


@app.get("/api/feedback.md", response_class=PlainTextResponse)
async def feedback_markdown() -> str:
    return orchestrator.telemetry.export_feedback_markdown()
