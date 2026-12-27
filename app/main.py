"""FastAPI backend entrypoint for the AI for Bharat Multilingual Voice Agent."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from app.config import settings
from app.schemas import (
    AgentQueryResponse,
    HealthResponse,
    TextQueryRequest,
    VoiceTranscriptRequest,
)
from app.services.ai4bharat_models import AI4BharatModelSuite
from app.services.orchestrator import AgentOrchestrator

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

orchestrator = AgentOrchestrator(settings)
model_suite = AI4BharatModelSuite(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    status = orchestrator.models_status()
    logger.info("Starting %s | models=%s | external_mode=%s", settings.app_name, status, settings.external_mode)
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=(
        "Production-structured, hackathon-ready multilingual voice agent backend implementing "
        "Bhashini ASR/TTS, Moderation ML, Intent Router ML, Glossary Search, Hybrid Vector RAG, "
        "Weather & Warehouse APIs, Context Aggregation, Agentic LLM, and SSE streaming."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


DEMO_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", tags=["system"])
async def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "demo_ui": "/demo",
        "docs": "/docs",
        "health": "/health",
        "ready": "/ready",
    }


@app.get("/demo", tags=["system"])
async def demo_ui() -> FileResponse:
    """Interactive browser voice demo UI using your microphone + SSE streaming."""
    return FileResponse(DEMO_HTML_PATH, media_type="text/html")


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        env=settings.app_env,
        external_mode=settings.external_mode,
        models_loaded=orchestrator.models_status(),
        services={
            "bhashini_asr_tts": orchestrator.bhashini.mode,
            "llm": orchestrator.llm.mode,
            "weather_api": "fallback" if settings.external_mode == "fallback" else "live_with_fallback",
            "warehouse_api": "demo_fallback",
        },
        metrics_summary=orchestrator.load_metrics_summary(),
    )


@app.get("/ready", tags=["system"])
async def ready() -> dict[str, object]:
    models = orchestrator.models_status()
    all_ready = all(models.values())
    return {
        "ready": all_ready,
        "models": models,
        "note": "Ready for traffic" if all_ready else "Run `python -m ml.train` to generate missing artifacts.",
    }


@app.post("/api/v1/query/text", response_model=AgentQueryResponse, tags=["agent"])
async def query_text(payload: TextQueryRequest) -> AgentQueryResponse:
    if len(payload.query) > settings.max_query_chars:
        raise HTTPException(status_code=400, detail=f"Query exceeds max length of {settings.max_query_chars} chars.")
    return await orchestrator.process_text(
        query=payload.query,
        language=payload.language,
        location=payload.location,
        include_tts=payload.include_tts,
        session_id=payload.session_id,
    )


@app.post("/api/v1/query/voice", response_model=AgentQueryResponse, tags=["agent"])
async def query_voice(payload: VoiceTranscriptRequest) -> AgentQueryResponse:
    t0 = time.perf_counter()
    asr_res = await orchestrator.bhashini.transcribe(
        audio_base64=payload.audio_base64,
        audio_format=payload.audio_format,
        source_language=payload.source_language,
        hint_text=payload.hint_text,
    )
    asr_ms = (time.perf_counter() - t0) * 1000
    warnings = [asr_res["warning"]] if asr_res.get("warning") else []
    return await orchestrator.process_text(
        query=asr_res["text"],
        language=asr_res["language"],
        location=payload.location,
        include_tts=payload.include_tts,
        session_id=payload.session_id,
        asr_mode=asr_res["mode"],
        asr_ms=asr_ms,
        initial_warnings=warnings,
    )


@app.post("/api/v1/query/stream", tags=["agent"])
async def query_stream(payload: TextQueryRequest) -> StreamingResponse:
    generator = orchestrator.stream_text(
        query=payload.query,
        language=payload.language,
        location=payload.location,
        include_tts=payload.include_tts,
        session_id=payload.session_id,
    )
    return StreamingResponse(generator, media_type="text/event-stream")


@app.get("/api/v1/glossary", tags=["knowledge"])
async def search_glossary(q: str = Query(..., min_length=1), top_k: int = Query(3, ge=1, le=10)) -> dict[str, object]:
    hits = orchestrator.glossary.search(q, top_k=top_k)
    return {"query": q, "count": len(hits), "hits": hits}


@app.get("/api/v1/registry", tags=["system"])
async def get_registry() -> dict[str, object]:
    """Return status of Bhashini, Gemini, HF datasets (IndicVoices/ULCA/KathBath/Shrutilipi/MUCS), and AI4Bharat models."""
    return model_suite.get_registry_status()


@app.post("/api/v1/admin/reload", tags=["admin"])
async def reload_artifacts() -> dict[str, object]:
    """Hot-reload newly trained ML artifacts without restarting the backend."""
    status = orchestrator.reload_models()
    return {"reloaded": status, "metrics": orchestrator.load_metrics_summary()}
