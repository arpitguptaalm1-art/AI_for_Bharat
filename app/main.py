"""FastAPI backend entrypoint for the AI for Bharat Multilingual Voice Agent."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.schemas import (
    AgentQueryResponse,
    HealthResponse,
    TextQueryRequest,
    VoiceTranscriptRequest,
)
from app.services.ai4bharat_models import AI4BharatModelSuite
from app.services.auth import SESSION_COOKIE_NAME, SESSION_TTL_DAYS, AuthService, extract_session_token
from app.services.eligibility_engine import (
    ELIGIBILITY_SCHEMES,
    EligibilityAssessmentStore,
    UserEligibilityProfile,
    evaluate_all_schemes,
    evaluate_scheme,
)
from app.services.orchestrator import AgentOrchestrator
from app.services.scheme_analyzer import SchemeAnalyzerService

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

orchestrator = AgentOrchestrator(settings)
model_suite = AI4BharatModelSuite(settings)
scheme_analyzer = SchemeAnalyzerService()
eligibility_store = EligibilityAssessmentStore(settings.data_dir / "eligibility_assessments.db")
auth_service = AuthService(settings.data_dir / "auth.db")

ALLOWED_FIGURES = {
    "cleaning_summary.svg",
    "category_distribution.svg",
    "model_comparison.svg",
    "confusion_matrix.svg",
}


class SchemePredictRequest(BaseModel):
    scheme_name: str = Field(..., min_length=2, description="Scheme title")
    details: str = Field(..., min_length=5, description="Scheme overview/details")
    benefits: str = ""
    eligibility: str = ""
    application: str = ""
    documents: str = ""
    tags: str = ""
    level: str = "State"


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


APP_STATIC_DIR = Path(__file__).resolve().parent / "static"
APP_ASSETS_DIR = APP_STATIC_DIR / "assets"
DEMO_HTML_PATH = APP_STATIC_DIR / "index.html"

APP_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/assets", StaticFiles(directory=str(APP_ASSETS_DIR)), name="ui_assets")
app.mount("/ui", StaticFiles(directory=str(APP_STATIC_DIR)), name="ui_static")
if scheme_analyzer.static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(scheme_analyzer.static_dir)), name="scheme_static")


@app.get("/", tags=["system"])
async def root() -> FileResponse:
    """Serve the unified SchemeSense web application."""
    return FileResponse(DEMO_HTML_PATH, media_type="text/html")


@app.get("/api/info", tags=["system"])
async def api_info() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "ui": "/",
        "voice_demo_ui": "/demo",
        "scheme_analyzer_ui": "/schemes",
        "docs": "/docs",
        "health": "/health",
        "ready": "/ready",
    }


@app.get("/styles.css", include_in_schema=False)
async def serve_ui_styles() -> FileResponse:
    return FileResponse(APP_STATIC_DIR / "styles.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
async def serve_ui_script() -> FileResponse:
    return FileResponse(APP_STATIC_DIR / "app.js", media_type="application/javascript")


class EligibilityExplainRequest(BaseModel):
    scheme_id: str
    status: str
    matching_criteria: list[str] = Field(default_factory=list)
    unmatched_criteria: list[str] = Field(default_factory=list)
    verification_items: list[str] = Field(default_factory=list)
    required_documents: list[str] = Field(default_factory=list)
    language: str = "en"


@app.get("/i18n.js", include_in_schema=False)
async def serve_ui_i18n() -> FileResponse:
    return FileResponse(APP_STATIC_DIR / "i18n.js", media_type="application/javascript")


@app.get("/eligibility.js", include_in_schema=False)
async def serve_ui_eligibility() -> FileResponse:
    return FileResponse(APP_STATIC_DIR / "eligibility.js", media_type="application/javascript")


@app.get("/auth.js", include_in_schema=False)
async def serve_ui_auth() -> FileResponse:
    return FileResponse(APP_STATIC_DIR / "auth.js", media_type="application/javascript")


class AuthRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=200)
    password: str = Field(..., min_length=6, max_length=128)


class AuthLoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=200)
    password: str = Field(..., min_length=1, max_length=128)


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_DAYS * 24 * 60 * 60,
        httponly=True,
        samesite="lax",
        secure=False,
        path="/",
    )


@app.post("/api/v1/auth/register", tags=["auth"])
async def auth_register(payload: AuthRegisterRequest, response: Response) -> dict[str, object]:
    user, token = auth_service.register(
        full_name=payload.full_name,
        email=payload.email,
        password=payload.password,
    )
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/v1/auth/login", tags=["auth"])
async def auth_login(payload: AuthLoginRequest, response: Response) -> dict[str, object]:
    user, token = auth_service.login(email=payload.email, password=payload.password)
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/v1/auth/logout", tags=["auth"])
async def auth_logout(request: Request, response: Response) -> dict[str, object]:
    auth_service.revoke_token(extract_session_token(request))
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "logged_out"}


def _require_user(request: Request) -> dict[str, object]:
    return auth_service.require_user(request)


@app.get("/api/v1/auth/me", tags=["auth"])
async def auth_me(user: dict[str, object] = Depends(_require_user)) -> dict[str, object]:
    return {"user": user}


@app.get("/api/v1/eligibility/history", tags=["eligibility"])
async def list_saved_eligibility(
    user: dict[str, object] = Depends(_require_user),
) -> dict[str, object]:
    """Return saved eligibility assessments belonging to the authenticated user."""
    items = eligibility_store.list_by_user(str(user["id"]))
    return {"total": len(items), "items": items}


@app.get("/api/v1/eligibility/schemes", tags=["eligibility"])
async def list_eligibility_schemes() -> dict[str, object]:
    """Return structured government schemes with criteria, benefits, documents, and official sources."""
    return {"total": len(ELIGIBILITY_SCHEMES), "schemes": ELIGIBILITY_SCHEMES}


@app.get("/api/v1/eligibility/schemes/{scheme_id}", tags=["eligibility"])
async def get_eligibility_scheme(scheme_id: str) -> dict[str, object]:
    for s in ELIGIBILITY_SCHEMES:
        if s["scheme_id"] == scheme_id:
            return s
    raise HTTPException(status_code=404, detail="Scheme not found")


@app.post("/api/v1/eligibility/check", tags=["eligibility"])
async def check_eligibility(
    profile: UserEligibilityProfile,
    request: Request,
    scheme_ids: str | None = Query(None, description="Comma-separated scheme IDs to check"),
) -> dict[str, object]:
    """Evaluate user profile against selected schemes using the deterministic rule-based engine."""
    current_user = auth_service.get_current_user_optional(request)
    if profile.consent_to_save and current_user is None:
        raise HTTPException(
            status_code=401,
            detail="Please log in to save your eligibility assessment.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    ids = [s.strip() for s in scheme_ids.split(",")] if scheme_ids else None
    result = evaluate_all_schemes(profile, scheme_ids=ids)
    if profile.consent_to_save and current_user is not None:
        result["assessment_id"] = eligibility_store.save(profile, result["counts"], user_id=str(current_user["id"]))
    return result


@app.post("/api/v1/eligibility/match", tags=["eligibility"])
async def match_all_eligibility_schemes(profile: UserEligibilityProfile, request: Request) -> dict[str, object]:
    """Find All Schemes For Me: evaluate profile against all structured schemes ranked by relevance."""
    current_user = auth_service.get_current_user_optional(request)
    if profile.consent_to_save and current_user is None:
        raise HTTPException(
            status_code=401,
            detail="Please log in to save your eligibility assessment.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    result = evaluate_all_schemes(profile)
    if profile.consent_to_save and current_user is not None:
        result["assessment_id"] = eligibility_store.save(profile, result["counts"], user_id=str(current_user["id"]))
    return result


@app.post("/api/v1/eligibility/explain", tags=["eligibility"])
async def explain_eligibility(req: EligibilityExplainRequest) -> dict[str, object]:
    """Explain a rule-based eligibility result in plain language (never invents criteria)."""
    scheme = next((s for s in ELIGIBILITY_SCHEMES if s["scheme_id"] == req.scheme_id), None)
    if not scheme:
        raise HTTPException(status_code=404, detail="Scheme not found")

    lang = (req.language or "en").lower().split("-")[0][:2]
    prompt = (
        f"Explain the rule-based eligibility result for the scheme '{scheme['scheme_name']}' "
        f"to a citizen in simple language (2-4 short sentences, no markdown asterisks).\n"
        f"RULE-BASED STATUS: {req.status}\n"
        f"MATCHING CRITERIA: {req.matching_criteria}\n"
        f"UNMATCHED CRITERIA: {req.unmatched_criteria}\n"
        f"NEEDS VERIFICATION: {req.verification_items}\n"
        f"REQUIRED DOCUMENTS: {req.required_documents}\n"
        f"Strict rule: Do NOT invent any new eligibility criteria and clearly state this does not guarantee approval."
    )
    answer, mode, warning = await orchestrator.llm.generate(
        query=prompt,
        language=lang,
        intent="knowledge_qa",
        glossary_hits=[],
        rag_hits=[],
        tool_outputs=[],
    )
    return {
        "scheme_id": req.scheme_id,
        "scheme_name": scheme["scheme_name"],
        "status": req.status,
        "explanation": answer,
        "mode": mode,
        "warning": warning,
    }


@app.get("/demo", tags=["system"])
async def demo_ui() -> FileResponse:
    """Unified SchemeSense UI (focused on Multilingual Voice Agent)."""
    return FileResponse(DEMO_HTML_PATH, media_type="text/html")


@app.get("/schemes", tags=["scheme_analyzer"])
async def schemes_ui() -> FileResponse:
    """Unified SchemeSense UI (focused on Scheme Analyziser)."""
    return FileResponse(DEMO_HTML_PATH, media_type="text/html")


@app.get("/api/v1/schemes/search", tags=["scheme_analyzer"])
async def schemes_search(
    q: str = Query("", description="Search query across 3,397 schemes"),
    category: str = Query("", description="Optional category filter"),
    level: str = Query("", description="Optional State/Central filter"),
    limit: int = Query(12, ge=1, le=50),
) -> dict[str, object]:
    """Search and filter the 3,397 cleaned Indian Government Schemes."""
    return scheme_analyzer.search_schemes(query=q, category=category, level=level, limit=limit)


@app.get("/api/health", tags=["scheme_analyzer"])
async def schemes_health() -> dict[str, object]:
    st = scheme_analyzer.status()
    return {
        "status": "ok" if st["loaded"] else "degraded",
        "models_loaded": st["loaded"],
        "primary_classes": st["primary_classes"],
    }


@app.post("/api/predict", tags=["scheme_analyzer"])
@app.post("/api/v1/schemes/analyze", tags=["scheme_analyzer"])
async def schemes_predict(req: SchemePredictRequest) -> dict[str, object]:
    if not scheme_analyzer.loaded:
        raise HTTPException(status_code=503, detail=scheme_analyzer.load_error or "Scheme models unavailable.")
    return scheme_analyzer.analyze(
        scheme_name=req.scheme_name,
        details=req.details,
        benefits=req.benefits,
        eligibility=req.eligibility,
        application=req.application,
        documents=req.documents,
        tags=req.tags,
        level=req.level,
    )


@app.get("/api/overview", tags=["scheme_analyzer"])
@app.get("/api/v1/schemes/overview", tags=["scheme_analyzer"])
async def schemes_overview() -> dict[str, object]:
    if not scheme_analyzer.loaded:
        raise HTTPException(status_code=503, detail=scheme_analyzer.load_error or "Scheme reports unavailable.")
    return scheme_analyzer.get_overview()


@app.get("/api/sample-errors", tags=["scheme_analyzer"])
async def schemes_sample_errors(limit: int = 25) -> dict[str, object]:
    return scheme_analyzer.get_sample_errors(limit=limit)


@app.get("/api/figures/{filename}", tags=["scheme_analyzer"])
async def schemes_figure(filename: str) -> FileResponse:
    if filename not in ALLOWED_FIGURES:
        raise HTTPException(status_code=404, detail="Chart not found")
    path = scheme_analyzer.figures_dir / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chart file missing")
    return FileResponse(path, media_type="image/svg+xml")


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        env=settings.app_env,
        external_mode=settings.external_mode,
        models_loaded={**orchestrator.models_status(), "scheme_analyzer": scheme_analyzer.loaded},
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
async def reload_artifacts(
    _: dict[str, object] = Depends(_require_user),
) -> dict[str, object]:
    """Hot-reload newly trained ML artifacts (requires authentication)."""
    status = orchestrator.reload_models()
    status["scheme_analyzer"] = scheme_analyzer.reload()
    return {"reloaded": status, "metrics": orchestrator.load_metrics_summary()}
