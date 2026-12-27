"""Pydantic request and response schemas for the voice agent API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TextQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="User query text")
    language: str | None = Field(
        default=None,
        description="Optional ISO-639-1 language code (auto-detected if omitted)",
    )
    location: str | None = Field(
        default="Lucknow",
        description="Optional city/district for weather and warehouse lookups",
    )
    include_tts: bool = Field(
        default=True,
        description="Whether to invoke TTS synthesis for the final answer",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional client session identifier for tracing",
    )


class ModerationResult(BaseModel):
    allowed: bool
    label: Literal["allow", "block_harmful", "redirect_offtopic"]
    confidence: float
    reason: str
    method: str = "ml_classifier"


class IntentResult(BaseModel):
    intent: str
    confidence: float
    tools_selected: list[str]
    all_scores: dict[str, float] = Field(default_factory=dict)


class RetrievalHit(BaseModel):
    doc_id: str
    title: str
    text: str
    score: float
    source: str
    language: str = "en"


class GlossaryHit(BaseModel):
    term: str
    definition: str
    language: str
    aliases: list[str] = Field(default_factory=list)
    score: float


class ToolOutput(BaseModel):
    tool: str
    status: Literal["live", "fallback", "error"]
    data: dict[str, Any]


class TTSResult(BaseModel):
    language: str
    mode: Literal["live", "fallback", "skipped"]
    audio_base64: str | None = None
    mime_type: str | None = None
    note: str = ""


class StageLatency(BaseModel):
    asr_ms: float = 0.0
    moderation_ms: float = 0.0
    intent_ms: float = 0.0
    retrieval_ms: float = 0.0
    tools_ms: float = 0.0
    llm_ms: float = 0.0
    tts_ms: float = 0.0
    total_ms: float = 0.0


class AgentQueryResponse(BaseModel):
    request_id: str
    session_id: str | None = None
    query: str
    language: str
    asr_mode: Literal["text_input", "live", "fallback"] = "text_input"
    moderation: ModerationResult
    intent: IntentResult | None = None
    answer: str
    answer_mode: Literal["live_llm", "offline_grounded", "moderation_block"] = "offline_grounded"
    glossary_hits: list[GlossaryHit] = Field(default_factory=list)
    rag_hits: list[RetrievalHit] = Field(default_factory=list)
    tool_outputs: list[ToolOutput] = Field(default_factory=list)
    tts: TTSResult
    latencies: StageLatency
    warnings: list[str] = Field(default_factory=list)


class VoiceTranscriptRequest(BaseModel):
    audio_base64: str = Field(..., min_length=4, description="Base64-encoded audio bytes")
    audio_format: str = Field(default="wav", description="Audio format: wav, mp3, flac, ogg")
    source_language: str | None = Field(default=None, description="Optional source language code")
    location: str | None = Field(default="Lucknow")
    include_tts: bool = Field(default=True)
    hint_text: str | None = Field(
        default=None,
        description="Optional demo transcript used only when Bhashini live API is unavailable",
    )
    session_id: str | None = Field(default=None)


class HealthResponse(BaseModel):
    status: str
    app_name: str
    env: str
    external_mode: str
    models_loaded: dict[str, bool]
    services: dict[str, str]
    metrics_summary: dict[str, Any] = Field(default_factory=dict)
