"""Bhashini integration: Language Detection, ASR, and TTS with offline fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from app.config import Settings
from app.services.indic_whisper import IndicWhisperService

logger = logging.getLogger(__name__)

# Unicode block detection for major Indian scripts
SCRIPT_RANGES: list[tuple[str, re.Pattern[str]]] = [
    ("hi", re.compile(r"[\u0900-\u097F]")),  # Devanagari (Hindi/Marathi)
    ("bn", re.compile(r"[\u0980-\u09FF]")),  # Bengali/Assamese
    ("pa", re.compile(r"[\u0A00-\u0A7F]")),  # Gurmukhi (Punjabi)
    ("gu", re.compile(r"[\u0A80-\u0AFF]")),  # Gujarati
    ("or", re.compile(r"[\u0B00-\u0B7F]")),  # Odia
    ("ta", re.compile(r"[\u0B80-\u0BFF]")),  # Tamil
    ("te", re.compile(r"[\u0C00-\u0C7F]")),  # Telugu
    ("kn", re.compile(r"[\u0C80-\u0CFF]")),  # Kannada
    ("ml", re.compile(r"[\u0D00-\u0D7F]")),  # Malayalam
]

HINGLISH_MARKERS = {
    "kya", "hai", "batao", "kaise", "kab", "aaj", "kal", "baarish", "mausam",
    "godam", "gehu", "kisan", "fasal", "namaste", "dhanyavad", "kitna", "jagah",
}


def detect_language(text: str, explicit_language: str | None = None) -> str:
    """Detect Indian language using Unicode scripts + Hinglish keyword heuristic."""
    if explicit_language and explicit_language.strip():
        return explicit_language.strip().lower()[:5]

    for lang_code, pattern in SCRIPT_RANGES:
        if pattern.search(text):
            return lang_code

    tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if len(tokens & HINGLISH_MARKERS) >= 1:
        return "hi"
    return "en"


class BhashiniService:
    """Handles ASR and TTS via Bhashini Pipeline API with reliable offline fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.indic_whisper = IndicWhisperService(settings)

    @property
    def mode(self) -> str:
        if self.settings.bhashini_configured:
            return "live"
        if self.indic_whisper.enabled:
            return "indic_whisper" if self.indic_whisper.ready else "indic_whisper_needs_deps"
        return "fallback"

    def _headers(self) -> dict[str, str]:
        return {
            "userID": self.settings.bhashini_user_id,
            "ulcaApiKey": self.settings.bhashini_api_key,
            "Content-Type": "application/json",
        }

    async def transcribe(
        self,
        audio_base64: str,
        audio_format: str = "wav",
        source_language: str | None = None,
        hint_text: str | None = None,
    ) -> dict[str, Any]:
        """Run Bhashini ASR; falls back gracefully when keys are missing or API fails."""
        lang = source_language or "hi"

        if self.settings.bhashini_configured:
            payload = {
                "pipelineTasks": [
                    {
                        "taskType": "asr",
                        "config": {
                            "language": {"sourceLanguage": lang},
                            "audioFormat": audio_format,
                            "samplingRate": 16000,
                        },
                    }
                ],
                "inputData": {"audio": [{"audioContent": audio_base64}]},
            }
            try:
                async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                    resp = await client.post(
                        self.settings.bhashini_inference_url,
                        headers=self._headers(),
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    transcript = (
                        data.get("pipelineResponse", [{}])[0]
                        .get("output", [{}])[0]
                        .get("source", "")
                        .strip()
                    )
                    if transcript:
                        return {
                            "text": transcript,
                            "language": detect_language(transcript, source_language),
                            "mode": "live",
                            "warning": None,
                        }
            except Exception as exc:
                logger.warning("Bhashini ASR live call failed (%s); using fallback.", exc)
                fallback_text = (hint_text or "").strip() or "What is the weather and warehouse status in Lucknow?"
                return {
                    "text": fallback_text,
                    "language": detect_language(fallback_text, source_language),
                    "mode": "fallback",
                    "warning": f"Bhashini ASR unavailable ({type(exc).__name__}); used fallback transcript.",
                }

        # Priority 2: Local IndicWhisper ASR (no Bhashini key required!)
        if self.indic_whisper.enabled:
            whisper_res = self.indic_whisper.transcribe_base64(
                audio_base64=audio_base64,
                audio_format=audio_format,
                source_language=source_language,
            )
            if whisper_res["ok"]:
                text = whisper_res["text"]
                return {
                    "text": text,
                    "language": detect_language(text, source_language),
                    "mode": "live",
                    "warning": None,
                }
            fallback_text = (hint_text or "").strip() or "What is the weather and warehouse status in Lucknow?"
            return {
                "text": fallback_text,
                "language": detect_language(fallback_text, source_language),
                "mode": "fallback",
                "warning": f"IndicWhisper unavailable ({whisper_res['error']}); used fallback transcript.",
            }

        fallback_text = (hint_text or "").strip() or "What is the weather and warehouse status in Lucknow?"
        return {
            "text": fallback_text,
            "language": detect_language(fallback_text, source_language),
            "mode": "fallback",
            "warning": "Neither Bhashini nor IndicWhisper configured; used fallback mode.",
        }

    async def synthesize(self, text: str, language: str = "en", gender: str = "female") -> dict[str, Any]:
        """Run Bhashini TTS; returns audio_base64 when live or structured fallback metadata."""
        if not text.strip():
            return {
                "language": language,
                "mode": "skipped",
                "audio_base64": None,
                "mime_type": None,
                "note": "Empty text; TTS skipped.",
            }

        if self.settings.bhashini_configured:
            payload = {
                "pipelineTasks": [
                    {
                        "taskType": "tts",
                        "config": {
                            "language": {"sourceLanguage": language},
                            "gender": gender,
                        },
                    }
                ],
                "inputData": {"input": [{"source": text[:800]}]},
            }
            try:
                async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                    resp = await client.post(
                        self.settings.bhashini_inference_url,
                        headers=self._headers(),
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    audio_content = (
                        data.get("pipelineResponse", [{}])[0]
                        .get("audio", [{}])[0]
                        .get("audioContent")
                    )
                    if audio_content:
                        return {
                            "language": language,
                            "mode": "live",
                            "audio_base64": audio_content,
                            "mime_type": "audio/wav",
                            "note": "Synthesized via Bhashini TTS.",
                        }
            except Exception as exc:
                logger.warning("Bhashini TTS live call failed (%s); returning fallback metadata.", exc)
                return {
                    "language": language,
                    "mode": "fallback",
                    "audio_base64": None,
                    "mime_type": None,
                    "note": f"Bhashini TTS unavailable ({type(exc).__name__}); client may use browser Web Speech API fallback.",
                }

        return {
            "language": language,
            "mode": "fallback",
            "audio_base64": None,
            "mime_type": None,
            "note": "Bhashini TTS keys not configured; client may use browser Web Speech API fallback.",
        }
