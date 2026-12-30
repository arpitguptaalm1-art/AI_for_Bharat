"""Agentic LLM generation wrapper with grounded offline synthesis fallback."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi (Devanagari script)",
    "ta": "Tamil (Tamil script)",
    "te": "Telugu (Telugu script)",
    "bn": "Bengali (Bengali script)",
    "mr": "Marathi (Devanagari script)",
    "gu": "Gujarati (Gujarati script)",
    "kn": "Kannada (Kannada script)",
    "ml": "Malayalam (Malayalam script)",
    "pa": "Punjabi (Gurmukhi script)",
    "or": "Odia (Odia script)",
    "as": "Assamese (Assamese script)",
    "ur": "Urdu (Urdu script)",
}

SYSTEM_PROMPT = (
    "You are an AI for Bharat multilingual voice assistant helping farmers, students, teachers, and rural citizens. "
    "Answer clearly, concisely, and accurately. "
    "CRITICAL RULE: Always write your ENTIRE response in the exact TARGET LANGUAGE specified in the prompt "
    "(using its native script), even if the user query or retrieved context is written in English or another language. "
    "Use the provided context (weather, warehouse, glossary, and knowledge base hits) whenever it is relevant to the question. "
    "If the retrieved context is NOT relevant to the user's question (for example, a question about pensions or another scheme not in context), "
    "IGNORE the irrelevant context and answer the user's actual question directly using general, accurate public-scheme knowledge. "
    "Do not use markdown asterisks (**) so the answer reads cleanly when spoken aloud. "
    "Never fabricate live weather readings or specific warehouse prices/capacities not present in context."
)


def _format_offline_answer(
    query: str,
    language: str,
    intent: str,
    glossary_hits: list[dict[str, Any]],
    rag_hits: list[dict[str, Any]],
    tool_outputs: list[dict[str, Any]],
) -> str:
    """Deterministic, context-grounded answer synthesizer for offline/hackathon reliability."""
    if intent == "smalltalk":
        if language == "hi":
            return (
                "नमस्ते! मैं आपका एग्री और वेयरहाउस वॉइस असिस्टेंट हूं। "
                "आप मुझसे मौसम पूर्वानुमान, कोल्ड स्टोरेज/गोदाम की खाली जगह, MSP/KCC जैसी शब्दावली, "
                "या फसल और सरकारी योजनाओं के बारे में पूछ सकते हैं।"
            )
        return (
            "Hello! I am your AI for Bharat multilingual voice assistant. "
            "You can ask me about weather forecasts, cold storage or warehouse availability, "
            "agriculture terms (MSP, KCC, PMFBY, NPK), crop care, or government schemes."
        )

    parts: list[str] = []

    for tool in tool_outputs:
        if tool["tool"] == "weather_api":
            d = tool["data"]
            loc = d.get("location", "your city")
            parts.append(
                f"Weather in {loc} ({tool['status']}): {d.get('temperature_c')}°C, "
                f"humidity {d.get('humidity_pct')}%, wind {d.get('wind_speed_kmh')} km/h, "
                f"rain probability {d.get('rain_probability_pct')}%"
                + (f". Advisory: {d['advisory']}" if d.get("advisory") else ".")
            )
        elif tool["tool"] == "warehouse_api":
            d = tool["data"]
            facilities = d.get("facilities", [])
            if facilities:
                lines = [
                    f"{f['name']} ({f['type'].replace('_', ' ')}): "
                    f"{f['available_capacity_mt']}/{f['total_capacity_mt']} MT free, "
                    f"Rs {f['rate_per_quintal_month_inr']}/quintal/month "
                    f"(crops: {', '.join(f['crops'])})"
                    for f in facilities
                ]
                parts.append(
                    f"Warehouse options near {d.get('location', 'your city')}: " + "; ".join(lines) + "."
                )

    if glossary_hits:
        top_g = glossary_hits[0]
        parts.append(f"{top_g['term']}: {top_g['definition']}")

    if rag_hits:
        top_r = rag_hits[0]
        parts.append(str(top_r["text"]))

    if not parts:
        if language == "hi":
            return (
                "मुझे इस प्रश्न के लिए सटीक जानकारी नहीं मिली। कृपया मौसम, गोदाम/कोल्ड स्टोरेज, "
                "MSP, PM-KISAN या फसल देखभाल से जुड़ा प्रश्न पूछें।"
            )
        return (
            "I could not find exact context for that query yet. Try asking about weather, "
            "warehouse capacity, glossary terms (MSP, KCC, NPK), or crop advisory."
        )

    return " ".join(parts)


class LLMService:
    """Calls OpenAI-compatible / Gemini / Ollama APIs when configured, else offline synthesis."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def mode(self) -> str:
        return "live" if self.settings.llm_configured else "offline_grounded"

    def _build_context_block(
        self,
        glossary_hits: list[dict[str, Any]],
        rag_hits: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
    ) -> str:
        sections: list[str] = []
        if tool_outputs:
            sections.append(f"TOOL OUTPUTS:\n{tool_outputs}")
        if glossary_hits:
            sections.append(f"GLOSSARY HITS:\n{glossary_hits}")
        if rag_hits:
            sections.append(f"VECTOR RAG HITS:\n{rag_hits}")
        return "\n\n".join(sections) or "No external context retrieved."

    async def generate(
        self,
        query: str,
        language: str,
        intent: str,
        glossary_hits: list[dict[str, Any]],
        rag_hits: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
    ) -> tuple[str, str, str | None]:
        """Returns (answer_text, answer_mode, optional_warning)."""
        context = self._build_context_block(glossary_hits, rag_hits, tool_outputs)
        lang_key = (language or "en").lower().split("-")[0][:2]
        lang_name = LANGUAGE_NAMES.get(lang_key, language or "English")
        user_prompt = (
            f"TARGET LANGUAGE: {lang_name} (code: {lang_key})\n"
            f"IMPORTANT: Respond ONLY in {lang_name}. Translate any English context facts into {lang_name} naturally.\n"
            f"Intent: {intent}\n"
            f"User query: {query}\n\n{context}\n\nProvide a helpful, concise plain-text answer in {lang_name}."
        )

        if self.settings.llm_configured:
            provider = self.settings.llm_provider

            # Gemini API (recommended)
            gemini_key = self.settings.gemini_api_key or (
                self.settings.llm_api_key if provider == "gemini" else ""
            )
            if gemini_key and provider in ("gemini", "auto"):
                primary_model = self.settings.gemini_model or "gemini-3.1-flash-lite-preview"
                # Replace deprecated models if still set in .env
                if primary_model in ("gemini-2.0-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-1.5-flash"):
                    primary_model = "gemini-3.1-flash-lite-preview"
                candidate_models = [primary_model]
                for fallback_model in (
                    "gemini-3.1-flash-lite-preview",
                    "gemini-3-flash-preview",
                    "gemini-3.5-flash-lite",
                    "gemini-flash-lite-latest",
                ):
                    if fallback_model not in candidate_models:
                        candidate_models.append(fallback_model)

                gemini_timeout = max(float(self.settings.request_timeout_seconds), 15.0)
                last_err = ""
                discovered = False
                idx = 0
                while idx < len(candidate_models):
                    model = candidate_models[idx]
                    idx += 1
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                    try:
                        async with httpx.AsyncClient(timeout=gemini_timeout) as client:
                            resp = await client.post(
                                url,
                                params={"key": gemini_key},
                                json={
                                    "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                                    "generationConfig": {"temperature": 0.2, "maxOutputTokens": 650},
                                },
                            )
                            resp.raise_for_status()
                            data = resp.json()
                            candidates = data.get("candidates") or []
                            if candidates:
                                parts = candidates[0].get("content", {}).get("parts") or []
                                content = "".join(p.get("text", "") for p in parts).strip()
                                if content:
                                    return content, "live_llm", None
                    except httpx.HTTPStatusError as exc:
                        detail = ""
                        try:
                            err_json = exc.response.json()
                            detail = err_json.get("error", {}).get("message", "")[:120]
                        except Exception:
                            detail = exc.response.text[:120]
                        last_err = f"HTTP {exc.response.status_code} ({model}): {detail}"
                        logger.warning("Gemini API call failed: %s", last_err)

                        # Auto-discover live generateContent models for this API key on 404
                        if exc.response.status_code == 404 and not discovered:
                            discovered = True
                            try:
                                async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                                    list_resp = await client.get(
                                        "https://generativelanguage.googleapis.com/v1beta/models",
                                        params={"key": gemini_key},
                                    )
                                    list_resp.raise_for_status()
                                    models_data = list_resp.json().get("models", [])
                                    for m in models_data:
                                        methods = m.get("supportedGenerationMethods") or []
                                        if "generateContent" not in methods:
                                            continue
                                        m_name = str(m.get("name", "")).replace("models/", "")
                                        lower_m = m_name.lower()
                                        if (
                                            m_name
                                            and "flash" in lower_m
                                            and not any(bad in lower_m for bad in ("tts", "image", "audio", "live", "embedding"))
                                            and m_name not in candidate_models
                                        ):
                                            candidate_models.append(m_name)
                            except Exception as list_exc:
                                logger.warning("Gemini model discovery failed: %s", list_exc)

                        if exc.response.status_code not in (404, 429, 503):
                            break
                    except httpx.TimeoutException as exc:
                        last_err = f"{type(exc).__name__} ({model})"
                        logger.warning("Gemini API call timed out (%s); trying next model.", last_err)
                        continue
                    except Exception as exc:
                        last_err = f"{type(exc).__name__} ({model}): {exc}"
                        logger.warning("Gemini API call failed: %s", last_err)
                        break

                warning = f"Gemini unavailable [{last_err}]; used offline grounded synthesis."
                return (
                    _format_offline_answer(query, language, intent, glossary_hits, rag_hits, tool_outputs),
                    "offline_grounded",
                    warning,
                )

            if provider == "ollama":
                try:
                    url = f"{self.settings.ollama_host.rstrip('/')}/api/chat"
                    model = self.settings.llm_model or "llama3.2:3b"
                    async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                        resp = await client.post(
                            url,
                            json={
                                "model": model,
                                "stream": False,
                                "messages": [
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": user_prompt},
                                ],
                            },
                        )
                        resp.raise_for_status()
                        content = resp.json().get("message", {}).get("content", "").strip()
                        if content:
                            return content, "live_llm", None
                except Exception as exc:
                    logger.warning("Ollama LLM call failed (%s); using offline synthesis.", exc)
                    warning = f"Ollama unavailable ({type(exc).__name__}); used offline grounded synthesis."
                    return (
                        _format_offline_answer(query, language, intent, glossary_hits, rag_hits, tool_outputs),
                        "offline_grounded",
                        warning,
                    )

            # OpenAI-compatible providers (openai, groq, auto with LLM_BASE_URL)
            if provider in ("openai", "groq", "auto") and self.settings.llm_api_key:
                base_url = self.settings.llm_base_url.strip()
                if not base_url:
                    base_url = (
                        "https://api.groq.com/openai/v1"
                        if provider == "groq"
                        else "https://api.openai.com/v1"
                    )
                model = self.settings.llm_model or (
                    "llama-3.1-8b-instant" if provider == "groq" else "gpt-4o-mini"
                )
                try:
                    async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                        resp = await client.post(
                            f"{base_url.rstrip('/')}/chat/completions",
                            headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
                            json={
                                "model": model,
                                "temperature": 0.2,
                                "max_tokens": 350,
                                "messages": [
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": user_prompt},
                                ],
                            },
                        )
                        resp.raise_for_status()
                        content = resp.json()["choices"][0]["message"]["content"].strip()
                        if content:
                            return content, "live_llm", None
                except Exception as exc:
                    logger.warning("LLM API call failed (%s); using offline synthesis.", exc)
                    warning = f"LLM provider unavailable ({type(exc).__name__}); used offline grounded synthesis."
                    return (
                        _format_offline_answer(query, language, intent, glossary_hits, rag_hits, tool_outputs),
                        "offline_grounded",
                        warning,
                    )

        return (
            _format_offline_answer(query, language, intent, glossary_hits, rag_hits, tool_outputs),
            "offline_grounded",
            None,
        )
