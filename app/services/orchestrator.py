"""Main Agent Orchestrator implementing the uploaded architecture diagram end-to-end."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from app.config import Settings
from app.schemas import (
    AgentQueryResponse,
    GlossaryHit,
    IntentResult,
    ModerationResult,
    RetrievalHit,
    StageLatency,
    ToolOutput,
    TTSResult,
)
from app.services.bhashini import BhashiniService, detect_language
from app.services.glossary import GlossaryService
from app.services.llm import LLMService
from app.services.tools import ToolsService, extract_city
from ml.intent_router import IntentRouterService
from ml.moderation import ModerationService
from ml.retriever import VectorRetriever


class AgentOrchestrator:
    """Coordinates ASR -> Moderation -> Intent -> Glossary/RAG/APIs -> Context Aggregation -> LLM -> TTS."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.bhashini = BhashiniService(settings)
        self.glossary = GlossaryService(settings.data_dir / "glossary.json")
        self.tools = ToolsService(settings)
        self.llm = LLMService(settings)

        self.moderation = ModerationService(settings.artifacts_dir / "moderation_model.joblib")
        self.intent_router = IntentRouterService(settings.artifacts_dir / "intent_router.joblib")
        self.retriever = VectorRetriever(settings.artifacts_dir / "vector_index.joblib")
        self._mtimes: dict[str, float] = self._snapshot_mtimes()

    def _snapshot_mtimes(self) -> dict[str, float]:
        paths = {
            "moderation_model": self.settings.artifacts_dir / "moderation_model.joblib",
            "intent_router": self.settings.artifacts_dir / "intent_router.joblib",
            "vector_index": self.settings.artifacts_dir / "vector_index.joblib",
            "glossary": self.settings.data_dir / "glossary.json",
        }
        return {k: (p.stat().st_mtime if p.exists() else 0.0) for k, p in paths.items()}

    def _reload_if_changed(self) -> None:
        current = self._snapshot_mtimes()
        if current["moderation_model"] != self._mtimes.get("moderation_model"):
            self.moderation.reload()
        if current["intent_router"] != self._mtimes.get("intent_router"):
            self.intent_router.reload()
        if current["vector_index"] != self._mtimes.get("vector_index"):
            self.retriever.reload()
        if current["glossary"] != self._mtimes.get("glossary"):
            self.glossary.reload()
        self._mtimes = current

    def reload_models(self) -> dict[str, bool]:
        status = {
            "moderation_model": self.moderation.reload(),
            "intent_router": self.intent_router.reload(),
            "vector_index": self.retriever.reload(),
            "glossary": self.glossary.reload() > 0,
        }
        self._mtimes = self._snapshot_mtimes()
        return status

    def models_status(self) -> dict[str, bool]:
        return {
            "moderation_model": self.moderation.loaded,
            "intent_router": self.intent_router.loaded,
            "vector_index": self.retriever.loaded,
            "glossary": len(self.glossary.entries) > 0,
        }

    def load_metrics_summary(self) -> dict[str, Any]:
        metrics_path: Path = self.settings.artifacts_dir / "metrics.json"
        if not metrics_path.exists():
            return {}
        try:
            return json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    async def process_text(
        self,
        query: str,
        language: str | None = None,
        location: str | None = "Lucknow",
        include_tts: bool = True,
        session_id: str | None = None,
        asr_mode: str = "text_input",
        asr_ms: float = 0.0,
        initial_warnings: list[str] | None = None,
    ) -> AgentQueryResponse:
        t_start = time.perf_counter()
        self._reload_if_changed()
        request_id = str(uuid.uuid4())
        warnings: list[str] = list(initial_warnings or [])
        lat = StageLatency(asr_ms=round(asr_ms, 2))

        detected_lang = detect_language(query, language)
        city = extract_city(query, location)

        # 1. Moderation
        t0 = time.perf_counter()
        mod_dict = self.moderation.predict(query)
        lat.moderation_ms = round((time.perf_counter() - t0) * 1000, 2)
        mod_res = ModerationResult(**mod_dict)

        if not mod_res.allowed:
            block_msg = (
                "यह अनुरोध सुरक्षा या विषय सीमा के बाहर है। कृपया कृषि, मौसम, गोदाम या सरकारी योजनाओं के बारे में पूछें।"
                if detected_lang == "hi"
                else mod_res.reason
            )
            t_tts = time.perf_counter()
            tts_raw = (
                await self.bhashini.synthesize(block_msg, detected_lang)
                if include_tts
                else {"language": detected_lang, "mode": "skipped", "note": "include_tts=false"}
            )
            lat.tts_ms = round((time.perf_counter() - t_tts) * 1000, 2)
            lat.total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            return AgentQueryResponse(
                request_id=request_id,
                session_id=session_id,
                query=query,
                language=detected_lang,
                asr_mode=asr_mode,  # type: ignore[arg-type]
                moderation=mod_res,
                intent=None,
                answer=block_msg,
                answer_mode="moderation_block",
                tts=TTSResult(**tts_raw),
                latencies=lat,
                warnings=warnings,
            )

        # 2. Intent Routing
        t0 = time.perf_counter()
        intent_dict = self.intent_router.predict(query)
        lat.intent_ms = round((time.perf_counter() - t0) * 1000, 2)
        intent_res = IntentResult(**intent_dict)
        selected = set(intent_res.tools_selected)

        # 3. Main Agent Processing (Glossary + Vector Search + External APIs in parallel)
        t_ret = time.perf_counter()
        glossary_hits_raw = self.glossary.search(query, top_k=2) if ("glossary_search" in selected or "vector_rag" in selected) else []
        rag_hits_raw = self.retriever.search(query, top_k=3) if "vector_rag" in selected else []
        lat.retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 2)

        tool_tasks = []
        if "weather_api" in selected:
            tool_tasks.append(self.tools.get_weather(city))
        if "warehouse_api" in selected:
            tool_tasks.append(self.tools.get_warehouse_status(city, query=query))

        t_tools = time.perf_counter()
        tool_outputs_raw: list[dict[str, Any]] = []
        if tool_tasks:
            results = await asyncio.gather(*tool_tasks, return_exceptions=True)
            for item in results:
                if isinstance(item, Exception):
                    warnings.append(f"Tool execution failed: {type(item).__name__}")
                else:
                    tool_outputs_raw.append(item)
        lat.tools_ms = round((time.perf_counter() - t_tools) * 1000, 2)

        # 4. Context Aggregation & LLM Generation
        t_llm = time.perf_counter()
        answer, answer_mode, llm_warning = await self.llm.generate(
            query=query,
            language=detected_lang,
            intent=intent_res.intent,
            glossary_hits=glossary_hits_raw,
            rag_hits=rag_hits_raw,
            tool_outputs=tool_outputs_raw,
        )
        lat.llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)
        if llm_warning:
            warnings.append(llm_warning)

        # 5. TTS Synthesis
        t_tts = time.perf_counter()
        tts_raw = (
            await self.bhashini.synthesize(answer, detected_lang)
            if include_tts
            else {"language": detected_lang, "mode": "skipped", "note": "include_tts=false"}
        )
        lat.tts_ms = round((time.perf_counter() - t_tts) * 1000, 2)
        lat.total_ms = round((time.perf_counter() - t_start) * 1000, 2)

        return AgentQueryResponse(
            request_id=request_id,
            session_id=session_id,
            query=query,
            language=detected_lang,
            asr_mode=asr_mode,  # type: ignore[arg-type]
            moderation=mod_res,
            intent=intent_res,
            answer=answer,
            answer_mode=answer_mode,  # type: ignore[arg-type]
            glossary_hits=[GlossaryHit(**g) for g in glossary_hits_raw],
            rag_hits=[RetrievalHit(**r) for r in rag_hits_raw],
            tool_outputs=[ToolOutput(**t) for t in tool_outputs_raw],
            tts=TTSResult(**tts_raw),
            latencies=lat,
            warnings=warnings,
        )

    async def stream_text(
        self,
        query: str,
        language: str | None = None,
        location: str | None = "Lucknow",
        include_tts: bool = True,
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        """Yields Server-Sent Events (SSE) for real-time stage streaming in the UI."""

        def _sse(event: str, data: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        yield _sse("stage", {"stage": "language_detection", "status": "started"})
        response = await self.process_text(
            query=query,
            language=language,
            location=location,
            include_tts=include_tts,
            session_id=session_id,
        )
        yield _sse("moderation", response.moderation.model_dump())
        if response.intent:
            yield _sse("intent", response.intent.model_dump())
        if response.glossary_hits or response.rag_hits or response.tool_outputs:
            yield _sse(
                "context",
                {
                    "glossary_hits": [g.model_dump() for g in response.glossary_hits],
                    "rag_hits": [r.model_dump() for r in response.rag_hits],
                    "tool_outputs": [t.model_dump() for t in response.tool_outputs],
                },
            )
        # Stream answer tokens cleanly in small chunks
        words = response.answer.split()
        for i in range(0, len(words), 6):
            chunk = " ".join(words[i : i + 6]) + (" " if i + 6 < len(words) else "")
            yield _sse("token", {"text": chunk})
            await asyncio.sleep(0.01)

        yield _sse("tts", response.tts.model_dump())
        yield _sse("done", response.model_dump())
