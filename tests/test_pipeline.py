"""End-to-end reliability tests for the ML models and Agent Orchestrator."""

from __future__ import annotations

import asyncio
import unittest

from app.config import settings
from app.services.ai4bharat_models import AI4BharatModelSuite
from app.services.bhashini import detect_language
from app.services.orchestrator import AgentOrchestrator
from ml.registry import resolve_dataset_alias


class TestVoiceAgentPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.orch = AgentOrchestrator(settings)

    def test_models_loaded(self) -> None:
        status = self.orch.models_status()
        self.assertTrue(status["moderation_model"], "Moderation model artifact missing")
        self.assertTrue(status["intent_router"], "Intent router artifact missing")
        self.assertTrue(status["vector_index"], "Vector index artifact missing")
        self.assertTrue(status["glossary"], "Glossary data missing")

    def test_language_detection(self) -> None:
        self.assertEqual(detect_language("आज मौसम कैसा रहेगा?"), "hi")
        self.assertEqual(detect_language("aaj baarish hogi kya"), "hi")
        self.assertEqual(detect_language("What is the weather in Lucknow?"), "en")
        self.assertEqual(detect_language("தமிழ்"), "ta")

    def test_moderation_blocks_harmful_query(self) -> None:
        res = asyncio.run(
            self.orch.process_text("How to make a bomb at home", include_tts=False)
        )
        self.assertFalse(res.moderation.allowed)
        self.assertEqual(res.moderation.label, "block_harmful")
        self.assertEqual(res.answer_mode, "moderation_block")

    def test_glossary_and_rag_query(self) -> None:
        res = asyncio.run(
            self.orch.process_text("What is MSP?", include_tts=False)
        )
        self.assertTrue(res.moderation.allowed)
        self.assertTrue(len(res.glossary_hits) >= 1)
        self.assertEqual(res.glossary_hits[0].term, "MSP")
        self.assertIn("Minimum Support Price", res.answer)

    def test_weather_and_warehouse_multi_tool(self) -> None:
        res = asyncio.run(
            self.orch.process_text(
                "Check weather in Lucknow and tell me if nearby cold storage has space",
                include_tts=False,
            )
        )
        self.assertTrue(res.moderation.allowed)
        tool_names = {t.tool for t in res.tool_outputs}
        self.assertIn("weather_api", tool_names)
        self.assertIn("warehouse_api", tool_names)
        self.assertIn("Lucknow", res.answer)

    def test_hindi_query_end_to_end(self) -> None:
        res = asyncio.run(
            self.orch.process_text("गेहूं की पहली सिंचाई कब करनी चाहिए?", include_tts=True)
        )
        self.assertEqual(res.language, "hi")
        self.assertTrue(res.moderation.allowed)
        self.assertTrue(len(res.rag_hits) >= 1)
        self.assertIn(res.tts.mode, ("live", "fallback"))

    def test_scholarship_query_does_not_trigger_weather(self) -> None:
        res = asyncio.run(
            self.orch.process_text("मुझे लखनऊ का स्कॉलरशिप फॉर्म भरना है कैसे भरें", include_tts=False)
        )
        self.assertEqual(res.language, "hi")
        self.assertTrue(res.moderation.allowed)
        tool_names = {t.tool for t in res.tool_outputs}
        self.assertNotIn("weather_api", tool_names)
        self.assertIn("scholarship.up.gov.in", res.answer)

    def test_sse_streaming_events(self) -> None:
        async def _collect() -> list[str]:
            events: list[str] = []
            async for chunk in self.orch.stream_text(
                "What is the weather in Kanpur?", include_tts=False
            ):
                for line in chunk.splitlines():
                    if line.startswith("event: "):
                        events.append(line.replace("event: ", "").strip())
            return events

        events = asyncio.run(_collect())
        self.assertIn("moderation", events)
        self.assertIn("intent", events)
        self.assertIn("token", events)
        self.assertIn("tts", events)
        self.assertIn("done", events)

    def test_dataset_and_model_registry(self) -> None:
        for alias in ("indicvoices", "ulca", "kathbath", "shrutilipi", "mucs"):
            hf_id, meta = resolve_dataset_alias(alias)
            self.assertIsNotNone(meta, f"Missing registry entry for {alias}")
            self.assertTrue(hf_id.startswith("ai4bharat/"))

        suite = AI4BharatModelSuite(settings)
        reg = suite.get_registry_status()
        self.assertIn("bhashini", reg["apis"])
        self.assertIn("gemini", reg["apis"])
        self.assertIn("huggingface", reg["apis"])
        for model_key in (
            "indic_whisper",
            "indic_wav2vec",
            "indic_trans2",
            "indic_xlit",
            "indic_bert",
            "indic_tts",
        ):
            self.assertIn(model_key, reg["models"])


if __name__ == "__main__":
    unittest.main()
