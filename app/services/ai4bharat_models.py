"""Optional adapters and status reporting for the 6 AI4Bharat Hugging Face models."""

from __future__ import annotations

import importlib.util
from typing import Any

from app.config import Settings
from ml.registry import DATASET_REGISTRY, MODEL_REGISTRY


class AI4BharatModelSuite:
    """Tracks readiness of optional AI4Bharat models without failing when weights aren't installed."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _is_pkg_installed(self, pkg_name: str) -> bool:
        return importlib.util.find_spec(pkg_name) is not None

    def _toggle_value(self, key: str) -> bool:
        mapping = {
            "indic_whisper": self.settings.enable_indic_whisper,
            "indic_wav2vec": self.settings.enable_indic_wav2vec,
            "indic_trans2": self.settings.enable_indic_trans2,
            "indic_xlit": self.settings.enable_indic_xlit,
            "indic_bert": self.settings.enable_indic_bert,
            "indic_tts": self.settings.enable_indic_tts,
        }
        return mapping.get(key, False)

    def get_registry_status(self) -> dict[str, Any]:
        transformers_ready = self._is_pkg_installed("transformers")
        torch_ready = self._is_pkg_installed("torch")

        models_out: dict[str, dict[str, Any]] = {}
        for key, meta in MODEL_REGISTRY.items():
            enabled = self._toggle_value(key)
            models_out[key] = {
                **meta,
                "enabled": enabled,
                "runtime_ready": bool(enabled and transformers_ready and torch_ready),
                "mode": "local_hf" if (enabled and transformers_ready and torch_ready) else "standby_fallback",
            }

        return {
            "apis": {
                "bhashini": {
                    "purpose": "Speech (ASR), language detection, TTS",
                    "required": True,
                    "status": "live" if self.settings.bhashini_configured else "fallback",
                },
                "gemini": {
                    "purpose": "Chatbot generation and intent understanding",
                    "required": "recommended",
                    "status": "live" if self.settings.gemini_configured else "fallback",
                    "model": self.settings.gemini_model,
                },
                "huggingface": {
                    "purpose": "Custom ML models & Indic speech datasets",
                    "required": "optional",
                    "token_configured": bool(self.settings.hf_token),
                    "transformers_installed": transformers_ready,
                    "torch_installed": torch_ready,
                },
            },
            "datasets": DATASET_REGISTRY,
            "models": models_out,
        }
