"""Local IndicWhisper ASR adapter using Hugging Face Transformers (lazy-loaded)."""

from __future__ import annotations

import base64
import importlib.util
import logging
import tempfile
from pathlib import Path
from typing import Any

from app.config import Settings

logger = logging.getLogger(__name__)


class IndicWhisperService:
    """Lazy-loading Whisper/IndicWhisper speech-to-text service.

    Priority: only loads model weights on the first voice transcription call when
    ENABLE_INDIC_WHISPER=true, keeping server startup fast and low-memory.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipe: Any = None
        self._load_error: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.settings.enable_indic_whisper)

    @property
    def model_id(self) -> str:
        return self.settings.indic_whisper_model

    @property
    def packages_available(self) -> bool:
        return (
            importlib.util.find_spec("transformers") is not None
            and importlib.util.find_spec("torch") is not None
        )

    @property
    def ready(self) -> bool:
        return self.enabled and self.packages_available

    def _ensure_loaded(self) -> bool:
        if self._pipe is not None:
            return True
        if not self.enabled:
            self._load_error = "ENABLE_INDIC_WHISPER is false in .env"
            return False
        if not self.packages_available:
            self._load_error = "Install transformers first: pip install transformers accelerate"
            return False

        try:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            logger.info("Loading IndicWhisper model '%s' (device=%s)...", self.model_id, device)
            kwargs: dict[str, Any] = {
                "model": self.model_id,
                "device": device,
                "torch_dtype": torch_dtype,
            }
            if self.settings.hf_token:
                kwargs["token"] = self.settings.hf_token
            self._pipe = pipeline("automatic-speech-recognition", **kwargs)
            self._load_error = None
            logger.info("IndicWhisper loaded successfully.")
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed to load IndicWhisper '%s': %s", self.model_id, self._load_error)
            return False

    def transcribe_base64(
        self,
        audio_base64: str,
        audio_format: str = "wav",
        source_language: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe base64-encoded audio bytes using IndicWhisper."""
        if not self._ensure_loaded():
            return {
                "ok": False,
                "text": "",
                "error": self._load_error or "IndicWhisper unavailable",
            }

        tmp_path: Path | None = None
        try:
            # Strip optional data URL prefix (e.g. data:audio/webm;base64,...)
            raw_b64 = audio_base64.split(",", 1)[1] if "," in audio_base64 else audio_base64
            audio_bytes = base64.b64decode(raw_b64)
            suffix = f".{audio_format.lstrip('.').lower() or 'wav'}"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)

            generate_kwargs: dict[str, Any] = {"task": "transcribe"}
            if source_language:
                lang_map = {
                    "hi": "hindi",
                    "en": "english",
                    "bn": "bengali",
                    "ta": "tamil",
                    "te": "telugu",
                    "mr": "marathi",
                    "gu": "gujarati",
                    "kn": "kannada",
                    "ml": "malayalam",
                    "pa": "punjabi",
                    "or": "odia",
                }
                lang_name = lang_map.get(source_language.lower()[:2])
                if lang_name:
                    generate_kwargs["language"] = lang_name

            result = self._pipe(str(tmp_path), generate_kwargs=generate_kwargs)
            text = str(result.get("text", "")).strip()
            return {"ok": bool(text), "text": text, "error": None if text else "Empty transcript"}
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.warning("IndicWhisper transcription failed: %s", err)
            return {"ok": False, "text": "", "error": err}
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
