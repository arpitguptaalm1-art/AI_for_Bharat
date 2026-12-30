"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Minimal .env loader (avoids hard dependency on python-dotenv)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "AI for Bharat Voice Agent"))
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    app_host: str = field(default_factory=lambda: os.getenv("APP_HOST", "0.0.0.0"))
    app_port: int = field(default_factory=lambda: int(os.getenv("APP_PORT", "8000")))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    artifacts_dir: Path = field(
        default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", str(BASE_DIR / "artifacts")))
    )
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
    )

    external_mode: str = field(default_factory=lambda: os.getenv("EXTERNAL_MODE", "auto").lower())
    request_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_SECONDS", "8.0"))
    )
    max_retries: int = field(default_factory=lambda: int(os.getenv("MAX_RETRIES", "2")))

    # Bhashini
    bhashini_user_id: str = field(default_factory=lambda: os.getenv("BHASHINI_USER_ID", ""))
    bhashini_api_key: str = field(default_factory=lambda: os.getenv("BHASHINI_API_KEY", ""))
    bhashini_pipeline_id: str = field(default_factory=lambda: os.getenv("BHASHINI_PIPELINE_ID", ""))
    bhashini_inference_url: str = field(
        default_factory=lambda: os.getenv(
            "BHASHINI_INFERENCE_URL",
            "https://dhruva-api.bhashini.gov.in/services/inference/pipeline",
        )
    )

    # LLM (Gemini recommended, plus OpenAI / Groq / Ollama / offline fallback)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").lower())
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))

    # Hugging Face & optional AI4Bharat local/HF models
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", ""))
    enable_indic_whisper: bool = field(
        default_factory=lambda: os.getenv("ENABLE_INDIC_WHISPER", "false").lower() == "true"
    )
    indic_whisper_model: str = field(
        default_factory=lambda: os.getenv("INDIC_WHISPER_MODEL", "ai4bharat/whisper-medium-hi")
    )
    enable_indic_wav2vec: bool = field(
        default_factory=lambda: os.getenv("ENABLE_INDIC_WAV2VEC", "false").lower() == "true"
    )
    enable_indic_trans2: bool = field(
        default_factory=lambda: os.getenv("ENABLE_INDIC_TRANS2", "false").lower() == "true"
    )
    enable_indic_xlit: bool = field(
        default_factory=lambda: os.getenv("ENABLE_INDIC_XLIT", "false").lower() == "true"
    )
    enable_indic_bert: bool = field(
        default_factory=lambda: os.getenv("ENABLE_INDIC_BERT", "false").lower() == "true"
    )
    enable_indic_tts: bool = field(
        default_factory=lambda: os.getenv("ENABLE_INDIC_TTS", "false").lower() == "true"
    )

    # Weather
    weather_api_url: str = field(
        default_factory=lambda: os.getenv("WEATHER_API_URL", "https://api.open-meteo.com/v1/forecast")
    )

    # Limits & CORS
    max_query_chars: int = field(default_factory=lambda: int(os.getenv("MAX_QUERY_CHARS", "1000")))
    allowed_origins: list[str] = field(
        default_factory=lambda: [
            o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
        ]
    )

    @property
    def bhashini_configured(self) -> bool:
        return bool(
            self.external_mode != "fallback"
            and self.bhashini_user_id
            and self.bhashini_api_key
            and self.bhashini_pipeline_id
        )

    @property
    def gemini_configured(self) -> bool:
        return bool(
            self.external_mode != "fallback"
            and self.llm_provider != "offline"
            and (self.gemini_api_key or (self.llm_provider == "gemini" and self.llm_api_key))
        )

    @property
    def llm_configured(self) -> bool:
        if self.external_mode == "fallback" or self.llm_provider == "offline":
            return False
        if self.gemini_configured:
            return True
        if self.llm_provider == "ollama":
            return True
        return bool(self.llm_api_key)


settings = Settings()
