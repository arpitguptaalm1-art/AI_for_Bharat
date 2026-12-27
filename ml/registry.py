"""Central registry of AI4Bharat / Indic datasets and models used by the project."""

from __future__ import annotations

from typing import Any

# Public / community Hugging Face dataset mappings for the 5 Indic speech datasets.
# Note: Some datasets are large or gated on Hugging Face (set HF_TOKEN in .env if needed).
DATASET_REGISTRY: dict[str, dict[str, Any]] = {
    "indicvoices": {
        "display_name": "IndicVoices (AI4Bharat)",
        "hf_id": "ai4bharat/IndicVoices",
        "default_config": "hindi",
        "default_split": "valid",
        "text_fields": ["text", "normalized", "verbatim", "transcript"],
        "streaming_recommended": True,
        "gated": True,
        "notes": "22 Indian languages conversational speech; requires accepting terms on HF + HF_TOKEN.",
    },
    "kathbath": {
        "display_name": "KathBath (AI4Bharat)",
        "hf_id": "ai4bharat/Kathbath",
        "default_config": "hindi",
        "default_split": "valid",
        "text_fields": ["text", "transcript", "sentence"],
        "streaming_recommended": True,
        "gated": False,
        "notes": "Read speech benchmark across 12 Indian languages from AI4Bharat IndicSUPERB.",
    },
    "shrutilipi": {
        "display_name": "Shrutilipi (AI4Bharat)",
        "hf_id": "ai4bharat/Shrutilipi",
        "default_config": "hindi",
        "default_split": "train",
        "text_fields": ["text", "sentence", "transcript"],
        "streaming_recommended": True,
        "gated": False,
        "notes": "Large-scale labelled ASR corpus mined from All India Radio news bulletins.",
    },
    "ulca": {
        "display_name": "ULCA Speech Datasets (Bhashini)",
        "hf_id": "ai4bharat/IndicASR",
        "default_config": None,
        "default_split": "train",
        "text_fields": ["text", "transcript", "sentence"],
        "streaming_recommended": True,
        "gated": False,
        "notes": "ULCA/Bhashini catalog spans many sub-datasets; download directly from https://bhashini.gov.in/ulca or pass a specific HF mirror ID.",
    },
    "mucs": {
        "display_name": "MUCS (Multilingual and Code-Switching ASR)",
        "hf_id": "ai4bharat/MUCS",
        "default_config": "hindi",
        "default_split": "train",
        "text_fields": ["text", "transcript", "sentence"],
        "streaming_recommended": True,
        "gated": False,
        "notes": "Code-switching and multilingual Indian speech dataset; verify exact mirror/config name if using a community upload.",
    },
}

# AI4Bharat model suite mapped to pipeline roles.
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "indic_whisper": {
        "display_name": "IndicWhisper",
        "role": "Speech-to-text (ASR)",
        "hf_id": "ai4bharat/whisper-medium-hi",
        "stage": "asr",
        "env_toggle": "ENABLE_INDIC_WHISPER",
        "notes": "Fine-tuned Whisper models for Indic ASR; primary local fallback when Bhashini ASR is unavailable.",
    },
    "indic_wav2vec": {
        "display_name": "IndicWav2Vec",
        "role": "Speech recognition (CTC ASR)",
        "hf_id": "ai4bharat/indicwav2vec-hindi",
        "stage": "asr",
        "env_toggle": "ENABLE_INDIC_WAV2VEC",
        "notes": "Lightweight CTC acoustic model good for low-latency Indic speech recognition.",
    },
    "indic_trans2": {
        "display_name": "IndicTrans2",
        "role": "Language translation (Indic <-> EN / Indic <-> Indic)",
        "hf_id": "ai4bharat/indictrans2-indic-en-1B",
        "stage": "translation",
        "env_toggle": "ENABLE_INDIC_TRANS2",
        "notes": "Translate regional queries into English for retrieval/tools and translate answers back.",
    },
    "indic_xlit": {
        "display_name": "IndicXlit",
        "role": "Transliteration (Roman/Hinglish <-> Native Indic script)",
        "hf_id": "ai4bharat/IndicXlit",
        "stage": "transliteration",
        "env_toggle": "ENABLE_INDIC_XLIT",
        "notes": "Converts Romanized text like 'aaj mausam' into Devanagari 'आज मौसम' for stronger matching.",
    },
    "indic_bert": {
        "display_name": "IndicBERT",
        "role": "Language understanding (intent / moderation / embeddings)",
        "hf_id": "ai4bharat/IndicBERTv2-MLM-only",
        "stage": "nlu",
        "env_toggle": "ENABLE_INDIC_BERT",
        "notes": "Backbone for fine-tuning multilingual intent classification and moderation beyond TF-IDF.",
    },
    "indic_tts": {
        "display_name": "IndicTTS",
        "role": "Text-to-speech (TTS)",
        "hf_id": "ai4bharat/indic-parler-tts",
        "stage": "tts",
        "env_toggle": "ENABLE_INDIC_TTS",
        "notes": "Local neural TTS alternative when Bhashini TTS API is unavailable.",
    },
}


def resolve_dataset_alias(name: str) -> tuple[str, dict[str, Any] | None]:
    """Resolve short aliases like 'indicvoices' to registry metadata."""
    key = name.strip().lower().replace("-", "").replace("_", "")
    for reg_key, meta in DATASET_REGISTRY.items():
        if key == reg_key or key == meta["hf_id"].lower().replace("/", "").replace("-", "").replace("_", ""):
            return meta["hf_id"], meta
    return name, None
