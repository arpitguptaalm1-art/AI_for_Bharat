"""Dataset loading utilities with Hugging Face + Indic speech dataset registry support."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from ml.registry import DATASET_REGISTRY, resolve_dataset_alias

logger = logging.getLogger(__name__)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_glossary(data_dir: Path) -> list[dict[str, Any]]:
    glossary_path = data_dir / "glossary.json"
    if not glossary_path.exists():
        return []
    return json.loads(glossary_path.read_text(encoding="utf-8"))


def _infer_intent(text: str) -> str:
    t = text.lower()
    has_weather = any(
        w in t
        for w in ("weather", "rain", "temperature", "monsoon", "forecast", "मौसम", "बारिश", "तापमान", "baarish", "mausam")
    )
    has_warehouse = any(
        w in t
        for w in ("warehouse", "storage", "godown", "cold storage", "store", "गोदाम", "कोल्ड स्टोरेज", "भंडारण")
    )
    has_glossary = any(
        w in t
        for w in ("what is msp", "define ", "meaning of", "what does ", "मतलब", "किसे कहते", "क्या है")
    )
    if has_weather and has_warehouse:
        return "multi_tool"
    if has_weather:
        return "weather"
    if has_warehouse:
        return "warehouse"
    if has_glossary:
        return "glossary"
    return "knowledge_qa"


def _extract_text_from_row(row: dict[str, Any], preferred_fields: list[str] | None = None) -> tuple[str, str]:
    """Return (question_or_title, answer_or_transcript) from QA or ASR speech rows."""
    question = (
        row.get("question")
        or row.get("query")
        or row.get("instruction")
        or row.get("prompt")
        or ""
    )
    answer = (
        row.get("answer")
        or row.get("response")
        or row.get("output")
        or row.get("completion")
        or ""
    )
    if not answer:
        candidates = list(preferred_fields or []) + [
            "text",
            "transcript",
            "sentence",
            "normalized",
            "verbatim",
            "utterance",
        ]
        for field in candidates:
            val = row.get(field)
            if isinstance(val, str) and val.strip():
                answer = val
                break
    return str(question).strip(), str(answer).strip()


def load_hf_knowledge_records(
    dataset_name: str,
    config: str | None = None,
    split: str | None = None,
    max_samples: int = 500,
    streaming: bool = True,
    hf_token: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load a Hugging Face QA or Indic speech dataset (supports registry aliases).

    Aliases supported: indicvoices, kathbath, shrutilipi, ulca, mucs.
    Uses streaming=True by default so huge speech datasets don't fill disk.
    """
    from datasets import load_dataset

    resolved_id, meta = resolve_dataset_alias(dataset_name)
    effective_config = config if config is not None else (meta.get("default_config") if meta else None)
    effective_split = split or (meta.get("default_split") if meta else "train")
    preferred_fields = meta.get("text_fields") if meta else None
    token = hf_token or os.getenv("HF_TOKEN") or None

    kwargs: dict[str, Any] = {
        "split": effective_split,
        "streaming": streaming,
    }
    if token:
        kwargs["token"] = token

    if effective_config:
        ds = load_dataset(resolved_id, effective_config, **kwargs)
    else:
        ds = load_dataset(resolved_id, **kwargs)

    kb_records: list[dict[str, Any]] = []
    intent_records: list[dict[str, Any]] = []

    for idx, row in enumerate(ds):
        if idx >= max_samples:
            break
        q_str, a_str = _extract_text_from_row(row, preferred_fields=preferred_fields)
        if not a_str or len(a_str) < 12:
            continue

        title = q_str[:100] if q_str else f"{resolved_id} #{idx}: {a_str[:60]}"
        doc_text = f"Q: {q_str}\nA: {a_str}" if q_str else a_str
        lang = str(row.get("language") or row.get("lang") or effective_config or "en")

        kb_records.append(
            {
                "doc_id": f"hf_{idx:05d}",
                "title": title,
                "text": doc_text[:1500],
                "source": f"hf:{resolved_id}",
                "language": lang,
            }
        )

        intent_text = q_str if q_str else a_str
        if len(intent_text) >= 6:
            intent_records.append(
                {
                    "text": intent_text[:400],
                    "intent": _infer_intent(intent_text),
                    "language": lang,
                }
            )

    logger.info(
        "Loaded %d KB docs and %d intent examples from '%s' (config=%s, split=%s, streaming=%s)",
        len(kb_records),
        len(intent_records),
        resolved_id,
        effective_config,
        effective_split,
        streaming,
    )
    return kb_records, intent_records


def load_training_bundle(
    data_dir: Path,
    hf_dataset: str | None = None,
    hf_config: str | None = None,
    hf_split: str | None = None,
    hf_max_samples: int = 500,
    hf_streaming: bool = True,
) -> dict[str, Any]:
    """Load local seed datasets and optionally augment them with a Hugging Face / Indic dataset."""
    kb_docs = load_jsonl(data_dir / "seed_knowledge.jsonl")
    intent_rows = load_jsonl(data_dir / "seed_intent_data.jsonl")
    moderation_rows = load_jsonl(data_dir / "seed_moderation_data.jsonl")
    glossary = load_glossary(data_dir)

    hf_used = False
    hf_error: str | None = None
    hf_resolved_id: str | None = None
    if hf_dataset:
        resolved_id, _ = resolve_dataset_alias(hf_dataset)
        hf_resolved_id = resolved_id
        try:
            hf_kb, hf_intents = load_hf_knowledge_records(
                dataset_name=hf_dataset,
                config=hf_config,
                split=hf_split,
                max_samples=hf_max_samples,
                streaming=hf_streaming,
            )
            if hf_kb:
                kb_docs.extend(hf_kb)
                intent_rows.extend(hf_intents)
                hf_used = True
            else:
                hf_error = f"Dataset '{resolved_id}' yielded 0 usable text rows."
        except Exception as exc:
            hf_error = str(exc)
            logger.warning(
                "Could not load HF dataset '%s' (%s). Falling back to local seed datasets.",
                resolved_id,
                exc,
            )

    return {
        "knowledge_docs": kb_docs,
        "intent_rows": intent_rows,
        "moderation_rows": moderation_rows,
        "glossary": glossary,
        "hf_dataset": hf_dataset,
        "hf_resolved_id": hf_resolved_id,
        "hf_used": hf_used,
        "hf_error": hf_error,
        "registered_datasets": list(DATASET_REGISTRY.keys()),
    }
