"""Train all ML components for the AI for Bharat multilingual voice agent.

Usage:
    python -m ml.train
    python -m ml.train --hf-dataset <org/dataset> --hf-max-samples 500
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from ml.data_loader import load_training_bundle
from ml.intent_router import train_intent_router
from ml.moderation import train_moderation_model
from ml.registry import DATASET_REGISTRY, MODEL_REGISTRY
from ml.retriever import build_vector_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run_training(
    data_dir: Path,
    artifacts_dir: Path,
    hf_dataset: str | None = None,
    hf_config: str | None = None,
    hf_split: str | None = None,
    hf_max_samples: int = 500,
    hf_streaming: bool = True,
) -> dict:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Loading datasets from %s (hf_dataset=%s)...", data_dir, hf_dataset or "none")
    bundle = load_training_bundle(
        data_dir=data_dir,
        hf_dataset=hf_dataset,
        hf_config=hf_config,
        hf_split=hf_split,
        hf_max_samples=hf_max_samples,
        hf_streaming=hf_streaming,
    )

    logger.info("Training moderation classifier...")
    mod_metrics = train_moderation_model(
        bundle["moderation_rows"],
        artifacts_dir / "moderation_model.joblib",
    )

    logger.info("Training multilingual intent router...")
    intent_metrics = train_intent_router(
        bundle["intent_rows"],
        artifacts_dir / "intent_router.joblib",
    )

    logger.info("Building hybrid vector DB index...")
    rag_metrics = build_vector_index(
        bundle["knowledge_docs"],
        artifacts_dir / "vector_index.joblib",
    )

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_summary": {
            "knowledge_docs": len(bundle["knowledge_docs"]),
            "intent_rows": len(bundle["intent_rows"]),
            "moderation_rows": len(bundle["moderation_rows"]),
            "glossary_terms": len(bundle["glossary"]),
            "hf_dataset": bundle["hf_dataset"],
            "hf_resolved_id": bundle["hf_resolved_id"],
            "hf_used": bundle["hf_used"],
            "hf_error": bundle["hf_error"],
        },
        "moderation": mod_metrics,
        "intent_router": intent_metrics,
        "vector_index": rag_metrics,
    }

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Saved training metrics to %s", metrics_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI for Bharat ML pipeline")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=None,
        help="HF dataset ID or alias: indicvoices, kathbath, shrutilipi, ulca, mucs",
    )
    parser.add_argument("--hf-config", type=str, default=None, help="Optional HF dataset config (e.g. hindi)")
    parser.add_argument("--hf-split", type=str, default=None, help="HF dataset split (auto per registry if omitted)")
    parser.add_argument("--hf-max-samples", type=int, default=500, help="Max HF rows to ingest")
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help="Disable HF streaming mode (downloads full split to disk)",
    )
    parser.add_argument(
        "--list-registry",
        action="store_true",
        help="List registered AI4Bharat/Indic datasets and models and exit",
    )
    args = parser.parse_args()

    if args.list_registry:
        print(json.dumps({"datasets": DATASET_REGISTRY, "models": MODEL_REGISTRY}, indent=2))
        return

    metrics = run_training(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        hf_max_samples=args.hf_max_samples,
        hf_streaming=not args.no_streaming,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
