"""Step 8: Inference / Prediction CLI.

Loads the saved trained pipelines from `models/` and predicts:
1. Primary category + Top-3 probabilities
2. Multi-label categories (all applicable canonical categories)
3. Predicted level (`State` vs `Central`)

Usage:
    python -m src.predict --name "PM Kisan Samman Nidhi" --details "Income support of Rs 6000 per year for small farmers" --benefits "Rs 6000 per year" --level Central
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import (
    BEST_PRIMARY_MODEL_PATH,
    LEVEL_MODEL_PATH,
    MULTILABEL_BINARIZER_PATH,
    MULTILABEL_MODEL_PATH,
)
from src.data_cleaning import clean_text
from src.feature_engineering import engineer_features
from src.train import INPUT_COLUMNS


def predict_scheme(
    scheme_name: str,
    details: str,
    benefits: str = "",
    eligibility: str = "",
    application: str = "",
    documents: str = "",
    tags: str = "",
    level: str = "State",
) -> dict[str, Any]:
    """Run saved ML pipelines on a single new government scheme input."""
    row = pd.DataFrame(
        [
            {
                "scheme_name": clean_text(scheme_name),
                "details": clean_text(details),
                "benefits": clean_text(benefits),
                "eligibility": clean_text(eligibility),
                "application": clean_text(application),
                "documents": clean_text(documents),
                "tags": clean_text(tags),
                "level": level.strip().title() if level else "State",
            }
        ]
    )
    feat_df = engineer_features(row, save_csv=False)
    X = feat_df[INPUT_COLUMNS]

    primary_model = joblib.load(BEST_PRIMARY_MODEL_PATH)
    ml_model = joblib.load(MULTILABEL_MODEL_PATH)
    mlb = joblib.load(MULTILABEL_BINARIZER_PATH)
    level_model = joblib.load(LEVEL_MODEL_PATH)

    primary_pred = str(primary_model.predict(X)[0])
    top3 = []
    if hasattr(primary_model, "predict_proba"):
        probs = primary_model.predict_proba(X)[0]
        top_idx = np.argsort(probs)[::-1][:3]
        top3 = [
            {"category": str(primary_model.classes_[i]), "probability": round(float(probs[i]), 4)}
            for i in top_idx
        ]

    ml_binary = ml_model.predict(X)
    multi_labels = [str(c) for c in mlb.inverse_transform(ml_binary)[0]]
    if primary_pred not in multi_labels:
        multi_labels.insert(0, primary_pred)

    level_prob_central = float(level_model.predict_proba(feat_df["level_text"])[0, 1])
    predicted_level = "Central" if level_prob_central >= 0.5 else "State"

    return {
        "predicted_primary_category": primary_pred,
        "top_3_primary_predictions": top3,
        "predicted_multilabel_categories": multi_labels,
        "predicted_level": predicted_level,
        "central_probability": round(level_prob_central, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict category for a government scheme.")
    parser.add_argument("--name", required=True, help="Scheme name")
    parser.add_argument("--details", required=True, help="Scheme description/details")
    parser.add_argument("--benefits", default="", help="Benefits text")
    parser.add_argument("--eligibility", default="", help="Eligibility text")
    parser.add_argument("--application", default="", help="Application process text")
    parser.add_argument("--documents", default="", help="Required documents text")
    parser.add_argument("--tags", default="", help="Comma-separated tags")
    parser.add_argument("--level", default="State", choices=["State", "Central"], help="Scheme level")
    args = parser.parse_args()

    output = predict_scheme(
        scheme_name=args.name,
        details=args.details,
        benefits=args.benefits,
        eligibility=args.eligibility,
        application=args.application,
        documents=args.documents,
        tags=args.tags,
        level=args.level,
    )
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
