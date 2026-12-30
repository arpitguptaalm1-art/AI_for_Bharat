"""FastAPI Web UI backend for the Indian Government Schemes ML Pipeline.

Preloads all trained joblib pipelines once at startup for instant (<25ms)
predictions and serves the responsive single-page dashboard at `/`.

Run locally:
    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BEST_PRIMARY_MODEL_PATH,
    DATA_QUALITY_REPORT_PATH,
    ERROR_ANALYSIS_PATH,
    EVALUATION_METRICS_PATH,
    FIGURES_DIR,
    LEVEL_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    MULTILABEL_BINARIZER_PATH,
    MULTILABEL_MODEL_PATH,
    TOP_KEYWORDS_PATH,
)
from src.data_cleaning import clean_text
from src.feature_engineering import engineer_features
from src.train import INPUT_COLUMNS

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_FIGURES = {
    "cleaning_summary.svg",
    "category_distribution.svg",
    "model_comparison.svg",
    "confusion_matrix.svg",
}

STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load trained ML models once at server startup."""
    STATE["primary_model"] = joblib.load(BEST_PRIMARY_MODEL_PATH)
    STATE["multilabel_model"] = joblib.load(MULTILABEL_MODEL_PATH)
    STATE["mlb"] = joblib.load(MULTILABEL_BINARIZER_PATH)
    STATE["level_model"] = joblib.load(LEVEL_MODEL_PATH)
    STATE["metadata"] = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    yield
    STATE.clear()


app = FastAPI(
    title="SchemeSense ML — Indian Government Schemes Classifier",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictRequest(BaseModel):
    scheme_name: str = Field(..., min_length=2, description="Scheme title")
    details: str = Field(..., min_length=5, description="Scheme overview/details")
    benefits: str = ""
    eligibility: str = ""
    application: str = ""
    documents: str = ""
    tags: str = ""
    level: str = "State"


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the main single-page dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return server & model readiness status."""
    return {
        "status": "ok",
        "models_loaded": all(
            k in STATE for k in ("primary_model", "multilabel_model", "mlb", "level_model")
        ),
        "primary_classes": len(STATE.get("metadata", {}).get("primary_classes", [])),
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    """Run all 3 preloaded ML pipelines on a user-submitted scheme."""
    level_clean = req.level.strip().title() if req.level else "State"
    if level_clean not in {"State", "Central"}:
        level_clean = "State"

    row = pd.DataFrame(
        [
            {
                "scheme_name": clean_text(req.scheme_name),
                "details": clean_text(req.details),
                "benefits": clean_text(req.benefits),
                "eligibility": clean_text(req.eligibility),
                "application": clean_text(req.application),
                "documents": clean_text(req.documents),
                "tags": clean_text(req.tags),
                "level": level_clean,
            }
        ]
    )
    feat_df = engineer_features(row, save_csv=False)
    X = feat_df[INPUT_COLUMNS]

    primary_model = STATE["primary_model"]
    ml_model = STATE["multilabel_model"]
    mlb = STATE["mlb"]
    level_model = STATE["level_model"]

    primary_pred = str(primary_model.predict(X)[0])
    top_predictions = []
    if hasattr(primary_model, "predict_proba"):
        probs = primary_model.predict_proba(X)[0]
        top_idx = np.argsort(probs)[::-1][:5]
        top_predictions = [
            {"category": str(primary_model.classes_[i]), "probability": round(float(probs[i]), 4)}
            for i in top_idx
        ]

    ml_binary = ml_model.predict(X)
    multi_labels = [str(c) for c in mlb.inverse_transform(ml_binary)[0]]
    if primary_pred not in multi_labels:
        multi_labels.insert(0, primary_pred)

    central_prob = float(level_model.predict_proba(feat_df["level_text"])[0, 1])
    predicted_level = "Central" if central_prob >= 0.5 else "State"

    first_row = feat_df.iloc[0]
    signals = {
        "has_monetary_amount": bool(first_row["has_monetary_amount"]),
        "has_percentage_benefit": bool(first_row["has_percentage_benefit"]),
        "mentions_online_apply": bool(first_row["mentions_online_apply"]),
        "mentions_scholarship": bool(first_row["mentions_scholarship"]),
        "mentions_pension": bool(first_row["mentions_pension"]),
        "mentions_subsidy_loan": bool(first_row["mentions_subsidy_loan"]),
        "total_word_count": int(first_row["total_word_count"]),
        "tag_count": int(first_row["tag_count"]),
        "application_step_count": int(first_row["application_step_count"]),
    }

    return {
        "scheme_name": req.scheme_name.strip(),
        "predicted_primary_category": primary_pred,
        "confidence": top_predictions[0]["probability"] if top_predictions else None,
        "top_predictions": top_predictions,
        "predicted_multilabel_categories": multi_labels,
        "predicted_level": predicted_level,
        "central_probability": round(central_prob, 4),
        "state_probability": round(1.0 - central_prob, 4),
        "signals": signals,
    }


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    """Return data audit, model comparison, evaluation metrics, and top keywords."""
    quality = json.loads(DATA_QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
    evaluation = json.loads(EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    keywords = json.loads(TOP_KEYWORDS_PATH.read_text(encoding="utf-8"))
    comparison = pd.read_csv(MODEL_COMPARISON_PATH).to_dict(orient="records")

    return {
        "quality_report": quality,
        "evaluation_metrics": evaluation,
        "model_metadata": metadata,
        "model_comparison": comparison,
        "top_keywords": keywords,
    }


@app.get("/api/sample-errors")
def get_sample_errors(limit: int = 25) -> dict[str, Any]:
    """Return sample misclassified schemes for transparent error analysis."""
    df = pd.read_csv(ERROR_ANALYSIS_PATH).fillna("")
    capped = max(1, min(limit, 100))
    return {
        "total_errors": int(len(df)),
        "rows": df.head(capped).to_dict(orient="records"),
    }


@app.get("/api/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    """Serve generated offline SVG evaluation charts."""
    if filename not in ALLOWED_FIGURES:
        raise HTTPException(status_code=404, detail="Chart not found")
    path = FIGURES_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chart file missing")
    return FileResponse(path, media_type="image/svg+xml")
