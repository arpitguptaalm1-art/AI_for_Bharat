"""Automated pytest checks for the Indian Government Schemes ML Pipeline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    BEST_PRIMARY_MODEL_PATH,
    CLEANED_CSV_PATH,
    DATA_QUALITY_REPORT_PATH,
    LEVEL_MODEL_PATH,
    MULTILABEL_BINARIZER_PATH,
    MULTILABEL_MODEL_PATH,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
)
from src.data_cleaning import clean_text, parse_categories
from src.predict import predict_scheme


def test_clean_text_removes_bom_html_urls_and_extra_spaces() -> None:
    raw = '\ufeff  <p>Apply at https://example.gov.in\xa0now!\u200b</p>  '
    assert clean_text(raw) == "Apply at now!"


def test_parse_categories_preserves_internal_commas() -> None:
    raw = "Agriculture,Rural & Environment, Social welfare & Empowerment, Banking,Financial Services and Insurance"
    cats, leftovers = parse_categories(raw)
    assert leftovers == []
    assert cats == [
        "Agriculture,Rural & Environment",
        "Social welfare & Empowerment",
        "Banking,Financial Services and Insurance",
    ]


def test_cleaned_dataset_integrity() -> None:
    df = pd.read_csv(CLEANED_CSV_PATH)
    assert not any(c.startswith("Unnamed") for c in df.columns)
    assert df.duplicated(subset=["scheme_name", "slug"]).sum() == 0
    assert df["primary_category"].isna().sum() == 0
    assert (df["primary_category"] != "Unknown").all()

    report = json.loads(DATA_QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["actions_taken"]["unparsed_category_tokens"] == []
    assert report["after_cleaning"]["exact_duplicate_rows"] == 0


def test_train_test_split_has_no_overlap() -> None:
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    test_df = pd.read_csv(TEST_CSV_PATH)
    train_ids = set(train_df["slug"])
    test_ids = set(test_df["slug"])
    assert train_ids.isdisjoint(test_ids), "Data leakage detected between train and test splits!"
    ratio = len(test_df) / (len(train_df) + len(test_df))
    assert 0.19 <= ratio <= 0.21


def test_saved_models_load_and_predict() -> None:
    assert BEST_PRIMARY_MODEL_PATH.exists()
    assert MULTILABEL_MODEL_PATH.exists()
    assert MULTILABEL_BINARIZER_PATH.exists()
    assert LEVEL_MODEL_PATH.exists()

    joblib.load(BEST_PRIMARY_MODEL_PATH)
    result = predict_scheme(
        scheme_name="Post Matric Scholarship for SC Students",
        details="Financial assistance and tuition fee reimbursement for Scheduled Caste students studying in college and higher education.",
        benefits="Scholarship stipend of Rs 15,000 per year plus tuition fee.",
        eligibility="Student must belong to SC category and family income below Rs 2,50,000.",
        tags="Scholarship, Education, Students, Financial Assistance",
        level="Central",
    )
    assert result["predicted_primary_category"] == "Education & Learning"
    assert len(result["top_3_primary_predictions"]) == 3
    assert "Education & Learning" in result["predicted_multilabel_categories"]
    assert result["predicted_level"] in {"State", "Central"}
