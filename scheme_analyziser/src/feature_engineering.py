"""Step 3: Feature Engineering.

Creates domain-specific NLP and structured metadata features from the cleaned
schemes DataFrame while strictly avoiding target leakage (never uses
`schemeCategory`, `primary_category`, or `category_list_str` as inputs).
"""
from __future__ import annotations

import re

import pandas as pd

from config import CLEANED_CSV_PATH

RUPEE_RE = re.compile(r"(?:₹|rs\.?|inr)\s*[\d,]+", re.IGNORECASE)
PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
STEP_RE = re.compile(r"\bstep\s*\d+", re.IGNORECASE)
WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def word_count(text: str) -> int:
    """Count alphanumeric words in a text field."""
    if not text:
        return 0
    return len(WORD_RE.findall(text))


def build_combined_text(df: pd.DataFrame) -> pd.Series:
    """Combine high-signal text fields with mild weighting for name and tags.

    Repeating `scheme_name` and `tags` twice tells TF-IDF that titles and tags
    carry stronger category signal than boilerplate application instructions.
    """
    return (
        (df["scheme_name"] + " ") * 2
        + (df["tags"] + " ") * 2
        + df["details"] + " "
        + df["benefits"] + " "
        + df["eligibility"] + " "
        + df["documents"]
    ).str.strip()


def build_level_text(df: pd.DataFrame) -> pd.Series:
    """Build text feature specifically for State vs Central prediction."""
    return (
        df["scheme_name"] + " "
        + df["details"] + " "
        + df["eligibility"] + " "
        + df["application"] + " "
        + df["tags"]
    ).str.strip()


def engineer_features(df: pd.DataFrame, save_csv: bool = True) -> pd.DataFrame:
    """Add NLP combined fields and numeric/boolean metadata features."""
    feat_df = df.copy()

    # 1. Combined weighted text fields for TF-IDF models
    feat_df["combined_text"] = build_combined_text(feat_df)
    feat_df["level_text"] = build_level_text(feat_df)

    # 2. Structural / length features
    feat_df["name_word_count"] = feat_df["scheme_name"].apply(word_count)
    feat_df["details_word_count"] = feat_df["details"].apply(word_count)
    feat_df["benefits_word_count"] = feat_df["benefits"].apply(word_count)
    feat_df["eligibility_word_count"] = feat_df["eligibility"].apply(word_count)
    feat_df["application_word_count"] = feat_df["application"].apply(word_count)
    feat_df["documents_word_count"] = feat_df["documents"].apply(word_count)
    feat_df["total_word_count"] = (
        feat_df["name_word_count"]
        + feat_df["details_word_count"]
        + feat_df["benefits_word_count"]
        + feat_df["eligibility_word_count"]
        + feat_df["application_word_count"]
        + feat_df["documents_word_count"]
    )
    feat_df["tag_count"] = feat_df["tags"].apply(
        lambda t: len([x for x in t.split(",") if x.strip()]) if t else 0
    )

    # 3. Domain signal flags (binary indicators)
    full_benefits = feat_df["benefits"] + " " + feat_df["details"]
    feat_df["has_monetary_amount"] = full_benefits.str.contains(RUPEE_RE).astype(int)
    feat_df["has_percentage_benefit"] = full_benefits.str.contains(PERCENT_RE).astype(int)
    feat_df["application_step_count"] = feat_df["application"].apply(
        lambda t: len(STEP_RE.findall(t)) if t else 0
    )
    feat_df["mentions_online_apply"] = feat_df["application"].str.contains(
        r"\b(?:online|portal|website|sso|login|register|otp|email)\b", case=False, regex=True
    ).astype(int)
    feat_df["mentions_scholarship"] = feat_df["combined_text"].str.contains(
        r"\b(?:scholarship|tuition|stipend|fellowship|pre-matric|post-matric)\b", case=False, regex=True
    ).astype(int)
    feat_df["mentions_pension"] = feat_df["combined_text"].str.contains(
        r"\b(?:pension|old age|widow|senior citizen|retirement)\b", case=False, regex=True
    ).astype(int)
    feat_df["mentions_subsidy_loan"] = feat_df["combined_text"].str.contains(
        r"\b(?:subsidy|loan|credit|margin money|msme|interest)\b", case=False, regex=True
    ).astype(int)

    if save_csv:
        CLEANED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        feat_df.to_csv(CLEANED_CSV_PATH, index=False, encoding="utf-8")

    return feat_df


if __name__ == "__main__":
    from src.data_cleaning import clean_dataset

    cleaned_df, _ = clean_dataset(save_report=True)
    featured_df = engineer_features(cleaned_df, save_csv=True)
    print(f"Feature engineering complete: shape={featured_df.shape}")
    print(f"Saved to: {CLEANED_CSV_PATH}")
