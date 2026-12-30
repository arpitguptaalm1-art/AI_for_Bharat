"""Step 1 & 2: Data Audit and Data Cleaning.

Loads the raw CSV, records before-cleaning quality metrics, fixes known issues:
1. Drops 100%-empty column (`Unnamed: 9`).
2. Removes exact duplicate rows (and verifies unique `scheme_name` / `slug`).
3. Cleans invisible Unicode chars (`\\ufeff` BOM, `\\xa0` NBSP), HTML tags, URLs,
   smart quotes, repeated whitespace, and leading/trailing quotes.
4. Treats BOM-only / whitespace-only cells as genuine missing values and fills
   missing text columns with safe empty strings (plus keeps missing-value flags).
5. Normalizes `level` (`State` / `Central`).
6. Parses `schemeCategory` accurately against the 15 canonical categories
   (handling internal commas such as "Agriculture,Rural & Environment").
7. Saves a JSON audit report comparing before vs after cleaning.
"""
from __future__ import annotations

import json
import re
from html import unescape
from typing import Any

import pandas as pd

from config import (
    CANONICAL_CATEGORIES,
    CATEGORY_SEP,
    DATA_QUALITY_REPORT_PATH,
    RAW_CSV_PATH,
    TEXT_COLUMNS,
)

# Precompiled regexes for fast, deterministic text cleaning
INVISIBLE_CHARS_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060]+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")

SMART_QUOTE_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\xa0": " ",
        "\t": " ",
        "\r": " ",
        "\n": " ",
    }
)


def clean_text(value: Any, remove_urls: bool = True) -> str:
    """Clean noisy government scheme text while preserving meaningful words & currency."""
    if value is None or pd.isna(value):
        return ""

    text = str(value)
    text = unescape(text)
    text = text.translate(SMART_QUOTE_MAP)
    text = INVISIBLE_CHARS_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    if remove_urls:
        text = URL_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()

    # Strip accidental wrapping quotes like "\"Scheme Name\""
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    return text


def parse_categories(raw_value: Any) -> tuple[list[str], list[str]]:
    """Parse `schemeCategory` into ordered canonical categories without splitting internal commas.

    Example:
        "Agriculture,Rural & Environment, Social welfare & Empowerment"
        -> (["Agriculture,Rural & Environment", "Social welfare & Empowerment"], [])
    """
    if raw_value is None or pd.isna(raw_value):
        return [], []

    working = clean_text(raw_value, remove_urls=False)
    matched: list[tuple[int, str]] = []

    # Match longest canonical category names first to avoid partial overlaps
    for cat in sorted(CANONICAL_CATEGORIES, key=len, reverse=True):
        idx = working.find(cat)
        if idx != -1:
            matched.append((idx, cat))
            working = working.replace(cat, " " * len(cat))

    matched.sort(key=lambda item: item[0])
    categories = [cat for _, cat in matched]
    leftovers = [tok.strip(" ,;") for tok in working.split(",") if tok.strip(" ,;")]
    return categories, leftovers


def audit_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a concise data quality snapshot for reporting."""
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed")]
    bom_counts = {}
    html_counts = {}
    url_counts = {}
    whitespace_only_counts = {}

    for col in TEXT_COLUMNS:
        if col not in df.columns:
            continue
        series = df[col].dropna().astype(str)
        bom_counts[col] = int(series.str.contains("\ufeff", regex=False).sum())
        html_counts[col] = int(series.str.contains(HTML_TAG_RE).sum())
        url_counts[col] = int(series.str.contains(URL_RE).sum())
        cleaned_empty = series.apply(lambda x: clean_text(x, remove_urls=False) == "")
        whitespace_only_counts[col] = int(cleaned_empty.sum())

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "unnamed_empty_columns": unnamed_cols,
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_scheme_names": int(df.duplicated(subset=["scheme_name"]).sum()),
        "duplicate_slugs": int(df.duplicated(subset=["slug"]).sum()),
        "null_counts": {k: int(v) for k, v in df.isnull().sum().items()},
        "bom_char_rows": bom_counts,
        "html_tag_rows": html_counts,
        "url_rows": url_counts,
        "hidden_empty_after_bom_strip": whitespace_only_counts,
    }


def clean_dataset(raw_path=RAW_CSV_PATH, save_report: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full cleaning pipeline on the raw dataset and return cleaned DataFrame + audit report."""
    raw_df = pd.read_csv(raw_path)
    before_audit = audit_dataframe(raw_df)

    df = raw_df.copy()

    # 1. Drop 100%-empty Unnamed columns
    empty_cols = [c for c in df.columns if c.startswith("Unnamed") and df[c].isna().all()]
    df = df.drop(columns=empty_cols)

    # 2. Drop exact duplicates (and then ensure unique scheme_name + slug)
    rows_before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    exact_dups_removed = rows_before_dedup - len(df)

    # 3. Clean all text columns + record missing flags BEFORE imputation
    for col in TEXT_COLUMNS:
        raw_series = df[col]
        cleaned_series = raw_series.apply(lambda x: clean_text(x, remove_urls=True))
        df[f"is_{col}_missing"] = (raw_series.isna() | (cleaned_series == "")).astype(int)
        df[col] = cleaned_series

    # Check duplicate scheme_names after text normalization
    rows_before_name_dedup = len(df)
    df = df.drop_duplicates(subset=["scheme_name", "slug"], keep="first").reset_index(drop=True)
    name_dups_removed = rows_before_name_dedup - len(df)

    # 4. Normalize `slug` and `level`
    df["slug"] = df["slug"].astype(str).str.strip().str.lower()
    df["level"] = df["level"].astype(str).str.strip().str.title()

    # 5. Clean & normalize `tags` comma spacing
    df["tags"] = df["tags"].apply(
        lambda t: ", ".join(p.strip() for p in t.split(",") if p.strip()) if t else ""
    )

    # 6. Accurately parse `schemeCategory` into canonical categories
    parsed_results = df["schemeCategory"].apply(parse_categories)
    df["category_list_str"] = parsed_results.apply(lambda r: CATEGORY_SEP.join(r[0]))
    df["primary_category"] = parsed_results.apply(lambda r: r[0][0] if r[0] else "Unknown")
    df["num_categories"] = parsed_results.apply(lambda r: len(r[0]))
    unparsed_tokens = sorted({tok for _, leftovers in parsed_results for tok in leftovers})

    # Safety check: drop any row missing a valid primary_category or scheme_name
    rows_before_valid = len(df)
    df = df[(df["scheme_name"] != "") & (df["primary_category"] != "Unknown")].reset_index(drop=True)
    invalid_target_rows_removed = rows_before_valid - len(df)

    after_audit = audit_dataframe(df)
    report = {
        "before_cleaning": before_audit,
        "actions_taken": {
            "dropped_empty_columns": empty_cols,
            "exact_duplicates_removed": int(exact_dups_removed),
            "post_clean_name_slug_duplicates_removed": int(name_dups_removed),
            "invalid_target_rows_removed": int(invalid_target_rows_removed),
            "unparsed_category_tokens": unparsed_tokens,
            "bom_rows_cleaned_total": int(sum(before_audit["bom_char_rows"].values())),
            "html_rows_cleaned_total": int(sum(before_audit["html_tag_rows"].values())),
            "url_rows_cleaned_total": int(sum(before_audit["url_rows"].values())),
        },
        "after_cleaning": after_audit,
        "primary_category_distribution": {
            k: int(v) for k, v in df["primary_category"].value_counts().items()
        },
        "level_distribution": {k: int(v) for k, v in df["level"].value_counts().items()},
        "multi_label_count_distribution": {
            str(k): int(v) for k, v in df["num_categories"].value_counts().sort_index().items()
        },
    }

    if save_report:
        DATA_QUALITY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATA_QUALITY_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return df, report


if __name__ == "__main__":
    cleaned_df, quality_report = clean_dataset()
    print(f"Cleaning complete: {quality_report['before_cleaning']['rows']} -> {len(cleaned_df)} rows")
    print(f"Dropped empty columns: {quality_report['actions_taken']['dropped_empty_columns']}")
    print(f"Duplicates removed: {quality_report['actions_taken']['exact_duplicates_removed']}")
    print(f"Unparsed category tokens: {quality_report['actions_taken']['unparsed_category_tokens']}")
    print(f"Report saved to: {DATA_QUALITY_REPORT_PATH}")
