"""Master Pipeline Runner.

Runs the full end-to-end ML workflow in exact order:
  1. Data Audit & Cleaning      -> data_cleaning.py
  2. Feature Engineering        -> feature_engineering.py
  3. Stratified Train/Test Split -> split_data.py
  4. Training, CV & Tuning      -> train.py
  5. Evaluation & SVG Charts    -> evaluate.py

Usage:
    python -m src.run_pipeline
"""
from __future__ import annotations

import json

from src.data_cleaning import clean_dataset
from src.evaluate import run_evaluation
from src.feature_engineering import engineer_features
from src.split_data import split_train_test
from src.train import run_training


def main() -> None:
    print("\n=== STEP 1 & 2: Data Audit & Cleaning ===")
    cleaned_df, quality_report = clean_dataset(save_report=True)
    print(f"Raw rows: {quality_report['before_cleaning']['rows']} -> Clean rows: {len(cleaned_df)}")
    print(f"Dropped empty cols: {quality_report['actions_taken']['dropped_empty_columns']}")
    print(f"Exact duplicates removed: {quality_report['actions_taken']['exact_duplicates_removed']}")
    print(f"BOM chars cleaned: {quality_report['actions_taken']['bom_rows_cleaned_total']}")
    print(f"HTML tags cleaned: {quality_report['actions_taken']['html_rows_cleaned_total']}")
    print(f"URLs cleaned: {quality_report['actions_taken']['url_rows_cleaned_total']}")
    print(f"Unparsed category tokens: {quality_report['actions_taken']['unparsed_category_tokens']}")

    print("\n=== STEP 3: Feature Engineering ===")
    featured_df = engineer_features(cleaned_df, save_csv=True)
    print(f"Engineered dataset shape: {featured_df.shape}")

    print("\n=== STEP 4: Stratified Train/Test Split (80/20) ===")
    train_df, test_df, rare_excluded = split_train_test(featured_df, save_csv=True)
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    print(f"Excluded ultra-rare primary classes (kept for multi-label): {rare_excluded}")

    print("\n=== STEP 5 & 6: Model Comparison, 5-Fold CV & Hyperparameter Tuning ===")
    meta = run_training()
    print(f"Winner: {meta['primary_tuning']['winner_name']}")
    print(f"Best Grid CV Macro-F1: {meta['primary_tuning']['winner_grid_cv_macro_f1']}")
    print(f"Multi-Label Metrics: {json.dumps(meta['multilabel_metrics'])}")
    print(f"Level Classifier Metrics: {json.dumps(meta['level_classifier_metrics'])}")

    print("\n=== STEP 7: Evaluation, Error Analysis & SVG Charts ===")
    eval_metrics = run_evaluation()
    print(f"Unseen Test Accuracy: {eval_metrics['accuracy']}")
    print(f"Unseen Test Macro-F1: {eval_metrics['macro_f1']}")
    print(f"Unseen Test Weighted-F1: {eval_metrics['weighted_f1']}")
    print("\nAll artifacts saved cleanly inside scheme_analyziser/")


if __name__ == "__main__":
    main()
