"""Step 4: Stratified Train / Test Split.

Splits the cleaned dataset into:
- `train.csv` (80%) -> used ONLY for cross-validation, tuning, and model fitting.
- `test.csv` (20%)  -> held-out unseen data for final unbiased evaluation.

Uses stratified sampling on `primary_category` so rare and common categories
keep the exact same proportion in both train and test sets.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    CLEANED_CSV_PATH,
    MIN_SAMPLES_FOR_STRATIFIED_PRIMARY,
    RANDOM_STATE,
    TEST_CSV_PATH,
    TEST_SIZE,
    TRAIN_CSV_PATH,
)


def split_train_test(
    df: pd.DataFrame | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_csv: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Create a stratified 80/20 split for primary category modeling.

    Categories with fewer than MIN_SAMPLES_FOR_STRATIFIED_PRIMARY samples
    (e.g., `Public Safety,Law & Justice` with only 3 primary rows) are excluded
    from the single-label stratified split and reported explicitly, while still
    remaining in `cleaned_schemes.csv` for multi-label classification.
    """
    if df is None:
        df = pd.read_csv(CLEANED_CSV_PATH)

    counts = df["primary_category"].value_counts()
    excluded_rare = sorted(counts[counts < MIN_SAMPLES_FOR_STRATIFIED_PRIMARY].index.tolist())

    eligible_df = df[~df["primary_category"].isin(excluded_rare)].reset_index(drop=True)

    train_df, test_df = train_test_split(
        eligible_df,
        test_size=test_size,
        random_state=random_state,
        stratify=eligible_df["primary_category"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if save_csv:
        TRAIN_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(TRAIN_CSV_PATH, index=False, encoding="utf-8")
        test_df.to_csv(TEST_CSV_PATH, index=False, encoding="utf-8")

    return train_df, test_df, excluded_rare


if __name__ == "__main__":
    train_df, test_df, rare = split_train_test()
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    print(f"Excluded ultra-rare primary classes (kept in cleaned CSV & multi-label): {rare}")
    print(f"Saved: {TRAIN_CSV_PATH} and {TEST_CSV_PATH}")
