"""Step 5 & 6: Model Training, Cross-Validation & Hyperparameter Tuning.

Trains and compares 5 models for Primary Category Classification inside
leak-free scikit-learn Pipelines:
1. DummyClassifier (baseline)
2. MultinomialNB (classic NLP baseline)
3. LogisticRegression (balanced linear model with probabilities)
4. LinearSVC (strong high-dimensional text classifier)
5. RandomForestClassifier (tree ensemble comparison)

Then tunes the top linear model via GridSearchCV (5-fold Stratified CV on
`train.csv` ONLY), wraps the best `LinearSVC` in `CalibratedClassifierCV` if
chosen so `predict_proba()` is available for inference, and also trains:
- Multi-Label Category Classifier (all 15 canonical categories, 3,397 schemes)
- Bonus Binary Classifier: `State` vs `Central` scheme level
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer, OneHotEncoder
from sklearn.svm import LinearSVC

from config import (
    BEST_PRIMARY_MODEL_PATH,
    CATEGORY_SEP,
    CLEANED_CSV_PATH,
    CV_FOLDS,
    LEVEL_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    MULTILABEL_BINARIZER_PATH,
    MULTILABEL_MODEL_PATH,
    RANDOM_STATE,
    TEST_CSV_PATH,
    TEST_SIZE,
    TRAIN_CSV_PATH,
)

NUMERIC_FEATURES = [
    "name_word_count",
    "details_word_count",
    "benefits_word_count",
    "eligibility_word_count",
    "application_word_count",
    "documents_word_count",
    "tag_count",
    "has_monetary_amount",
    "has_percentage_benefit",
    "application_step_count",
    "mentions_online_apply",
    "mentions_scholarship",
    "mentions_pension",
    "mentions_subsidy_loan",
]

CATEGORICAL_FEATURES = ["level"]
INPUT_COLUMNS = ["combined_text"] + CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_preprocessor(max_features: int = 20000, ngram_range: tuple[int, int] = (1, 2)) -> ColumnTransformer:
    """Create leak-free preprocessor combining TF-IDF text + metadata features."""
    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    sublinear_tf=True,
                    min_df=2,
                    max_df=0.90,
                    max_features=max_features,
                    stop_words="english",
                ),
                "combined_text",
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", MinMaxScaler(), NUMERIC_FEATURES),
        ]
    )


def get_candidate_models() -> dict[str, Any]:
    """Return baseline and candidate classifiers for apples-to-apples comparison."""
    return {
        "DummyClassifier (Baseline)": DummyClassifier(strategy="most_frequent"),
        "MultinomialNB": MultinomialNB(alpha=0.2),
        "LogisticRegression": LogisticRegression(
            C=3.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "LinearSVC": LinearSVC(
            C=0.7,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=3000,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def compare_and_tune_primary_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[Pipeline, pd.DataFrame, dict[str, Any]]:
    """Compare 5 candidate models with 5-fold Stratified CV, then tune top linear models."""
    X_train = train_df[INPUT_COLUMNS]
    y_train = train_df["primary_category"]
    X_test = test_df[INPUT_COLUMNS]
    y_test = test_df["primary_category"]

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted",
    }

    rows = []
    for name, clf in get_candidate_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        t0 = time.perf_counter()
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        fit_and_cv_sec = time.perf_counter() - t0

        # Also fit on full train split to record quick held-out reference
        pipe.fit(X_train, y_train)
        test_preds = pipe.predict(X_test)

        rows.append(
            {
                "model": name,
                "cv_accuracy_mean": round(float(cv_res["test_accuracy"].mean()), 4),
                "cv_accuracy_std": round(float(cv_res["test_accuracy"].std()), 4),
                "cv_macro_f1_mean": round(float(cv_res["test_macro_f1"].mean()), 4),
                "cv_macro_f1_std": round(float(cv_res["test_macro_f1"].std()), 4),
                "cv_weighted_f1_mean": round(float(cv_res["test_weighted_f1"].mean()), 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
                "test_macro_f1": round(float(f1_score(y_test, test_preds, average="macro", zero_division=0)), 4),
                "test_weighted_f1": round(float(f1_score(y_test, test_preds, average="weighted", zero_division=0)), 4),
                "cv_runtime_sec": round(fit_and_cv_sec, 2),
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)

    # Hyperparameter tuning for LinearSVC (typically top performer on TF-IDF text)
    svc_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE, max_iter=3000)),
        ]
    )
    svc_grid = {
        "prep__text__max_features": [15000, 25000],
        "prep__text__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.3, 0.5, 0.8, 1.2],
    }
    svc_search = GridSearchCV(
        svc_pipe,
        param_grid=svc_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    svc_search.fit(X_train, y_train)

    # Hyperparameter tuning for LogisticRegression (strong probability-native competitor)
    lr_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    lr_grid = {
        "prep__text__max_features": [15000, 25000],
        "clf__C": [1.0, 3.0, 5.0, 8.0],
    }
    lr_search = GridSearchCV(
        lr_pipe,
        param_grid=lr_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train, y_train)

    # Select winner strictly by CV Macro-F1 (never peeking at test set!)
    if svc_search.best_score_ >= lr_search.best_score_:
        winner_name = "Tuned LinearSVC (Calibrated)"
        best_params = svc_search.best_params_
        best_cv_macro_f1 = float(svc_search.best_score_)

        # Build calibrated LinearSVC using winning hyperparameters so predict_proba works
        best_prep = build_preprocessor(
            max_features=best_params["prep__text__max_features"],
            ngram_range=best_params["prep__text__ngram_range"],
        )
        base_svc = LinearSVC(
            C=best_params["clf__C"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=3000,
        )
        best_pipeline = Pipeline(
            [
                ("prep", best_prep),
                ("clf", CalibratedClassifierCV(estimator=base_svc, cv=3, method="sigmoid")),
            ]
        )
        best_pipeline.fit(X_train, y_train)
        tuned_cv = cross_validate(best_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    else:
        winner_name = "Tuned LogisticRegression"
        best_params = lr_search.best_params_
        best_cv_macro_f1 = float(lr_search.best_score_)
        best_pipeline = lr_search.best_estimator_
        tuned_cv = cross_validate(best_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    tuned_test_preds = best_pipeline.predict(X_test)
    tuned_row = {
        "model": winner_name,
        "cv_accuracy_mean": round(float(tuned_cv["test_accuracy"].mean()), 4),
        "cv_accuracy_std": round(float(tuned_cv["test_accuracy"].std()), 4),
        "cv_macro_f1_mean": round(float(tuned_cv["test_macro_f1"].mean()), 4),
        "cv_macro_f1_std": round(float(tuned_cv["test_macro_f1"].std()), 4),
        "cv_weighted_f1_mean": round(float(tuned_cv["test_weighted_f1"].mean()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, tuned_test_preds)), 4),
        "test_macro_f1": round(float(f1_score(y_test, tuned_test_preds, average="macro", zero_division=0)), 4),
        "test_weighted_f1": round(float(f1_score(y_test, tuned_test_preds, average="weighted", zero_division=0)), 4),
        "cv_runtime_sec": 0.0,
    }
    comparison_df = pd.concat([pd.DataFrame([tuned_row]), comparison_df], ignore_index=True)

    tuning_summary = {
        "winner_name": winner_name,
        "winner_best_params": {
            k: list(v) if isinstance(v, tuple) else v for k, v in best_params.items()
        },
        "winner_grid_cv_macro_f1": round(best_cv_macro_f1, 4),
        "svc_grid_best_cv_macro_f1": round(float(svc_search.best_score_), 4),
        "lr_grid_best_cv_macro_f1": round(float(lr_search.best_score_), 4),
        "svc_best_params": {
            k: list(v) if isinstance(v, tuple) else v for k, v in svc_search.best_params_.items()
        },
        "lr_best_params": {
            k: list(v) if isinstance(v, tuple) else v for k, v in lr_search.best_params_.items()
        },
    }
    return best_pipeline, comparison_df, tuning_summary


def train_multilabel_model(cleaned_df: pd.DataFrame) -> tuple[Pipeline, MultiLabelBinarizer, dict[str, Any]]:
    """Train a Multi-Label classifier covering ALL 15 canonical categories (3,397 schemes)."""
    category_lists = cleaned_df["category_list_str"].apply(
        lambda s: [c.strip() for c in str(s).split(CATEGORY_SEP) if c.strip()]
    )
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(category_lists)
    X = cleaned_df[INPUT_COLUMNS]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    ml_pipeline = Pipeline(
        [
            ("prep", build_preprocessor(max_features=20000, ngram_range=(1, 2))),
            (
                "clf",
                OneVsRestClassifier(
                    LinearSVC(C=0.6, class_weight="balanced", random_state=RANDOM_STATE, max_iter=3000)
                ),
            ),
        ]
    )
    ml_pipeline.fit(X_train, Y_train)
    Y_pred = ml_pipeline.predict(X_test)

    metrics = {
        "total_rows": int(len(cleaned_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "num_classes": int(len(mlb.classes_)),
        "classes": list(mlb.classes_),
        "micro_f1": round(float(f1_score(Y_test, Y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(Y_test, Y_pred, average="macro", zero_division=0)), 4),
        "samples_f1": round(float(f1_score(Y_test, Y_pred, average="samples", zero_division=0)), 4),
        "subset_accuracy": round(float(accuracy_score(Y_test, Y_pred)), 4),
        "hamming_loss": round(float(hamming_loss(Y_test, Y_pred)), 4),
    }
    return ml_pipeline, mlb, metrics


def train_level_classifier(cleaned_df: pd.DataFrame) -> tuple[Pipeline, dict[str, Any]]:
    """Bonus binary classifier: predict scheme level (`State` vs `Central`)."""
    X = cleaned_df["level_text"].fillna("")
    y = (cleaned_df["level"] == "Central").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    level_pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=15000,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )
    level_pipe.fit(X_train, y_train)
    preds = level_pipe.predict(X_test)
    probs = level_pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "positive_class": "Central",
        "negative_class": "State",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    }
    return level_pipe, metrics


def run_training() -> dict[str, Any]:
    """Train all models, save `.joblib` artifacts, comparison CSV, and metadata JSON."""
    cleaned_df = pd.read_csv(CLEANED_CSV_PATH)
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    test_df = pd.read_csv(TEST_CSV_PATH)

    # 1. Primary multi-class pipeline
    best_model, comparison_df, tuning_summary = compare_and_tune_primary_models(train_df, test_df)

    # 2. Multi-label pipeline (all 15 categories)
    ml_model, mlb, ml_metrics = train_multilabel_model(cleaned_df)

    # 3. Bonus State vs Central binary classifier
    level_model, level_metrics = train_level_classifier(cleaned_df)

    # Save artifacts
    BEST_PRIMARY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, BEST_PRIMARY_MODEL_PATH)
    joblib.dump(ml_model, MULTILABEL_MODEL_PATH)
    joblib.dump(mlb, MULTILABEL_BINARIZER_PATH)
    joblib.dump(level_model, LEVEL_MODEL_PATH)
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False, encoding="utf-8")

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "input_columns": INPUT_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "primary_classes": list(best_model.classes_),
        "primary_train_rows": int(len(train_df)),
        "primary_test_rows": int(len(test_df)),
        "primary_tuning": tuning_summary,
        "multilabel_metrics": ml_metrics,
        "level_classifier_metrics": level_metrics,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = run_training()
    print(f"Winner: {meta['primary_tuning']['winner_name']}")
    print(f"Winner 5-fold CV Macro-F1: {meta['primary_tuning']['winner_grid_cv_macro_f1']}")
    print(f"Multi-Label Micro-F1: {meta['multilabel_metrics']['micro_f1']} | Macro-F1: {meta['multilabel_metrics']['macro_f1']}")
    print(f"Level Classifier ROC-AUC: {meta['level_classifier_metrics']['roc_auc']} | F1: {meta['level_classifier_metrics']['f1']}")
    print(f"Saved model artifacts to: {BEST_PRIMARY_MODEL_PATH.parent}")
