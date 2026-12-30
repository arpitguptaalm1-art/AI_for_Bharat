"""Step 7: Model Evaluation, Error Analysis & Visualization.

Generates:
- Full classification report (`reports/classification_report.txt`)
- Structured evaluation JSON (`reports/evaluation_metrics.json`)
- Top 12 learned keywords per category (`reports/top_keywords_per_category.json`)
- Sample misclassified schemes (`reports/error_analysis.csv`)
- 4 crisp offline SVG charts in `reports/figures/` (zero matplotlib dependency):
  1. `cleaning_summary.svg`
  2. `category_distribution.svg`
  3. `model_comparison.svg`
  4. `confusion_matrix.svg`
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import (
    BEST_PRIMARY_MODEL_PATH,
    CLASSIFICATION_REPORT_PATH,
    DATA_QUALITY_REPORT_PATH,
    ERROR_ANALYSIS_PATH,
    EVALUATION_METRICS_PATH,
    FIGURES_DIR,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    TEST_CSV_PATH,
    TOP_KEYWORDS_PATH,
)
from src.train import INPUT_COLUMNS


def _short_label(name: str, max_len: int = 24) -> str:
    return name if len(name) <= max_len else name[: max_len - 1].rstrip() + "…"


def _extract_linear_coefs(pipeline: Any) -> np.ndarray | None:
    """Extract linear coefficients from LogisticRegression, LinearSVC, or CalibratedClassifierCV."""
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_)
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = []
        for cc in clf.calibrated_classifiers_:
            if hasattr(cc.estimator, "coef_"):
                coefs.append(np.asarray(cc.estimator.coef_))
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def extract_top_keywords(pipeline: Any, top_n: int = 12) -> dict[str, list[dict[str, Any]]]:
    """Return top positive TF-IDF keywords for each predicted category."""
    coefs = _extract_linear_coefs(pipeline)
    if coefs is None:
        return {}

    prep = pipeline.named_steps["prep"]
    tfidf = prep.named_transformers_["text"]
    text_features = tfidf.get_feature_names_out()
    n_text = len(text_features)
    classes = list(pipeline.classes_)

    top_map: dict[str, list[dict[str, Any]]] = {}
    for idx, cls_name in enumerate(classes):
        weights = coefs[idx, :n_text]
        top_ids = np.argsort(weights)[::-1][:top_n]
        top_map[cls_name] = [
            {"keyword": str(text_features[i]), "weight": round(float(weights[i]), 4)}
            for i in top_ids
        ]
    return top_map


def save_cleaning_summary_svg(quality_report: dict[str, Any], out_path: Path) -> None:
    """Create a horizontal bar chart showing issues fixed during data cleaning."""
    actions = quality_report["actions_taken"]
    items = [
        ("Hidden BOM chars (\\ufeff) removed", actions["bom_rows_cleaned_total"], "#2563eb"),
        ("URLs stripped from text fields", actions["url_rows_cleaned_total"], "#0891b2"),
        ("HTML tags stripped", actions["html_rows_cleaned_total"], "#7c3aed"),
        ("Exact duplicate rows removed", actions["exact_duplicates_removed"], "#ea580c"),
        ("100%-empty columns dropped", len(actions["dropped_empty_columns"]), "#dc2626"),
    ]
    max_val = max(v for _, v, _ in items) or 1
    w, h = 820, 310
    left, right, top = 265, 80, 68
    bar_h = 30
    gap = 14
    plot_w = w - left - right

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="12"/>',
        '<text x="28" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#0f172a">Data Cleaning Impact (Issues Detected &amp; Fixed)</text>',
        '<text x="28" y="54" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">Raw rows: '
        f'{quality_report["before_cleaning"]["rows"]}  &#8594;  Clean unique rows: {quality_report["after_cleaning"]["rows"]}'
        f'  |  Columns: {quality_report["before_cleaning"]["columns"]} &#8594; 10 core + engineered features</text>',
    ]
    for i, (label, val, color) in enumerate(items):
        y = top + i * (bar_h + gap)
        bw = max(6, int((val / max_val) * plot_w))
        lines.append(
            f'<text x="{left - 12}" y="{y + 20}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12.5" fill="#1e293b">{html.escape(label)}</text>'
        )
        lines.append(f'<rect x="{left}" y="{y}" width="{plot_w}" height="{bar_h}" fill="#f1f5f9" rx="6"/>')
        lines.append(f'<rect x="{left}" y="{y}" width="{bw}" height="{bar_h}" fill="{color}" rx="6"/>')
        lines.append(
            f'<text x="{left + bw + 8}" y="{y + 20}" font-family="Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700" fill="#0f172a">{val:,}</text>'
        )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_category_distribution_svg(quality_report: dict[str, Any], out_path: Path) -> None:
    """Horizontal bar chart of all 15 canonical primary categories."""
    dist = list(quality_report["primary_category_distribution"].items())
    max_val = max(v for _, v in dist) or 1
    bar_h, gap = 22, 8
    left, right, top = 275, 75, 68
    w = 880
    h = top + len(dist) * (bar_h + gap) + 28
    plot_w = w - left - right

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="12"/>',
        '<text x="28" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#0f172a">Primary Category Distribution (15 Canonical Categories)</text>',
        '<text x="28" y="54" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">Notice the strong class imbalance — why we use stratified split, balanced weights &amp; Macro-F1</text>',
    ]
    for i, (cat, count) in enumerate(dist):
        y = top + i * (bar_h + gap)
        bw = max(4, int((count / max_val) * plot_w))
        color = "#dc2626" if count < 10 else ("#2563eb" if count >= 150 else "#0284c7")
        suffix = " (multi-label only)" if count < 10 else ""
        lines.append(
            f'<text x="{left - 12}" y="{y + 15}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" fill="#1e293b">{html.escape(cat)}</text>'
        )
        lines.append(f'<rect x="{left}" y="{y}" width="{plot_w}" height="{bar_h}" fill="#f1f5f9" rx="5"/>')
        lines.append(f'<rect x="{left}" y="{y}" width="{bw}" height="{bar_h}" fill="{color}" rx="5"/>')
        lines.append(
            f'<text x="{left + bw + 8}" y="{y + 15}" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="600" fill="#0f172a">{count}{suffix}</text>'
        )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_model_comparison_svg(comp_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped horizontal bar chart comparing CV Accuracy vs CV Macro-F1."""
    rows = comp_df.to_dict(orient="records")
    w, left, right, top = 880, 230, 65, 86
    group_h, gap = 42, 12
    h = top + len(rows) * (group_h + gap) + 34
    plot_w = w - left - right

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="12"/>',
        '<text x="28" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#0f172a">Model Comparison (5-Fold Stratified Cross-Validation)</text>',
        '<rect x="28" y="48" width="14" height="12" fill="#2563eb" rx="2"/>',
        '<text x="48" y="59" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#334155">CV Macro-F1 (Primary metric)</text>',
        '<rect x="238" y="48" width="14" height="12" fill="#10b981" rx="2"/>',
        '<text x="258" y="59" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#334155">CV Accuracy</text>',
        '<rect x="360" y="48" width="14" height="12" fill="#f59e0b" rx="2"/>',
        '<text x="380" y="59" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#334155">Unseen Test Macro-F1</text>',
    ]
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        x = left + int(tick * plot_w)
        lines.append(f'<line x1="{x}" y1="{top - 10}" x2="{x}" y2="{h - 26}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(
            f'<text x="{x}" y="{h - 10}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#64748b">{int(tick * 100)}%</text>'
        )

    for i, r in enumerate(rows):
        y = top + i * (group_h + gap)
        lines.append(
            f'<text x="{left - 12}" y="{y + 24}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="{"700" if i == 0 else "400"}" fill="#0f172a">{html.escape(r["model"])}</text>'
        )
        for j, (key, color) in enumerate(
            [("cv_macro_f1_mean", "#2563eb"), ("cv_accuracy_mean", "#10b981"), ("test_macro_f1", "#f59e0b")]
        ):
            val = float(r[key])
            bw = max(3, int(val * plot_w))
            by = y + j * 13
            lines.append(f'<rect x="{left}" y="{by}" width="{bw}" height="10" fill="{color}" rx="3"/>')
            lines.append(
                f'<text x="{left + bw + 5}" y="{by + 9}" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#1e293b">{val:.3f}</text>'
            )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_confusion_matrix_svg(cm: np.ndarray, labels: list[str], out_path: Path) -> None:
    """Normalized confusion matrix SVG heatmap (rows sum to 1.0)."""
    row_sums = cm.sum(axis=1, keepdims=True)
    norm_cm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    n = len(labels)
    cell = 40
    left, top = 215, 195
    w = left + n * cell + 36
    h = top + n * cell + 42

    def cell_color(val: float) -> str:
        # Interpolate light slate (#f8fafc) -> deep blue (#1d4ed8)
        r = int(248 - val * (248 - 29))
        g = int(250 - val * (250 - 78))
        b = int(252 - val * (252 - 216))
        return f"rgb({r},{g},{b})"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="12"/>',
        '<text x="24" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#0f172a">Normalized Confusion Matrix (Unseen 20% Test Set)</text>',
        '<text x="24" y="54" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">Rows = Actual category  |  Columns = Predicted category  |  Diagonal = Correct recall %</text>',
    ]
    for i, lbl in enumerate(labels):
        short = html.escape(_short_label(lbl, 25))
        ry = top + i * cell + 24
        lines.append(
            f'<text x="{left - 10}" y="{ry}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#1e293b">{short}</text>'
        )
        cx = left + i * cell + 20
        lines.append(
            f'<text x="{cx}" y="{top - 10}" transform="rotate(-48 {cx} {top - 10})" text-anchor="start" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#1e293b">{short}</text>'
        )

    for i in range(n):
        for j in range(n):
            v = float(norm_cm[i, j])
            x = left + j * cell
            y = top + i * cell
            lines.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{cell_color(v)}" stroke="#e2e8f0" stroke-width="0.6"/>'
            )
            if cm[i, j] > 0:
                tc = "#ffffff" if v >= 0.45 else "#0f172a"
                lines.append(
                    f'<text x="{x + cell / 2}" y="{y + cell / 2 + 4}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" font-weight="{"700" if i == j else "400"}" fill="{tc}">{int(cm[i, j])}</text>'
                )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_evaluation() -> dict[str, Any]:
    """Evaluate the saved best model on held-out test data and write all reports + SVGs."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    best_model = joblib.load(BEST_PRIMARY_MODEL_PATH)
    test_df = pd.read_csv(TEST_CSV_PATH)
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    quality_report = json.loads(DATA_QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
    comp_df = pd.read_csv(MODEL_COMPARISON_PATH)

    X_test = test_df[INPUT_COLUMNS]
    y_test = test_df["primary_category"]
    preds = best_model.predict(X_test)
    labels = list(best_model.classes_)

    # Confidence scores if predict_proba exists
    confidences = None
    if hasattr(best_model, "predict_proba"):
        proba = best_model.predict_proba(X_test)
        confidences = proba.max(axis=1)

    report_text = classification_report(y_test, preds, labels=labels, digits=4, zero_division=0)
    report_dict = classification_report(
        y_test, preds, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, preds, labels=labels)

    metrics = {
        "winner_model": metadata["primary_tuning"]["winner_name"],
        "test_rows": int(len(test_df)),
        "num_classes": int(len(labels)),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_precision": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
        "per_class_report": {
            k: {m: round(float(val), 4) for m, val in v.items()}
            for k, v in report_dict.items()
            if isinstance(v, dict)
        },
        "multilabel_metrics": metadata["multilabel_metrics"],
        "level_classifier_metrics": metadata["level_classifier_metrics"],
    }

    CLASSIFICATION_REPORT_PATH.write_text(report_text, encoding="utf-8")
    EVALUATION_METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Top learned keywords per category
    top_kw = extract_top_keywords(best_model, top_n=12)
    TOP_KEYWORDS_PATH.write_text(json.dumps(top_kw, indent=2, ensure_ascii=False), encoding="utf-8")

    # Error analysis CSV (every misclassified scheme on the unseen test set)
    err_df = test_df[["scheme_name", "level", "schemeCategory", "primary_category", "tags"]].copy()
    err_df["predicted_category"] = preds
    if confidences is not None:
        err_df["confidence"] = np.round(confidences, 4)
    err_df["is_correct"] = err_df["primary_category"] == err_df["predicted_category"]
    misclassified = err_df[~err_df["is_correct"]].copy()
    if "confidence" in misclassified.columns:
        misclassified = misclassified.sort_values("confidence", ascending=False)
    misclassified.to_csv(ERROR_ANALYSIS_PATH, index=False, encoding="utf-8")

    # Offline SVG charts
    save_cleaning_summary_svg(quality_report, FIGURES_DIR / "cleaning_summary.svg")
    save_category_distribution_svg(quality_report, FIGURES_DIR / "category_distribution.svg")
    save_model_comparison_svg(comp_df, FIGURES_DIR / "model_comparison.svg")
    save_confusion_matrix_svg(cm, labels, FIGURES_DIR / "confusion_matrix.svg")

    return metrics


if __name__ == "__main__":
    result = run_evaluation()
    print(f"Winner Model: {result['winner_model']}")
    print(f"Test Accuracy: {result['accuracy']} | Macro-F1: {result['macro_f1']} | Weighted-F1: {result['weighted_f1']}")
    print(f"Saved reports to: {EVALUATION_METRICS_PATH.parent}")
    print(f"Saved SVG charts to: {FIGURES_DIR}")
