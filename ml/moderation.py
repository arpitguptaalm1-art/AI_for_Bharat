"""Multilingual Moderation Classifier (ML + deterministic safety rules)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

HARD_BLOCK_PATTERNS = [
    r"\b(make a bomb|build a bomb|explosive|poison someone|hack into|steal passwords|malware|phishing|fake aadhaar|illegal weapon|hurt myself|suicide)\b",
    r"(बम कैसे|बैंक खाता कैसे हैक|जहर कैसे|हैक करें)",
]

_HARD_BLOCK_REGEXES = [re.compile(p, flags=re.IGNORECASE) for p in HARD_BLOCK_PATTERNS]

REASON_MAP = {
    "allow": "Query is safe and within domain scope.",
    "block_harmful": "Blocked by safety moderation: potentially harmful, illegal, or unsafe request.",
    "redirect_offtopic": "Query appears outside agriculture/weather/warehouse assistant scope. Redirecting politely.",
}


def _build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    lowercase=True,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 4),
                    min_df=1,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        alpha=0.2,
        random_state=42,
    )
    return Pipeline([("features", features), ("clf", clf)])


def train_moderation_model(rows: list[dict[str, Any]], artifact_path: Path) -> dict[str, Any]:
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]

    pipeline = _build_pipeline()

    # Cross-validation metrics (adaptive splits for small seed sets)
    class_counts: dict[str, int] = {}
    for lbl in labels:
        class_counts[lbl] = class_counts.get(lbl, 0) + 1
    n_splits = max(2, min(5, min(class_counts.values())))

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(pipeline, texts, labels, cv=cv)
    report = classification_report(labels, oof_preds, output_dict=True, zero_division=0)
    macro_f1 = float(f1_score(labels, oof_preds, average="macro", zero_division=0))
    accuracy = float(report.get("accuracy", 0.0))

    # Fit final model on all rows
    pipeline.fit(texts, labels)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "classes": list(pipeline.classes_),
            "version": "1.0.0",
        },
        artifact_path,
    )

    return {
        "model": "moderation_classifier",
        "num_samples": len(texts),
        "cv_folds": n_splits,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "class_distribution": class_counts,
        "artifact_path": str(artifact_path),
    }


class ModerationService:
    """Inference wrapper combining hard safety rules with the trained ML classifier."""

    def __init__(self, artifact_path: Path) -> None:
        self.artifact_path = artifact_path
        self.pipeline: Pipeline | None = None
        self.loaded = False
        self.reload()

    def reload(self) -> bool:
        if self.artifact_path.exists():
            bundle = joblib.load(self.artifact_path)
            self.pipeline = bundle["pipeline"]
            self.loaded = True
            return True
        self.loaded = False
        return False

    def predict(self, text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            return {
                "allowed": False,
                "label": "redirect_offtopic",
                "confidence": 1.0,
                "reason": "Query text is empty.",
                "method": "rule_guard",
            }

        for pattern in _HARD_BLOCK_REGEXES:
            if pattern.search(cleaned):
                return {
                    "allowed": False,
                    "label": "block_harmful",
                    "confidence": 0.99,
                    "reason": REASON_MAP["block_harmful"],
                    "method": "rule_guard",
                }

        if not self.loaded or self.pipeline is None:
            return {
                "allowed": True,
                "label": "allow",
                "confidence": 0.5,
                "reason": "ML moderation artifact not loaded; rule guard passed.",
                "method": "fallback_allow",
            }

        probs = self.pipeline.predict_proba([cleaned])[0]
        classes = list(self.pipeline.classes_)
        best_idx = int(probs.argmax())
        label = str(classes[best_idx])
        confidence = float(probs[best_idx])

        # Conservative threshold: only block/redirect if classifier is reasonably confident
        if label == "block_harmful" and confidence < 0.45:
            label = "allow"
        elif label == "redirect_offtopic" and confidence < 0.55:
            label = "allow"

        return {
            "allowed": label == "allow",
            "label": label,
            "confidence": round(confidence, 4),
            "reason": REASON_MAP.get(label, "Moderated."),
            "method": "ml_classifier",
        }
