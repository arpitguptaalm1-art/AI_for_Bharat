"""Multilingual Intent Router mapping user queries to agent tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

INTENT_TO_TOOLS: dict[str, list[str]] = {
    "weather": ["weather_api", "vector_rag"],
    "warehouse": ["warehouse_api", "vector_rag"],
    "glossary": ["glossary_search", "vector_rag"],
    "knowledge_qa": ["vector_rag", "glossary_search"],
    "multi_tool": ["weather_api", "warehouse_api", "glossary_search", "vector_rag"],
    "smalltalk": [],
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
        alpha=0.15,
        random_state=42,
    )
    return Pipeline([("features", features), ("clf", clf)])


def train_intent_router(rows: list[dict[str, Any]], artifact_path: Path) -> dict[str, Any]:
    texts = [r["text"] for r in rows]
    labels = [r["intent"] for r in rows]

    class_counts: dict[str, int] = {}
    for lbl in labels:
        class_counts[lbl] = class_counts.get(lbl, 0) + 1
    n_splits = max(2, min(5, min(class_counts.values())))

    pipeline = _build_pipeline()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(pipeline, texts, labels, cv=cv)
    report = classification_report(labels, oof_preds, output_dict=True, zero_division=0)
    macro_f1 = float(f1_score(labels, oof_preds, average="macro", zero_division=0))
    accuracy = float(report.get("accuracy", 0.0))

    pipeline.fit(texts, labels)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "classes": list(pipeline.classes_),
            "intent_to_tools": INTENT_TO_TOOLS,
            "version": "1.0.0",
        },
        artifact_path,
    )

    return {
        "model": "intent_router",
        "num_samples": len(texts),
        "cv_folds": n_splits,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "class_distribution": class_counts,
        "artifact_path": str(artifact_path),
    }


def _heuristic_tools(text: str) -> tuple[str, list[str]]:
    t = text.lower()
    weather_kw = any(w in t for w in ("weather", "rain", "temperature", "forecast", "मौसम", "बारिश", "baarish", "mausam"))
    warehouse_kw = any(w in t for w in ("warehouse", "cold storage", "godown", "storage", "गोदाम", "कोल्ड स्टोरेज"))
    glossary_kw = any(w in t for w in ("what is ", "define ", "meaning", "मतलब", "क्या है"))
    if weather_kw and warehouse_kw:
        return "multi_tool", INTENT_TO_TOOLS["multi_tool"]
    if weather_kw:
        return "weather", INTENT_TO_TOOLS["weather"]
    if warehouse_kw:
        return "warehouse", INTENT_TO_TOOLS["warehouse"]
    if glossary_kw:
        return "glossary", INTENT_TO_TOOLS["glossary"]
    return "knowledge_qa", INTENT_TO_TOOLS["knowledge_qa"]


class IntentRouterService:
    """Inference wrapper for trained intent router with keyword fallback."""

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
        if not self.loaded or self.pipeline is None:
            intent, tools = _heuristic_tools(text)
            return {
                "intent": intent,
                "confidence": 0.5,
                "tools_selected": tools,
                "all_scores": {intent: 0.5},
            }

        probs = self.pipeline.predict_proba([text])[0]
        classes = [str(c) for c in self.pipeline.classes_]
        scores = {c: round(float(p), 4) for c, p in zip(classes, probs)}
        best_idx = int(probs.argmax())
        intent = classes[best_idx]
        confidence = float(probs[best_idx])

        # If the ML model is unsure (low confidence), prefer deterministic heuristic routing
        # so city names alone (e.g. "Lucknow") never falsely trigger weather/warehouse APIs.
        h_intent, h_tools = _heuristic_tools(text)
        if confidence < 0.45:
            intent = h_intent
            tools = list(h_tools)
        else:
            tools = list(INTENT_TO_TOOLS.get(intent, ["vector_rag"]))

        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "tools_selected": tools,
            "all_scores": dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)),
        }
