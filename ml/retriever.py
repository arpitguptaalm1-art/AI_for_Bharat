"""Hybrid TF-IDF + SVD Vector Database Index for fast, offline-reliable RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize


def _build_vectorizer() -> FeatureUnion:
    return FeatureUnion(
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
                    ngram_range=(3, 5),
                    min_df=1,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )


def build_vector_index(docs: list[dict[str, Any]], artifact_path: Path) -> dict[str, Any]:
    if not docs:
        raise ValueError("Cannot build vector index with zero documents.")

    corpus = [f"{d.get('title', '')}. {d.get('text', '')}" for d in docs]
    vectorizer = _build_vectorizer()
    sparse_matrix = vectorizer.fit_transform(corpus)

    # Dense semantic projection via TruncatedSVD (LSA)
    n_features = sparse_matrix.shape[1]
    n_docs = sparse_matrix.shape[0]
    n_components = max(2, min(64, n_docs - 1, n_features - 1))

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    dense_matrix = normalize(svd.fit_transform(sparse_matrix))

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "docs": docs,
            "vectorizer": vectorizer,
            "sparse_matrix": sparse_matrix,
            "svd": svd,
            "dense_matrix": dense_matrix,
            "version": "1.0.0",
        },
        artifact_path,
    )

    # Quick self-retrieval check (Recall@1 / Recall@3 using doc titles as queries)
    r1 = 0
    r3 = 0
    for idx, doc in enumerate(docs):
        q = doc.get("title") or doc.get("text", "")[:80]
        qv_sparse = vectorizer.transform([q])
        qv_dense = normalize(svd.transform(qv_sparse))
        s_sparse = cosine_similarity(qv_sparse, sparse_matrix)[0]
        s_dense = cosine_similarity(qv_dense, dense_matrix)[0]
        score = 0.65 * s_sparse + 0.35 * s_dense
        top_idx = np.argsort(score)[::-1][:3]
        if idx == int(top_idx[0]):
            r1 += 1
        if idx in [int(i) for i in top_idx]:
            r3 += 1

    return {
        "model": "hybrid_vector_index",
        "num_docs": len(docs),
        "svd_components": n_components,
        "self_recall_at_1": round(r1 / len(docs), 4),
        "self_recall_at_3": round(r3 / len(docs), 4),
        "artifact_path": str(artifact_path),
    }


class VectorRetriever:
    """Fast local vector search engine backed by joblib artifact."""

    def __init__(self, artifact_path: Path) -> None:
        self.artifact_path = artifact_path
        self.loaded = False
        self.docs: list[dict[str, Any]] = []
        self.vectorizer: FeatureUnion | None = None
        self.sparse_matrix: Any = None
        self.svd: TruncatedSVD | None = None
        self.dense_matrix: np.ndarray | None = None
        self.reload()

    def reload(self) -> bool:
        if not self.artifact_path.exists():
            self.loaded = False
            return False
        bundle = joblib.load(self.artifact_path)
        self.docs = bundle["docs"]
        self.vectorizer = bundle["vectorizer"]
        self.sparse_matrix = bundle["sparse_matrix"]
        self.svd = bundle["svd"]
        self.dense_matrix = bundle["dense_matrix"]
        self.loaded = True
        return True

    def search(self, query: str, top_k: int = 3, min_score: float = 0.22) -> list[dict[str, Any]]:
        if not self.loaded or not self.vectorizer or not self.svd or self.dense_matrix is None:
            return []
        if not query.strip():
            return []

        qv_sparse = self.vectorizer.transform([query])
        qv_dense = normalize(self.svd.transform(qv_sparse))
        s_sparse = cosine_similarity(qv_sparse, self.sparse_matrix)[0]
        s_dense = cosine_similarity(qv_dense, self.dense_matrix)[0]
        scores = 0.65 * s_sparse + 0.35 * s_dense

        ranked = np.argsort(scores)[::-1][:top_k]
        hits: list[dict[str, Any]] = []
        for idx in ranked:
            score = float(scores[int(idx)])
            if score < min_score:
                continue
            doc = self.docs[int(idx)]
            hits.append(
                {
                    "doc_id": str(doc.get("doc_id", f"doc_{idx}")),
                    "title": str(doc.get("title", "Untitled")),
                    "text": str(doc.get("text", "")),
                    "source": str(doc.get("source", "kb")),
                    "language": str(doc.get("language", "en")),
                    "score": round(score, 4),
                }
            )
        return hits
