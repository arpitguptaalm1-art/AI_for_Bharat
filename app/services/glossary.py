"""Multilingual domain glossary search service."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def _tokenize(text: str) -> set[str]:
    """Whitespace/punctuation tokenizer that preserves Indic vowel matras (unlike regex \\b\\w+\\b)."""
    return {tok for tok in re.split(r"[\s,.;:!?()\[\]{}\"'/\\|—–-]+", text.lower()) if tok}


class GlossaryService:
    """Fast in-memory glossary lookup supporting exact, alias, and fuzzy matching."""

    def __init__(self, glossary_path: Path) -> None:
        self.glossary_path = glossary_path
        self.entries: list[dict[str, Any]] = []
        self.reload()

    def reload(self) -> int:
        if not self.glossary_path.exists():
            self.entries = []
            return 0
        self.entries = json.loads(self.glossary_path.read_text(encoding="utf-8"))
        return len(self.entries)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        q = query.strip().lower()
        if not q or not self.entries:
            return []

        q_tokens = _tokenize(q)
        hits: list[dict[str, Any]] = []

        for entry in self.entries:
            term = str(entry.get("term", ""))
            aliases = [str(a) for a in entry.get("aliases", [])]
            candidates = [term] + aliases

            best_score = 0.0
            for cand in candidates:
                c_low = cand.lower()
                c_tokens = _tokenize(c_low)
                if c_low == q or (c_tokens and c_tokens.issubset(q_tokens)):
                    best_score = max(best_score, 0.98)
                    continue
                if len(c_low) >= 4 and c_low in q:
                    best_score = max(best_score, 0.90)
                    continue
                if c_tokens and (c_tokens & q_tokens):
                    overlap = len(c_tokens & q_tokens) / max(len(c_tokens), 1)
                    best_score = max(best_score, 0.55 * overlap)
                sim = SequenceMatcher(None, q, c_low).ratio()
                if sim > 0.68:
                    best_score = max(best_score, sim * 0.75)

            if best_score >= 0.65:
                hits.append(
                    {
                        "term": term,
                        "definition": str(entry.get("definition", "")),
                        "language": str(entry.get("language", "en")),
                        "aliases": aliases,
                        "score": round(best_score, 4),
                    }
                )

        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:top_k]
