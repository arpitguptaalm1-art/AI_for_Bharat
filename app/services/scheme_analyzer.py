"""Adapter integrating the trained `scheme_analyziser` ML models into the main Voice Agent backend."""

from __future__ import annotations

import importlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SCHEME_DIR = Path(__file__).resolve().parent.parent.parent / "scheme_analyziser"


class SchemeAnalyzerService:
    """Loads and serves the 3 trained Indian Government Schemes ML models."""

    def __init__(self, scheme_dir: Path = SCHEME_DIR) -> None:
        self.scheme_dir = scheme_dir
        self.models_dir = scheme_dir / "models"
        self.reports_dir = scheme_dir / "reports"
        self.figures_dir = self.reports_dir / "figures"
        self.static_dir = scheme_dir / "app" / "static"

        self.primary_model: Any = None
        self.multilabel_model: Any = None
        self.mlb: Any = None
        self.level_model: Any = None
        self.metadata: dict[str, Any] = {}
        self._clean_text: Any = None
        self._engineer_features: Any = None
        self._input_columns: list[str] = []
        self.loaded = False
        self.load_error: str | None = None
        self.reload()

    def reload(self) -> bool:
        try:
            if not self.scheme_dir.exists():
                self.load_error = f"Directory not found: {self.scheme_dir}"
                self.loaded = False
                return False

            scheme_path = str(self.scheme_dir)
            if scheme_path not in sys.path:
                sys.path.insert(0, scheme_path)

            data_cleaning = importlib.import_module("src.data_cleaning")
            feature_engineering = importlib.import_module("src.feature_engineering")
            train_mod = importlib.import_module("src.train")

            self._clean_text = data_cleaning.clean_text
            self._engineer_features = feature_engineering.engineer_features
            self._input_columns = list(train_mod.INPUT_COLUMNS)

            self.primary_model = joblib.load(self.models_dir / "best_primary_model.joblib")
            self.multilabel_model = joblib.load(self.models_dir / "multilabel_model.joblib")
            self.mlb = joblib.load(self.models_dir / "multilabel_binarizer.joblib")
            self.level_model = joblib.load(self.models_dir / "level_classifier.joblib")
            self.metadata = json.loads((self.models_dir / "model_metadata.json").read_text(encoding="utf-8"))
            self.loaded = True
            self.load_error = None
            return True
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.loaded = False
            logger.warning("Could not load scheme_analyziser models: %s", self.load_error)
            return False

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "primary_classes": len(self.metadata.get("primary_classes", [])),
            "error": self.load_error,
        }

    def analyze(
        self,
        scheme_name: str,
        details: str,
        benefits: str = "",
        eligibility: str = "",
        application: str = "",
        documents: str = "",
        tags: str = "",
        level: str = "State",
    ) -> dict[str, Any]:
        if not self.loaded:
            raise RuntimeError(self.load_error or "scheme_analyziser models are not loaded.")

        level_clean = level.strip().title() if level else "State"
        if level_clean not in {"State", "Central"}:
            level_clean = "State"

        row = pd.DataFrame(
            [
                {
                    "scheme_name": self._clean_text(scheme_name),
                    "details": self._clean_text(details),
                    "benefits": self._clean_text(benefits),
                    "eligibility": self._clean_text(eligibility),
                    "application": self._clean_text(application),
                    "documents": self._clean_text(documents),
                    "tags": self._clean_text(tags),
                    "level": level_clean,
                }
            ]
        )
        feat_df = self._engineer_features(row, save_csv=False)
        X = feat_df[self._input_columns]

        primary_pred = str(self.primary_model.predict(X)[0])
        top_predictions: list[dict[str, Any]] = []
        if hasattr(self.primary_model, "predict_proba"):
            probs = self.primary_model.predict_proba(X)[0]
            top_idx = np.argsort(probs)[::-1][:5]
            top_predictions = [
                {
                    "category": str(self.primary_model.classes_[i]),
                    "probability": round(float(probs[i]), 4),
                }
                for i in top_idx
            ]

        ml_binary = self.multilabel_model.predict(X)
        multi_labels = [str(c) for c in self.mlb.inverse_transform(ml_binary)[0]]
        if primary_pred not in multi_labels:
            multi_labels.insert(0, primary_pred)

        central_prob = float(self.level_model.predict_proba(feat_df["level_text"])[0, 1])
        predicted_level = "Central" if central_prob >= 0.5 else "State"

        first_row = feat_df.iloc[0]
        signals = {
            "has_monetary_amount": bool(first_row["has_monetary_amount"]),
            "has_percentage_benefit": bool(first_row["has_percentage_benefit"]),
            "mentions_online_apply": bool(first_row["mentions_online_apply"]),
            "mentions_scholarship": bool(first_row["mentions_scholarship"]),
            "mentions_pension": bool(first_row["mentions_pension"]),
            "mentions_subsidy_loan": bool(first_row["mentions_subsidy_loan"]),
            "total_word_count": int(first_row["total_word_count"]),
            "tag_count": int(first_row["tag_count"]),
            "application_step_count": int(first_row["application_step_count"]),
        }

        enrichment = self._enrich_scheme_details(
            scheme_name=scheme_name,
            details=details,
            documents=documents,
            benefits=benefits,
            eligibility=eligibility,
            application=application,
            primary_category=primary_pred,
        )

        return {
            "scheme_name": scheme_name.strip(),
            "predicted_primary_category": primary_pred,
            "confidence": top_predictions[0]["probability"] if top_predictions else None,
            "top_predictions": top_predictions,
            "predicted_multilabel_categories": multi_labels,
            "predicted_level": predicted_level,
            "central_probability": round(central_prob, 4),
            "state_probability": round(1.0 - central_prob, 4),
            "signals": signals,
            **enrichment,
        }

    def _load_schemes_df(self) -> pd.DataFrame:
        if hasattr(self, "_schemes_df") and self._schemes_df is not None:
            return self._schemes_df
        csv_path = self.scheme_dir / "data" / "processed" / "cleaned_schemes.csv"
        if not csv_path.exists():
            return pd.DataFrame()
        cols = [
            "scheme_name",
            "slug",
            "details",
            "benefits",
            "eligibility",
            "application",
            "documents",
            "level",
            "primary_category",
            "category_list_str",
            "tags",
        ]
        self._schemes_df = pd.read_csv(csv_path, usecols=lambda c: c in cols).fillna("")
        return self._schemes_df

    def _load_raw_url_map(self) -> dict[str, str]:
        if hasattr(self, "_raw_url_map") and self._raw_url_map is not None:
            return self._raw_url_map
        raw_path = self.scheme_dir / "data" / "raw" / "updated_data.csv"
        url_map: dict[str, str] = {}
        if raw_path.exists():
            try:
                raw_df = pd.read_csv(raw_path, usecols=lambda c: c in {"slug", "application", "details"}).fillna("")
                url_re = re.compile(r"https?://[^\s)\],\"'<>]+")
                for _, r in raw_df.iterrows():
                    slug = str(r.get("slug", "")).strip()
                    if not slug:
                        continue
                    blob = f"{r.get('application', '')} {r.get('details', '')}"
                    matches = url_re.findall(blob)
                    gov_url = next((m for m in matches if ".gov.in" in m or ".nic.in" in m), None)
                    url_map[slug] = gov_url or (matches[0] if matches else "")
            except Exception as exc:
                logger.warning("Could not extract raw URLs: %s", exc)
        self._raw_url_map = url_map
        return url_map

    @staticmethod
    def _split_documents(raw_docs: str) -> list[str]:
        if not raw_docs or not raw_docs.strip():
            return []
        text = raw_docs.strip()
        # Split on newlines, semicolons, bullets, numbered markers ("1.", "2)"), or clean commas
        parts = re.split(r"(?:\r?\n|;|•|●|\s+\d+[\.)]\s+|^\d+[\.)]\s+)", text)
        if len(parts) <= 1 and "," in text:
            parts = text.split(",")
        cleaned: list[str] = []
        seen: set[str] = set()
        for p in parts:
            item = re.sub(r"^(?:[-*•–\d.)\s]+)", "", p).strip(" .:")
            if len(item) < 3 or len(item) > 180:
                continue
            key = item.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(item)
        return cleaned

    @staticmethod
    def _default_documents_for_category(category: str, name: str, details: str) -> list[str]:
        blob = f"{category} {name} {details}".lower()
        docs = [
            "Aadhaar Card (Identity & Address Proof)",
            "Bank Account Passbook / IFSC Details (for DBT)",
            "Passport-size Photograph",
            "Active Mobile Number linked with Aadhaar",
        ]
        if any(w in blob for w in ("scholarship", "student", "education", "school", "college")):
            docs.extend([
                "Previous Year Marksheet / Passing Certificate",
                "Current Institute Bonafide / Admission / Fee Receipt",
                "Income Certificate (issued by competent authority)",
                "Caste / Category Certificate (if applicable)",
                "Domicile / Residence Certificate",
            ])
        elif any(w in blob for w in ("kisan", "farmer", "agri", "crop", "soil", "irrigation")):
            docs.extend([
                "Land Ownership Records (Khatauni / Khasra / Record of Rights)",
                "Ration Card / Family ID",
                "Kisan Credit Card or Crop Sowing Proof (if applicable)",
            ])
        elif any(w in blob for w in ("pension", "senior", "old age", "widow", "retired")):
            docs.extend([
                "Age Proof / Date of Birth Certificate / Voter ID",
                "Income Certificate / BPL Card (if applicable)",
                "Domicile / Residence Certificate",
                "Service / Retirement / PF-UAN Record (for employee pensions)",
            ])
        elif any(w in blob for w in ("health", "hospital", "medical", "insurance", "ayushman")):
            docs.extend([
                "Ration Card / BPL / SECC Family Card",
                "Medical / Disability / Prescription Certificate (if applicable)",
            ])
        elif any(w in blob for w in ("housing", "awas", "house", "home")):
            docs.extend([
                "Income Certificate",
                "Affidavit / Proof of No Pucca House",
                "Land / Property Document (if applicable)",
            ])
        elif any(w in blob for w in ("women", "girl", "child", "beti", "maternity")):
            docs.extend([
                "Birth Certificate (of child/applicant)",
                "Income Certificate / Ration Card",
                "Residence / Domicile Certificate",
            ])
        else:
            docs.extend([
                "Income Certificate (if applicable)",
                "Residence / Domicile Certificate",
                "Caste / Category Certificate (if applicable)",
            ])
        return docs

    def _enrich_scheme_details(
        self,
        scheme_name: str,
        details: str,
        documents: str,
        benefits: str,
        eligibility: str,
        application: str,
        primary_category: str,
    ) -> dict[str, Any]:
        df = self._load_schemes_df()
        matched_row = None
        name_l = scheme_name.strip().lower()
        if not df.empty and name_l:
            exact = df[df["scheme_name"].str.strip().str.lower() == name_l]
            if not exact.empty:
                matched_row = exact.iloc[0]
            else:
                contains = df[df["scheme_name"].str.lower().str.contains(name_l, na=False, regex=False)]
                if not contains.empty:
                    matched_row = contains.iloc[0]

        raw_docs_source = documents.strip()
        if not raw_docs_source and matched_row is not None:
            raw_docs_source = str(matched_row.get("documents", "")).strip()

        docs_list = self._split_documents(raw_docs_source)
        docs_source = "dataset" if docs_list else "recommended"
        if not docs_list:
            docs_list = self._default_documents_for_category(primary_category, scheme_name, details)

        # Build official website redirect URL
        official_url = ""
        matched_name = None
        if matched_row is not None:
            matched_name = str(matched_row.get("scheme_name", ""))
            slug = str(matched_row.get("slug", "")).strip()
            url_map = self._load_raw_url_map()
            if slug and url_map.get(slug):
                official_url = url_map[slug]
            elif slug:
                official_url = f"https://www.myscheme.gov.in/schemes/{slug}"

        if not official_url:
            official_url = f"https://www.myscheme.gov.in/search?q={quote_plus(scheme_name.strip())}"

        return {
            "official_url": official_url,
            "matched_scheme_name": matched_name,
            "documents_needed": docs_list,
            "documents_source": docs_source,
            "benefits_summary": (benefits.strip() or (str(matched_row.get("benefits", "")).strip() if matched_row is not None else ""))[:500],
            "eligibility_summary": (eligibility.strip() or (str(matched_row.get("eligibility", "")).strip() if matched_row is not None else ""))[:500],
            "application_summary": (application.strip() or (str(matched_row.get("application", "")).strip() if matched_row is not None else ""))[:600],
        }

    def get_overview(self) -> dict[str, Any]:
        quality = json.loads((self.reports_dir / "data_quality_report.json").read_text(encoding="utf-8"))
        evaluation = json.loads((self.reports_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
        metadata = json.loads((self.models_dir / "model_metadata.json").read_text(encoding="utf-8"))
        keywords = json.loads((self.reports_dir / "top_keywords_per_category.json").read_text(encoding="utf-8"))
        comparison = pd.read_csv(self.reports_dir / "model_comparison.csv").to_dict(orient="records")
        return {
            "quality_report": quality,
            "evaluation_metrics": evaluation,
            "model_metadata": metadata,
            "model_comparison": comparison,
            "top_keywords": keywords,
        }

    def get_sample_errors(self, limit: int = 25) -> dict[str, Any]:
        df = pd.read_csv(self.reports_dir / "error_analysis.csv").fillna("")
        capped = max(1, min(limit, 100))
        return {"total_errors": int(len(df)), "rows": df.head(capped).to_dict(orient="records")}

    def search_schemes(
        self,
        query: str = "",
        category: str = "",
        level: str = "",
        limit: int = 12,
    ) -> dict[str, Any]:
        """Search the 3,397 cleaned Indian Government Schemes dataset."""
        df = self._load_schemes_df()
        if df.empty:
            return {"total": 0, "returned": 0, "items": []}
        url_map = self._load_raw_url_map()
        if category.strip():
            cat_l = category.strip().lower()
            mask = (
                df["primary_category"].str.lower().str.contains(cat_l, na=False, regex=False)
                | df["category_list_str"].str.lower().str.contains(cat_l, na=False, regex=False)
            )
            df = df[mask]
        if level.strip() and level.strip().title() in {"State", "Central"}:
            df = df[df["level"].str.strip().str.title() == level.strip().title()]
        if query.strip():
            tokens = [t for t in query.strip().lower().split() if len(t) >= 2]
            if tokens:
                haystack = (
                    df["scheme_name"].astype(str)
                    + " "
                    + df["details"].astype(str)
                    + " "
                    + df["benefits"].astype(str)
                    + " "
                    + df["tags"].astype(str)
                    + " "
                    + df["primary_category"].astype(str)
                ).str.lower()
                score = sum(haystack.str.contains(tok, na=False, regex=False).astype(int) for tok in tokens)
                df = df.assign(_score=score)
                df = df[df["_score"] > 0].sort_values(by="_score", ascending=False).drop(columns=["_score"])

        total = int(len(df))
        capped = max(1, min(limit, 50))
        items = []
        for _, row in df.head(capped).iterrows():
            name = str(row.get("scheme_name", "")).strip()
            slug = str(row.get("slug", "")).strip()
            official_url = ""
            if slug and url_map.get(slug):
                official_url = url_map[slug]
            elif slug:
                official_url = f"https://www.myscheme.gov.in/schemes/{slug}"
            else:
                official_url = f"https://www.myscheme.gov.in/search?q={quote_plus(name)}"

            items.append(
                {
                    "scheme_name": name,
                    "details": str(row.get("details", ""))[:260],
                    "benefits": str(row.get("benefits", ""))[:220],
                    "eligibility": str(row.get("eligibility", ""))[:220],
                    "application": str(row.get("application", ""))[:220],
                    "documents": str(row.get("documents", ""))[:220],
                    "level": str(row.get("level", "")),
                    "primary_category": str(row.get("primary_category", "")),
                    "categories": [
                        c.strip() for c in str(row.get("category_list_str", "")).split("|") if c.strip()
                    ],
                    "tags": str(row.get("tags", "")),
                    "official_url": official_url,
                }
            )
        return {"total": total, "returned": len(items), "items": items}
