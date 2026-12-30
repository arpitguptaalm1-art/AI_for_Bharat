"""Central configuration for the Indian Government Schemes ML Pipeline.

All paths, random seeds, split ratios, and canonical category names live here
so every script stays reproducible and easy to maintain.
"""
from pathlib import Path

# Project root & directories
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Input & processed file paths
RAW_CSV_PATH = RAW_DATA_DIR / "updated_data.csv"
CLEANED_CSV_PATH = PROCESSED_DATA_DIR / "cleaned_schemes.csv"
TRAIN_CSV_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_CSV_PATH = PROCESSED_DATA_DIR / "test.csv"

# Model artifact paths
BEST_PRIMARY_MODEL_PATH = MODELS_DIR / "best_primary_model.joblib"
MULTILABEL_MODEL_PATH = MODELS_DIR / "multilabel_model.joblib"
MULTILABEL_BINARIZER_PATH = MODELS_DIR / "multilabel_binarizer.joblib"
LEVEL_MODEL_PATH = MODELS_DIR / "level_classifier.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Report paths
DATA_QUALITY_REPORT_PATH = REPORTS_DIR / "data_quality_report.json"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
EVALUATION_METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
TOP_KEYWORDS_PATH = REPORTS_DIR / "top_keywords_per_category.json"
ERROR_ANALYSIS_PATH = REPORTS_DIR / "error_analysis.csv"

# Reproducibility & splitting
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
MIN_SAMPLES_FOR_STRATIFIED_PRIMARY = 10

# Text columns in the raw dataset
TEXT_COLUMNS = [
    "scheme_name",
    "details",
    "benefits",
    "eligibility",
    "application",
    "documents",
    "tags",
]

# 15 official canonical categories (notice 4 contain internal commas!)
CANONICAL_CATEGORIES = [
    "Social welfare & Empowerment",
    "Education & Learning",
    "Agriculture,Rural & Environment",
    "Business & Entrepreneurship",
    "Health & Wellness",
    "Skills & Employment",
    "Banking,Financial Services and Insurance",
    "Sports & Culture",
    "Women and Child",
    "Housing & Shelter",
    "Science, IT & Communications",
    "Transport & Infrastructure",
    "Travel & Tourism",
    "Utility & Sanitation",
    "Public Safety,Law & Justice",
]

# Category separator used when storing clean multi-label lists inside CSV
CATEGORY_SEP = " | "
