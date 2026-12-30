# AI for Bharat — Multilingual Voice Agent & Scheme Analyziser

One unified, hackathon-ready **FastAPI + Machine Learning** platform combining two integrated components on a single server (`http://localhost:8000`):

1. **Multilingual Voice Agent (`/demo`)** — Voice-first assistant supporting Bhashini ASR/TTS, local **IndicWhisper**, **Gemini** LLM (with grounded offline fallback), moderation, intent routing, multilingual glossary, hybrid vector RAG, live weather, and warehouse APIs.
2. **Scheme Analyziser (`/schemes`)** — End-to-end **Indian Government Schemes ML Pipeline** trained on **3,397 cleaned schemes** (`updated_data.csv`), providing primary category classification, multi-label category prediction (15 categories), `State` vs `Central` level classification, signal extraction, evaluation charts, and error analysis.

---

## Unified Project Structure

```text
AI_for_Bharat/
├── .env.example                        # Environment config template (Gemini, Bhashini, IndicWhisper, HF)
├── .gitignore                          # Shared Git ignore rules (keeps .env out of Git)
├── requirements.txt                    # Shared Python dependencies for both components
├── README.md                           # Unified project documentation (this file)
├── app/                                # Unified FastAPI backend & Voice Agent UI
│   ├── main.py                         # Serves BOTH /demo (Voice Agent) & /schemes (Scheme Analyziser)
│   ├── config.py                       # Env-driven configuration
│   ├── schemas.py                      # Pydantic request/response schemas
│   ├── static/index.html               # Voice Agent browser UI (/demo)
│   └── services/
│       ├── bhashini.py                 # Language detection, Bhashini ASR/TTS + IndicWhisper fallback
│       ├── indic_whisper.py            # Local AI4Bharat IndicWhisper lazy-loading ASR adapter
│       ├── ai4bharat_models.py         # Registry & status for 6 AI4Bharat models + APIs
│       ├── llm.py                      # Gemini (auto-discovery) / OpenAI / Groq / Ollama / offline fallback
│       ├── glossary.py                 # Unicode-safe multilingual glossary search
│       ├── tools.py                    # Weather (Open-Meteo live + fallback) & Warehouse APIs
│       ├── orchestrator.py             # End-to-end pipeline + SSE streaming + artifact hot-reload
│       └── scheme_analyzer.py          # Adapter loading scheme_analyziser models into main backend
├── ml/                                 # Voice Agent ML pipeline (moderation, intent, hybrid RAG)
│   ├── registry.py                     # 5 Indic speech datasets & 6 AI4Bharat models registry
│   ├── data_loader.py                  # Streaming HF loader + local seed fallback
│   ├── moderation.py                   # Safety classifier + deterministic rule guard
│   ├── intent_router.py                # Multilingual intent router + heuristic fallback
│   ├── retriever.py                    # Hybrid TF-IDF + SVD vector index
│   └── train.py                        # Trains all Voice Agent artifacts
├── data/                               # Voice Agent seed datasets & glossary
├── artifacts/                          # Trained Voice Agent .joblib models & metrics.json
├── scheme_analyziser/                  # End-to-end Indian Govt Schemes ML Pipeline (3,397 schemes)
│   ├── config.py                       # Paths, random seed, 15 canonical categories
│   ├── start_ui.bat                    # Optional standalone Windows launcher (:8050)
│   ├── data/
│   │   ├── raw/updated_data.csv        # Original 3,400-row dataset
│   │   └── processed/                  # cleaned_schemes.csv, train.csv (80%), test.csv (20%)
│   ├── src/
│   │   ├── data_cleaning.py            # Audit, dedup, BOM/HTML/URL cleaning, category parser
│   │   ├── feature_engineering.py      # Weighted text + numeric/domain signal features
│   │   ├── split_data.py               # Leak-free stratified 80/20 split
│   │   ├── train.py                    # 5-model CV, GridSearchCV, Multi-Label & Level models
│   │   ├── evaluate.py                 # Metrics, top keywords, error analysis & 4 SVG charts
│   │   ├── predict.py                  # CLI prediction tool for new schemes
│   │   └── run_pipeline.py             # Master runner for Steps 1–7
│   ├── models/                         # Pre-trained .joblib pipelines & model_metadata.json
│   ├── reports/                        # Audit, metrics, error_analysis.csv & 4 SVG figures
│   ├── app/                            # Standalone SchemeSense FastAPI & dashboard static assets
│   └── tests/test_pipeline.py          # 5 automated verification tests
└── tests/test_pipeline.py              # 9 Voice Agent integration & regression tests
```

---

## Quickstart (Both Components on One Server)

```bash
# 1. Install shared dependencies
pip install -r requirements.txt

# 2. Configure API keys (optional — works offline out of the box)
copy .env.example .env

# 3. Start the unified FastAPI backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open in Chrome / Edge:
- **Voice Agent UI:** `http://localhost:8000/demo`
- **Scheme Analyziser UI:** `http://localhost:8000/schemes`
- **Unified API Docs (Swagger):** `http://localhost:8000/docs`
- **Health & Loaded Models:** `http://localhost:8000/health`
- **AI4Bharat / Datasets Registry:** `http://localhost:8000/api/v1/registry`

---

## Component 1: Multilingual Voice Agent

### Architecture Mapping
| Diagram Block | Implementation | Mode |
| --- | --- | --- |
| **Language Detection + ASR** | `app/services/bhashini.py`, `app/services/indic_whisper.py` | Bhashini live → local IndicWhisper → fallback |
| **Moderation** | `ml/moderation.py` → `artifacts/moderation_model.joblib` | Trained classifier + hard safety rule guard |
| **Intent Router** | `ml/intent_router.py` → `artifacts/intent_router.joblib` | Trained multilingual router + heuristic backup |
| **Glossary Search** | `app/services/glossary.py` + `data/glossary.json` | Unicode-safe Indic exact, alias & fuzzy lookup |
| **Vector Search + DB** | `ml/retriever.py` → `artifacts/vector_index.joblib` | Hybrid TF-IDF + SVD dense vector index |
| **External APIs** | `app/services/tools.py` | Live Open-Meteo weather + warehouse inventory |
| **Agentic LLM** | `app/services/llm.py` | Gemini (auto model discovery) / OpenAI / Groq / Ollama / offline |
| **Streaming + TTS** | `POST /api/v1/query/stream` + Bhashini/Browser TTS | SSE stage streaming + spoken output |

### APIs & Optional AI4Bharat Models
| API / Model | Purpose | Env Variable(s) |
| --- | --- | --- |
| **BHASHINI** | Live speech (ASR), language detection, TTS | `BHASHINI_USER_ID`, `BHASHINI_API_KEY`, `BHASHINI_PIPELINE_ID` |
| **Gemini** | Natural multilingual answers & reasoning | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL` |
| **IndicWhisper** | Local ASR without Bhashini key (`pip install transformers accelerate`) | `ENABLE_INDIC_WHISPER=true`, `INDIC_WHISPER_MODEL=ai4bharat/whisper-medium-hi` |
| **Hugging Face** | Streaming Indic speech datasets (`indicvoices`, `kathbath`, `shrutilipi`, `ulca`, `mucs`) | `HF_TOKEN` |

### Voice Agent Training Commands
```bash
# Train using curated multilingual seed data (offline)
python -m ml.train

# List registered AI4Bharat/Indic datasets & models
python -m ml.train --list-registry

# Augment with a registered Indic dataset (pick one per run)
python -m ml.train --hf-dataset kathbath --hf-config hindi --hf-max-samples 500
```

---

## Component 2: Scheme Analyziser (3,397 Indian Govt Schemes)

Built on `updated_data.csv` (3,400 raw rows → **3,397 clean unique schemes** after deduplication, BOM/HTML/URL stripping, and comma-safe parsing of all **15 canonical categories**).

### Key Results
**1. Data Cleaning Impact**
| Check | Before | After |
| --- | ---: | ---: |
| Rows | 3,400 | **3,397** (3 duplicates removed) |
| Hidden BOM chars (`\ufeff`) | 5,045 | **0** |
| HTML tags | 12 | **0** |
| URLs in text | 729 | **0** |
| Unparsed category tokens | — | **0** (all 15 canonical categories parsed cleanly) |

**2. Primary Category Classification (14 stratified classes, 80/20 split)**
| Model | CV Accuracy | CV Macro-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **LinearSVC (Uncalibrated)** | **0.7967** | **0.6375** | **0.8041** | 0.6350 | **0.7983** |
| Tuned LinearSVC (Calibrated) | 0.7959 | 0.6034 | 0.7997 | 0.6054 | 0.7840 |
| LogisticRegression | 0.7687 | 0.6209 | 0.7894 | **0.6485** | 0.7909 |
| RandomForestClassifier | 0.7606 | 0.5037 | 0.7776 | 0.5224 | 0.7534 |
| MultinomialNB | 0.7035 | 0.2996 | 0.7261 | 0.3362 | 0.6682 |
| DummyClassifier (Baseline) | 0.2810 | 0.0313 | 0.2813 | 0.0314 | 0.1235 |

**3. Multi-Label Category Classifier (All 15 categories)**
- Micro-F1: `0.8281` | Samples-F1: `0.8307` | Macro-F1: `0.6757` | Subset Accuracy: `0.6706` | Hamming Loss: `0.0307`

**4. `State` vs `Central` Level Classifier**
- Accuracy: `0.9662` | F1 Score: `0.8969` | ROC-AUC: `0.9935`

### Charts (`scheme_analyziser/reports/figures/`)
![Data Cleaning Summary](scheme_analyziser/reports/figures/cleaning_summary.svg)
![Category Distribution](scheme_analyziser/reports/figures/category_distribution.svg)
![Model Comparison](scheme_analyziser/reports/figures/model_comparison.svg)
![Confusion Matrix](scheme_analyziser/reports/figures/confusion_matrix.svg)

### Scheme Analyziser Commands
```bash
# Run full end-to-end training & evaluation pipeline
cd scheme_analyziser
python -m src.run_pipeline

# CLI prediction for any new scheme
python -m src.predict \
  --name "PM Kisan Samman Nidhi" \
  --details "Direct income support for small and marginal farmers" \
  --benefits "Rs 6000 per year" \
  --tags "Farmers, Agriculture, Income Support" \
  --level Central
```

---

## Unified API Endpoints (`http://localhost:8000`)

### Voice Agent
- `POST /api/v1/query/text` — Full text query pipeline
- `POST /api/v1/query/voice` — Audio base64 pipeline (Bhashini ASR / IndicWhisper → Agent → TTS)
- `POST /api/v1/query/stream` — Server-Sent Events (SSE) real-time stage & token streaming
- `GET /api/v1/glossary?q=MSP` — Direct multilingual glossary lookup
- `GET /api/v1/registry` — Status of Bhashini, Gemini, Indic datasets & AI4Bharat models

### Scheme Analyziser
- `POST /api/v1/schemes/analyze` *(alias: `POST /api/predict`)* — Predict primary category, multi-label categories, level & signals
- `GET /api/v1/schemes/overview` *(alias: `GET /api/overview`)* — Data audit, model comparison, metrics & keywords
- `GET /api/sample-errors?limit=25` — Misclassified test-set samples
- `GET /api/figures/{filename}` — Offline SVG evaluation charts

### Operations
- `GET /health` & `GET /ready` — Service status & loaded model flags (both Voice Agent & Scheme Analyziser)
- `POST /api/v1/admin/reload` — Hot-reload newly trained artifacts for both components without restarting

---

## Run All Tests
```bash
# Voice Agent tests (9 tests)
python -m unittest discover -s tests -v

# Scheme Analyziser tests (5 tests)
cd scheme_analyziser
pytest -v
```
