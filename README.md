# AI for Bharat — Multilingual Voice Agent (ML + FastAPI Backend)

End-to-end, hackathon-ready implementation of the uploaded **AI-powered multilingual voice agent architecture**, designed to work **reliably anytime** (live APIs when keys/internet are available, automatic offline fallback when they aren't).

## Architecture Mapping

| Diagram Block | Implementation | Mode |
| --- | --- | --- |
| **Bhashini Language Detection + ASR** | [`app/services/bhashini.py`](app/services/bhashini.py) | Live Bhashini API or script/Hinglish fallback |
| **Moderation** | [`ml/moderation.py`](ml/moderation.py) → `artifacts/moderation_model.joblib` | Trained TF-IDF (word+char) + LogisticRegression + safety rule guard |
| **Intent Router (Agentic LLM Ingress)** | [`ml/intent_router.py`](ml/intent_router.py) → `artifacts/intent_router.joblib` | Trained multilingual classifier + multi-tool heuristic backup |
| **Glossary Search** | [`app/services/glossary.py`](app/services/glossary.py) + [`data/glossary.json`](data/glossary.json) | Exact, alias, and fuzzy multilingual lookup |
| **Vector Search + Vector DB** | [`ml/retriever.py`](ml/retriever.py) → `artifacts/vector_index.joblib` | Hybrid TF-IDF + SVD dense vector index |
| **External APIs (Weather, Warehouse)** | [`app/services/tools.py`](app/services/tools.py) | Open-Meteo live + fallback; demo warehouse inventory |
| **Context Aggregation + Agentic LLM** | [`app/services/orchestrator.py`](app/services/orchestrator.py) + [`app/services/llm.py`](app/services/llm.py) | OpenAI / Groq / Ollama or grounded offline synthesis |
| **Streaming + Bhashini TTS** | [`app/main.py`](app/main.py) (`POST /api/v1/query/stream`) + [`app/services/bhashini.py`](app/services/bhashini.py) | SSE stage/token streaming + live/fallback TTS |

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
```bash
copy .env.example .env
```
- Leave API keys blank to run in **reliable offline/fallback demo mode** anytime.
- Fill in `BHASHINI_USER_ID`, `BHASHINI_API_KEY`, `BHASHINI_PIPELINE_ID` to enable live Bhashini ASR/TTS.
- Set `LLM_PROVIDER` (`openai`, `groq`, or `ollama`) and `LLM_API_KEY` (if needed) for live Agentic LLM generation.

### 3. Train ML models & build the Vector Index
**Using curated multilingual seed data (works offline):**
```bash
python -m ml.train
```

**List registered AI4Bharat/Indic datasets & models:**
```bash
python -m ml.train --list-registry
```

**Train using the registered Indic speech datasets (streaming enabled by default):**
```bash
python -m ml.train --hf-dataset indicvoices --hf-config hindi --hf-max-samples 500
python -m ml.train --hf-dataset kathbath --hf-config hindi --hf-max-samples 500
python -m ml.train --hf-dataset shrutilipi --hf-config hindi --hf-max-samples 500
python -m ml.train --hf-dataset ulca --hf-max-samples 500
python -m ml.train --hf-dataset mucs --hf-config hindi --hf-max-samples 500
```
- **Gated datasets (e.g., IndicVoices):** Accept terms on Hugging Face and set `HF_TOKEN` in `.env`.
- **Reliability:** If a dataset download fails, requires auth, or you are offline, training automatically falls back to `data/seed_*.jsonl` so it never breaks.

### APIs & AI4Bharat Models Supported

| API | Purpose | Required? | Env Variable(s) |
| --- | --- | --- | --- |
| **BHASHINI** | Speech (ASR), language detection, TTS | Yes (for live voice) | `BHASHINI_USER_ID`, `BHASHINI_API_KEY`, `BHASHINI_PIPELINE_ID` |
| **Gemini** | Chatbot generation & intent understanding | Recommended | `GEMINI_API_KEY`, `GEMINI_MODEL` |
| **Hugging Face** | Custom AI4Bharat ML models & Indic datasets | Optional | `HF_TOKEN`, `ENABLE_INDIC_*` |

Registered AI4Bharat models (inspect live status at `GET /api/v1/registry`):
- **IndicWhisper** — Speech-to-text (`ai4bharat/whisper-medium-hi`)
- **IndicWav2Vec** — Speech recognition (`ai4bharat/indicwav2vec-hindi`)
- **IndicTrans2** — Language translation (`ai4bharat/indictrans2-indic-en-1B`)
- **IndicXlit** — Transliteration (`ai4bharat/IndicXlit`)
- **IndicBERT** — Language understanding (`ai4bharat/IndicBERTv2-MLM-only`)
- **IndicTTS** — Text-to-speech (`ai4bharat/indic-parler-tts`)

Outputs saved to `artifacts/`:
- `moderation_model.joblib`
- `intent_router.joblib`
- `vector_index.joblib`
- `metrics.json`

### 4. Start the FastAPI backend
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Open interactive docs at `http://localhost:8000/docs`.

## API Endpoints

- `GET /health` — Service status, model load flags, live vs fallback modes, latest training metrics
- `GET /ready` — Readiness probe for deployments / Docker / demos
- `GET /api/v1/registry` — Status of Bhashini, Gemini, Hugging Face datasets, and the 6 AI4Bharat models
- `POST /api/v1/query/text` — Full pipeline for text queries
- `POST /api/v1/query/voice` — Full pipeline starting from base64 audio (Bhashini ASR → Agent → TTS)
- `POST /api/v1/query/stream` — Server-Sent Events (SSE) stream emitting `moderation`, `intent`, `context`, `token`, `tts`, and `done`
- `GET /api/v1/glossary?q=MSP` — Direct multilingual glossary lookup
- `POST /api/v1/admin/reload` — Hot-reload newly trained artifacts without restarting the server

### Example Request (`POST /api/v1/query/text`)
```json
{
  "query": "Check weather in Lucknow and tell me if nearby cold storage has space",
  "location": "Lucknow",
  "include_tts": true
}
```

## Run Tests
```bash
python -m unittest discover -s tests -v
```

## Swapping in Real Data Later
1. Replace or expand `data/seed_knowledge.jsonl`, `data/seed_intent_data.jsonl`, `data/seed_moderation_data.jsonl`, and `data/glossary.json` (or pass `--hf-dataset`).
2. Replace `WAREHOUSE_DATA` in `app/services/tools.py` with your database / WDRA / e-NAM API.
3. Run `python -m ml.train` and call `POST /api/v1/admin/reload` to deploy updated models immediately.
