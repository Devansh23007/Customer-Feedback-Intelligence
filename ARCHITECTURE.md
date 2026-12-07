# ARCHITECTURE: Customer Feedback Intelligence Platform

## 1. System Overview

Two planes: an **offline plane** (data prep, training, evaluation) and an **online plane** (API + dashboard serving trained models). They share only versioned artifacts (models, processed data), never code paths that mutate each other.

```mermaid
flowchart LR
    subgraph Offline["Offline plane (training)"]
        RAW[(Raw datasets)] --> ING[Ingestion]
        ING --> CLEAN[Cleaning and splitting]
        CLEAN --> PROC[(Processed parquet)]
        PROC --> TRAIN[Training jobs]
        TRAIN --> MLF[(MLflow tracking)]
        TRAIN --> REG[(Model artifacts)]
        REG --> EVAL[Evaluation and error analysis]
    end

    subgraph Online["Online plane (serving)"]
        REG --> LOAD[Model loader]
        LOAD --> API[FastAPI service]
        API --> DASH[Streamlit dashboard]
        PROC --> PRECOMP[Precomputed insights]
        PRECOMP --> DASH
    end

    CLIENT[API clients] --> API
    USER[Analyst] --> DASH
```

## 2. Components

| Component | Responsibility | Tech |
|-----------|----------------|------|
| **Ingestion** | Download, sample, and standardize datasets into a common schema | `datasets`, `pandas`, `pyarrow` |
| **Cleaning** | Dedupe, language filter, normalize text, handle URLs/emoji | `regex`, `langdetect`/`fasttext-langid`, `emoji` |
| **Splitting** | Stratified, leakage-safe train/val/test splits | `scikit-learn` |
| **Baseline models** | TF-IDF + Logistic Regression / Linear SVM | `scikit-learn` |
| **Transformer training** | Fine-tune DistilBERT / RoBERTa for sentiment and ABSA | `transformers`, `torch`, `accelerate` |
| **NER** | Rule + statistical entity recognition | `spaCy` |
| **Topic modeling** | Cluster negative reviews into labeled topics | `BERTopic`, `sentence-transformers`, `umap-learn`, `hdbscan` |
| **Tracking** | Params, metrics, artifacts, model registry | `MLflow` |
| **Inference service** | Unified `analyze()` pipeline behind REST | `FastAPI`, `pydantic`, `uvicorn` |
| **Dashboard** | Explore insights, try-it panel | `Streamlit`, `plotly` |
| **Packaging** | Reproducible runtime | `Docker`, `docker compose` |
| **Quality** | Lint, type check, tests, CI | `ruff`, `mypy`, `pytest`, GitHub Actions |

## 3. Data Architecture

### 3.1 Storage layout

```
data/
  raw/            # immutable downloads (git-ignored, tracked by DVC or checksum file)
  interim/        # cleaned, unsplit
  processed/      # train/val/test parquet, versioned by hash
  annotations/    # hand-labeled NER set (JSONL, Label Studio export)
  insights/       # precomputed aggregates for dashboard
models/
  sentiment/{baseline,distilbert,roberta}/
  absa/
  ner/
  topics/
mlflow.db         # SQLite MLflow backend (`sqlite:///mlflow.db`)
mlartifacts/      # MLflow artifacts (persisted with the tracking database)
```

### 3.2 Canonical review schema

| Field | Type | Notes |
|-------|------|-------|
| `review_id` | str | unique, stable |
| `source` | str | `amazon`, `semeval`, `twitter` |
| `category` | str | product category or domain |
| `product_id` | str | used for leakage-safe splitting |
| `text` | str | cleaned text |
| `text_raw` | str | original, kept for audit |
| `rating` | float? | 1-5 where available |
| `label` | str | `neg` / `neu` / `pos` |
| `timestamp` | datetime? | for trend charts |
| `split` | str | `train` / `val` / `test` |

### 3.3 Data flow rules
- Raw data is immutable; every transformation writes a new artifact
- Splits are computed once and stored; training never re-splits
- Split by `product_id` (group split) to prevent near-duplicate leakage

## 4. Model Architecture

```mermaid
flowchart TD
    T[Input text] --> PRE[Preprocess]
    PRE --> S[Sentiment model]
    PRE --> A[ABSA model]
    PRE --> N[NER pipeline]
    S --> M[Result merger]
    A --> M
    N --> M
    M --> OUT[Unified JSON response]
```

| Model | Input | Output | Approach |
|-------|-------|--------|----------|
| Sentiment | text | label + probabilities | Fine-tuned sequence classifier |
| ABSA | text | list of (aspect, polarity, span) | Stage 1: aspect term extraction (token classification). Stage 2: polarity (sentence-pair classification) |
| NER | text | spans with label | spaCy `EntityRuler` + trained `ner` component |
| Topics | corpus of negatives | topic id, label, keywords, docs | BERTopic (offline); inference via `transform` |

## 5. API Architecture

```
Client -> FastAPI (uvicorn)
            |-- routers/analyze.py   POST /analyze, POST /batch
            |-- routers/meta.py      GET /health, GET /models
            |-- services/pipeline.py orchestrates models
            |-- services/loader.py   loads models once at startup (lifespan)
            |-- schemas.py           pydantic request/response models
```

- Models load once at startup and are held in memory
- Batch endpoint uses batched tensor inference, not a Python loop
- Inference runs in a threadpool so the event loop stays responsive
- Structured JSON logging with a request ID on every call

## 6. Dashboard Architecture

- Streamlit multipage app; reads **precomputed** parquet aggregates for fast charts
- "Try it" page calls the API over HTTP (keeps dashboard and models decoupled)
- API base URL via environment variable

## 7. Deployment Architecture

```mermaid
flowchart LR
    subgraph compose[docker compose]
        API[api :8000]
        DASH[dashboard :8501]
        MLF[mlflow :5000]
    end
    DASH -->|HTTP| API
    VOL[(models/ and data/insights/ volumes)] --- API
    VOL --- DASH
```

- One image for the API, one for the dashboard, one MLflow server (optional in demo mode)
- MLflow uses `sqlite:///mlflow.db`; the named `mlflow-data` volume persists `mlflow.db` and `/mlflow/mlartifacts`
- Models mounted as volumes (not baked in) so images stay small
- CPU-only serving image; training runs outside Docker on GPU (Colab/Kaggle) and exports artifacts

## 8. Repository Structure

```
customer-feedback-intelligence/
|-- README.md
|-- pyproject.toml
|-- Makefile
|-- docker-compose.yml
|-- .github/workflows/ci.yml
|-- configs/
|   |-- data.yaml
|   |-- sentiment_baseline.yaml
|   |-- sentiment_transformer.yaml
|   |-- absa.yaml
|   |-- ner.yaml
|   `-- topics.yaml
|-- src/cfip/
|   |-- data/        # ingest.py, clean.py, split.py
|   |-- features/    # tfidf.py
|   |-- models/      # baseline.py, transformer.py, absa.py, ner.py, topics.py
|   |-- evaluation/  # metrics.py, error_analysis.py
|   |-- serving/     # app.py, routers/, services/, schemas.py
|   |-- utils/       # config.py, logging.py, seed.py
|-- dashboard/       # app.py, pages/
|-- notebooks/       # EDA and error analysis (outputs stripped)
|-- tests/
|-- docs/            # model cards, report, diagrams
|-- data/ models/    # git-ignored
```

## 9. Cross-Cutting Concerns

| Concern | Decision |
|---------|----------|
| Config | YAML configs + `pydantic-settings`; no hardcoded paths/hyperparameters |
| Reproducibility | Global seed util; log git SHA, config, data hash in every MLflow run |
| Logging | `logging` with JSON formatter; no `print` in `src/` |
| Error handling | Typed exceptions mapped to HTTP errors with stable error codes |
| Security | No secrets in repo; `.env` for local; input length limits to prevent abuse |
| Observability | `/health`, request latency logging, model version in every response |

## 10. Key Architectural Decisions (summary)

| # | Decision | Rationale |
|---|----------|-----------|
| AD-1 | Separate offline/online planes | Keeps serving lean and training flexible |
| AD-2 | Group split by product | Avoids inflated metrics |
| AD-3 | Precompute dashboard aggregates | Fast UI, no model load in dashboard |
| AD-4 | Dashboard calls API for live analysis | Single inference path, easy to test |
| AD-5 | Models mounted as volumes | Small images, swappable artifacts |
| AD-6 | Baseline first, always | Justifies transformer complexity with evidence |
