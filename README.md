# Customer Feedback Intelligence Platform (`cfip`)

NLP platform that turns customer reviews into sentiment, aspect-based opinions, named entities, and exploratory complaint topics, served via a FastAPI service and a Streamlit dashboard.

---

## What It Does

- **Sentiment Classification:** Predicts `neg` / `neu` / `pos` polarity and class probabilities (DistilBERT test ECE 0.0331, from `docs/results/sentiment-distilbert/metrics_test.json`) using TF-IDF + LinearSVC (baseline) and fine-tuned `distilbert-base-uncased`.
- **Aspect-Based Sentiment Analysis (ABSA):** Two-stage BERT pipeline — Aspect Term Extraction (ATE) followed by Aspect Polarity Classification (APC) — plus cosine-clustered aspect normalization and complaint aggregation (`aspect_summary.parquet`).
- **Named Entity Recognition (NER, exploratory):** Extracts `PRODUCT`, `BRAND`, and `FEATURE` spans using weak-rule heuristics, 5-seed spaCy NER, and 5-seed `bert-base-uncased` token classification (optional in the API, disabled by default).
- **Topic Modeling (exploratory):** Fits seeded UMAP + HDBSCAN + BERTopic (`all-MiniLM-L6-v2`) with `CountVectorizer` c-TF-IDF and embedding outlier reduction on negative TRAIN/VAL reviews.
- **Serving & Dashboard:** FastAPI `/analyze`, `/batch`, `/health`, `/models` endpoints (threadpool inference under `torch.inference_mode()`) paired with a 5-page Streamlit dashboard (`Overview`, `Aspects`, `Topics`, `Try it`, `Models`) featuring top navigation and a dark/light theme toggle.

---

## Architecture

```mermaid
flowchart TD
    T[Input text] --> PRE[Clean text without lowercasing]
    PRE --> S[DistilBERT Sentiment]
    PRE --> A[ABSA Pipeline: ATE + APC]
    PRE --> N[Optional BERT NER]
    S --> M[Result merger + offset mapper]
    A --> M
    N --> M
    M --> OUT[FastAPI JSON response]
```

```mermaid
flowchart LR
    API[FastAPI :8000] <-- HTTP --> DASH[Streamlit Dashboard :8501]
    VOL[(models/ and data/insights/dashboard/)] --- API
    VOL --- DASH
```

---

## Results

Every reported metric below is read directly from `docs/results/`. Values not present in `docs/results/` are marked `not archived`.

### Sentiment (Amazon Eligible Test & Gold)

| Split | Model | Metric | Value | 95% CI | Source |
|-------|-------|--------|-------|--------|--------|
| Test | TF-IDF + LinearSVC | Macro-F1 | `0.6938` | `not archived` | `docs/results/sentiment-baseline/comparison_distilbert_test.json` |
| Test | DistilBERT | Macro-F1 | `0.7200` | `[0.7140, 0.7259]` | `docs/results/sentiment-distilbert/metrics_test.json` |
| Test | DistilBERT | Accuracy / ECE | `0.8653` / `0.0331` | — | `docs/results/sentiment-distilbert/metrics_test.json` |
| Test | Paired (DistilBERT - Baseline) | Macro-F1 diff | `+0.0262` | `[+0.0197, +0.0329]` | `docs/results/sentiment-baseline/comparison_distilbert_test.json` |
| Gold (n=300) | TF-IDF + LinearSVC | Macro-F1 | `0.6670` | `not archived` | `docs/results/sentiment-baseline/comparison_distilbert_gold.json` |
| Gold (n=300) | DistilBERT | Macro-F1 | `0.7781` | `[0.7277, 0.8252]` | `docs/results/sentiment-distilbert/metrics_gold.json` |
| Gold (n=300) | DistilBERT | Accuracy / Rating-human agreement | `0.7767` / `0.7633` | — | `docs/results/sentiment-distilbert/metrics_gold.json` |
| Gold (n=300) | Paired (DistilBERT - Baseline) | Macro-F1 diff | `+0.1111` | `[+0.0558, +0.1704]` | `docs/results/sentiment-baseline/comparison_distilbert_gold.json` |

### ABSA (SemEval-2014 Task 4 Test & Amazon Sample Precision)

| Task / Domain | Metric | Value | 95% CI | Source |
|---------------|--------|-------|--------|--------|
| SemEval ATE (combined) | Exact Span F1 | `0.8567` | `[0.8394, 0.8737]` | `docs/results/absa-ate/metrics_test.json` |
| SemEval ATE (combined) | Overlap F1 | `0.9194` | — | `docs/results/absa-ate/metrics_test.json` |
| SemEval APC (combined) | Accuracy / Macro-F1 | `0.8259` / `0.7686` | `[0.7460, 0.7905]` | `docs/results/absa-apc/metrics_test.json` |
| SemEval End-to-End (1,600 sentences) | Exact Span+Polarity F1 | `0.7132` | `[0.6887, 0.7354]` | `docs/results/absa-end-to-end/metrics_test.json` |
| Amazon Precision (100 random triples) | Overall (`68/100`) | `0.6800` | `[0.5834, 0.7633]` | `docs/results/absa-amazon/aspect_precision.json` |
| Amazon Precision (Beauty, `22/34`) | Precision | `0.6471` | `[0.4791, 0.7851]` | `docs/results/absa-amazon/aspect_precision.json` |
| Amazon Precision (Electronics, `25/33`) | Precision | `0.7576` | `[0.5898, 0.8717]` | `docs/results/absa-amazon/aspect_precision.json` |
| Amazon Precision (Home & Kitchen, `21/33`) | Precision | `0.6364` | `[0.4662, 0.7781]` | `docs/results/absa-amazon/aspect_precision.json` |

### NER (Exploratory, 100-Review Held-Out Test, 250 Entities)

| Variant | Test Micro-F1 | Test Macro-F1 | Relaxed Overlap F1 | Source |
|---------|---------------|---------------|--------------------|--------|
| Rules-only weak suggestions | `0.2873` (`[0.1802, 0.3972]`) | `0.2917` (`[0.1951, 0.3747]`) | `0.2928` (`[0.1845, 0.4047]`) | `docs/results/ner-rules/metrics_test.json` |
| spaCy NER (5 seeds, mean ± std) | `0.2374 ± 0.0213` | `0.2282 ± 0.0262` | `0.2877 ± 0.0141` | `docs/results/ner-spacy/metrics_test.json` |
| BERT NER (5 seeds, mean ± std) | `0.3149 ± 0.0222` | `0.2853 ± 0.0245` | `0.3913 ± 0.0152` | `docs/results/ner-transformer/metrics_test.json` |

Paired review-bootstrap (`1000` resamples, `seed=42`, transformer minus rules) across all 5 transformer seeds (`13`, `29`, `42`, `71`, `101`) ranges from `-0.0076` to `+0.0615`, and **none of the 5 95% CIs exclude zero** (`docs/results/ner-comparison/paired_bootstrap.json`).

### Topics (Exploratory, 30,000 Negative TRAIN/VAL Reviews)

| Metric | Value | Source |
|--------|-------|--------|
| Topics (excluding `-1`) | `19` | `docs/results/topics/topic_metrics.json` |
| Outlier share (before / after reduction) | `0.4282` / `0.0462` | `docs/results/topics/topic_metrics.json` |
| Topic diversity | `0.8474` | `docs/results/topics/topic_metrics.json` |
| `c_v` coherence | `null` (`gensim` not installed) | `docs/results/topics/topic_metrics.json` |
| Blind human fit (`same complaint theme`, `75/190`) | `0.3947` (`~40%`) | `docs/results/topics/topic_review_fit.json` |

### API Latency Benchmark (50 Sequential `/analyze` Calls, Default Config without NER)

| Device | Hardware | Startup (s) | `/analyze` p50 (ms) | `/analyze` p95 (ms) | `/batch` 100 (ms) | Source |
|--------|----------|-------------|---------------------|---------------------|-------------------|--------|
| `cuda` | RTX 3050 6GB Laptop GPU | `20.84` | `72.66` | `249.98` | `5616.65` | `docs/results/api/benchmark.json` |
| `cpu` | Local Windows CPU | `23.48` | `250.65` | `2296.77` | `not archived` | `docs/results/api/benchmark.json` |

---

## Limitations

- **Single annotator:** Gold sentiment (`n=300`) and NER (`150/50/100`) annotations were created by a single annotator.
- **Rating-derived labels:** Sentiment training and test labels come from 1-5 star ratings (`1-2 neg`, `3 neu`, `4-5 pos`), which are noisy near the neutral boundary.
- **Gold and test dependence:** The 300-review sentiment gold set was sampled from the test partition, so gold and test metrics are not independent.
- **Single-seed training:** Sentiment DistilBERT and ABSA ATE/APC models were trained with one seed.
- **NER exploratory:** NER models were trained on 150 reviews and tested on 100 reviews (only `21` `BRAND` test entities, about half unchanged reviewed heuristics); transformer NER is not shown to beat rules-only in paired bootstrap.
- **FEATURE spans:** Annotated `FEATURE` spans include opinion phrases alongside product attributes.
- **Topics exploratory:** Only `39.5%` (`75/190`) of sampled reviews fit their topic's complaint theme in the blind check; ABSA aspects are the primary complaint view.
- **CPU latency target not met:** CPU `/analyze` p95 is `2296.77 ms` against the `< 500 ms` PRD target (`docs/results/api/benchmark.json`).
- **Domain shift:** ABSA models were trained on SemEval-2014 laptop and restaurant text. The Amazon precision (0.68, 95% CI 0.58-0.76) comes from a separate 100-triple hand check; it is a different metric from the SemEval F1 scores, so the two are not a measured drop.

---

## Reproducing

- Python 3.11 is required (`requires-python = "==3.11.*"`).
- This repository does not include datasets, trained model weights, or MLflow runs (all gitignored).
- To rebuild data and splits, follow `docs/data_ingestion.md` (datasets must be downloaded manually); for GPU training, see `docs/colab_training.md`.
- `./tasks.ps1 serve`, `./tasks.ps1 dashboard`, and Docker require trained model weights under `models/` and precomputed dashboard data under `data/insights/dashboard/` (built via `python scripts/build_dashboard_data.py --config configs/dashboard.yaml`).

---

## Quickstart (PowerShell)

```powershell
# 1. Environment setup
./tasks.ps1 setup

# 2. Data pipeline (ingest, clean, group split)
./tasks.ps1 data

# 3. Serve API (Terminal 1) and Streamlit dashboard (Terminal 2)
./tasks.ps1 serve
./tasks.ps1 dashboard

# 4. Run linters, type check, and tests
./tasks.ps1 lint
./tasks.ps1 test
```

*Cross-platform equivalents:* `make setup | data | serve | dashboard | lint | test`.

### Docker

`docker compose up -d --build` builds an API image and a dashboard image (CPU-only PyTorch; models and dashboard data are mounted read-only from the host, not baked in). Smoke test by the author on 2026-12-21 with `scripts/docker_smoke.ps1` (Windows, Docker Desktop): the API became healthy after 16.6 s, `/analyze` returned sentiment and aspects (the first request took 6.2 s on CPU, a cold start), and the dashboard returned HTTP 200. Image sizes: API 624 MB content (2.87 GB on disk), dashboard 351 MB (1.6 GB on disk). The script does not check dashboard pages inside the container. Single run, one machine.

---

## Datasets and Licenses

| Dataset | Role | License Status |
|---------|------|----------------|
| Amazon Reviews 2023 (`Electronics`, `Home_and_Kitchen`, `Beauty_and_Personal_Care`) | Sentiment train/val/test, ABSA inference, topics, NER sample | `not verified` (check upstream dataset terms) |
| SemEval-2014 Task 4 (`Laptops`, `Restaurants`) | ABSA ATE & APC training/evaluation | `not verified` (academic shared-task terms) |
| Twitter Customer Support | Ingested and cleaned (44,656 rows) but unlabelled; not used in any reported metric | Non-commercial licence reported by a secondary source; **unverified** |

**Data:** Amazon eligible sentiment rows: `410,646` (`train` `328,492`, `val` `40,978`, `test` `41,176`), Source: `docs/results/data/label_audit.txt`.

---

## Training Hardware

- **Sentiment DistilBERT & SemEval ABSA (ATE/APC):** Trained on Google Colab T4 GPU.
- **NER (spaCy & BERT), BERTopic, & API/Dashboard Verification:** Run locally on Windows with an NVIDIA GeForce RTX 3050 6GB Laptop GPU (`torch 2.15.0+cu132`).

---

## Screenshots

### Overview
![Overview (Part 1)](docs/images/Overview1.png)
![Overview (Part 2)](docs/images/Overview2.png)

### Aspects
![Aspects (Part 1)](docs/images/Aspects1.png)
![Aspects (Part 2)](docs/images/Aspects2.png)

### Topics
![Topics (Part 1)](docs/images/Topics.png)
![Topics (Part 2)](docs/images/Topics2.png)

### Try it
![Try it](docs/images/Try_it.png)

### Models & Evaluation
![Models & Evaluation](docs/images/Models&Evaluation.png)

---

## Repository Layout

```text
configs/       # YAML configurations for data, models, serving, and dashboard
dashboard/     # Streamlit app.py and 5 multipage views
docs/          # Architecture, design, model cards, and archived results/
scripts/       # CLI helpers (dashboard data, paired bootstrap, docker smoke)
src/cfip/      # data/, features/, models/, serving/, evaluation/, utils/
tests/         # Unit, contract, API, Docker config, and AppTest suites
```

---

## License

Codebase: MIT License (see [LICENSE](LICENSE)). External datasets and pretrained model weights remain subject to their respective upstream licenses.
