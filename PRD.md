# PRD: Customer Feedback Intelligence Platform

**Version:** 1.0 | **Status:** Draft | **Owner:** You | **Timeline:** ~4 weeks

---

## 1. Overview

An end-to-end NLP platform that turns raw customer feedback (product reviews, support tweets) into structured insight: sentiment, aspect-level opinions, named entities, and recurring complaint topics. Results are exposed through a REST API and an interactive dashboard.

## 2. Problem Statement

Businesses receive thousands of unstructured reviews and tickets. Reading them manually does not scale, and overall star ratings hide *what* customers like or dislike ("battery: negative, screen: positive"). Teams need an automated, explainable way to see what is driving satisfaction and complaints.

## 3. Goals

| ID | Goal |
|----|------|
| G1 | Classify review sentiment (pos / neu / neg) with a transformer model that clearly beats a classical baseline |
| G2 | Extract aspects and their sentiment from review text |
| G3 | Recognize domain entities (products, brands, features) in text |
| G4 | Discover and label recurring complaint topics from negative reviews |
| G5 | Serve all capabilities via a documented, containerized API |
| G6 | Provide a dashboard that makes insights explorable without code |
| G7 | Make every experiment reproducible and every result traceable |

## 4. Non-Goals

- Real-time streaming ingestion (batch and on-demand only)
- Multilingual support (English only in v1)
- User authentication / multi-tenancy
- Production-grade autoscaling or cloud infrastructure
- Training models from scratch (fine-tune pretrained only)

## 5. Target Users

| Persona | Need |
|---------|------|
| **Product Manager** | See top complaints and aspect trends over time |
| **Support Lead** | Spot negative spikes and the entities involved |
| **Developer** | Call an API to analyze text from other systems |
| **Hiring reviewer** | Quickly judge engineering rigor via README, results, and demo |

## 6. Functional Requirements

### 6.1 Data pipeline
- **FR-1** Load and sample Amazon Reviews 2023 (2-3 categories, ~500k reviews), SemEval-2014 Task 4, and Twitter customer support data
- **FR-2** Clean text: dedupe, language filter, URL/emoji/HTML handling, whitespace normalization
- **FR-3** Derive sentiment labels from ratings (1-2 neg, 3 neu, 4-5 pos) and document the mapping
- **FR-4** Produce versioned train/val/test splits (stratified, fixed seed, no leakage across product IDs)

### 6.2 Models
- **FR-5** Sentiment: TF-IDF + Logistic Regression baseline; fine-tuned DistilBERT and RoBERTa
- **FR-6** Aspect-based sentiment: aspect term extraction + aspect polarity classification (SemEval)
- **FR-7** NER: spaCy pipeline for PRODUCT, BRAND, FEATURE using rules plus a small annotated set
- **FR-8** Topic modeling: BERTopic on negative reviews with human-readable topic labels

### 6.3 API
- **FR-9** `POST /analyze` returns sentiment, aspects, entities for one text
- **FR-10** `POST /batch` accepts up to 100 texts
- **FR-11** `GET /health` and `GET /models` (version metadata)
- **FR-12** Request validation, structured errors, OpenAPI docs at `/docs`

### 6.4 Dashboard
- **FR-13** Overview: sentiment distribution and trend over time
- **FR-14** Aspect heatmap (aspect x sentiment) filterable by category/product
- **FR-15** Top complaint topics with example reviews
- **FR-16** "Try it" panel: paste text, see highlighted entities, aspects, and sentiment

### 6.5 MLOps
- **FR-17** Log all runs (params, metrics, artifacts) to MLflow
- **FR-18** Dockerized API and dashboard via `docker compose`

## 7. Non-Functional Requirements

| Category | Requirement |
|----------|-------------|
| Performance | `/analyze` p95 latency < 500 ms on CPU for texts up to 256 tokens |
| Reproducibility | Fixed seeds, pinned deps, config-driven runs, data version hashes |
| Quality | >= 80% unit test coverage on `src/` data and API code |
| Documentation | README, model cards, and a results report |
| Portability | Runs on a laptop CPU; GPU optional (Colab/Kaggle for training) |

## 8. Success Metrics

| Metric | Target |
|--------|--------|
| Sentiment macro-F1 (transformer) | >= 5 pts over TF-IDF baseline |
| ABSA aspect polarity accuracy (SemEval laptop/restaurant) | Reported against published baselines |
| NER entity-level F1 (annotated set) | >= 0.75 |
| Topic coherence (c_v) | >= 0.45, with qualitative review |
| API p95 latency | < 500 ms |
| Reproducibility | Fresh clone to running stack in < 15 minutes |

*Targets are goals; record actual results in `MEMORY.md` and the README.*

## 9. Data and Ethics

- Use only publicly licensed datasets; record the license for each in the README
- Do not store or display personal identifiers (usernames, handles); strip `@mentions`
- Document known biases (category skew, rating-derived label noise)

## 10. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| No gold labels for product/brand NER | High | Weak supervision + hand-annotate ~200-300 reviews; report on that set |
| Rating-derived labels are noisy | Med | Evaluate on a small human-verified subset; discuss in error analysis |
| Transformer training too slow locally | Med | Subsample, use DistilBERT first, train on Colab/Kaggle GPU |
| Scope creep | High | Hold to MVP in Section 11; defer extras |
| BERTopic instability | Low | Fix seeds, tune `min_topic_size`, review topics manually |

## 11. Scope

**MVP (must ship):** FR-1 to FR-5, FR-7, FR-9, FR-11, FR-13, FR-16, FR-17, FR-18

**Should have:** FR-6, FR-8, FR-10, FR-14, FR-15

**Stretch:** Hugging Face Space demo, model distillation, drift monitoring, active-learning loop for NER

## 12. Deliverables

1. Git repo with code, configs, tests
2. Trained model artifacts and model cards
3. Running API and dashboard (`docker compose up`)
4. Results report with baseline-vs-transformer comparison and error analysis
5. README with architecture diagram and screenshots
6. Resume bullet populated with real metrics

## 13. Open Questions

- Which 2-3 Amazon categories? (suggest Electronics, Home & Kitchen, Beauty)
- Is a neutral class kept, or collapse to binary for the headline metric?
- Deploy publicly (HF Spaces) or local only?
