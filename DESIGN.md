# DESIGN: Customer Feedback Intelligence Platform

Detailed design for models, API contracts, dashboard, evaluation, and configuration. Read `ARCHITECTURE.md` first for the system view.

---

## 1. Data Design

### 1.1 Sources and sampling

| Source | Use | Sampling |
|--------|-----|----------|
| Amazon Reviews 2023 (McAuley-Lab, Hugging Face) | Sentiment, topics, dashboard | 2-3 categories, ~500k reviews total, cap per category for balance |
| SemEval-2014 Task 4 (Laptops, Restaurants) | ABSA training/eval | Use official train/test |
| Twitter Customer Support (Kaggle) | Noisy short text, robustness test | ~50k tweets, evaluation only if no labels |

### 1.2 Label mapping (sentiment)

| Rating | Label |
|--------|-------|
| 1-2 | `neg` |
| 3 | `neu` |
| 4-5 | `pos` |

Known issue: rating-derived labels are noisy (sarcasm, mixed reviews). Mitigation: hand-verify ~300 test reviews as a "gold" subset and report metrics on both.

### 1.3 Cleaning steps (ordered)

1. Drop empty / null text
2. Strip HTML tags, normalize unicode (NFKC)
3. Replace URLs with `<URL>`, `@mentions` with `<USER>`
4. Convert emoji to text (`:smile:`) so models retain the signal
5. Collapse whitespace and repeated punctuation (cap at 3)
6. Language filter: keep English (confidence >= 0.8)
7. Drop exact duplicates; drop reviews < 3 or > 512 tokens (truncate at train time instead of dropping long ones for transformers)

**Do not** lowercase or lemmatize for transformer inputs. Apply stemming/lemmatization only inside the classical baseline pipeline.

### 1.4 Splitting
- 80/10/10 group split on `product_id`, stratified by label where possible
- Seed fixed in `configs/data.yaml`
- Save split manifest (`review_id -> split`) and a content hash

---

## 2. Model Design

### 2.1 Sentiment

| Model | Config highlights |
|-------|-------------------|
| **Baseline** | `TfidfVectorizer(ngram_range=(1,2), min_df=5, sublinear_tf=True)` + `LogisticRegression(C tuned, class_weight="balanced")`. Also compare LinearSVC |
| **DistilBERT** | `distilbert-base-uncased`, max_len 256, lr 2e-5, batch 32, 3 epochs, warmup 6%, weight decay 0.01 |
| **RoBERTa** | `roberta-base`, max_len 256, lr 1.5e-5, batch 16 (grad accum), 3 epochs |

- Class imbalance: weighted cross-entropy or class-weighted sampler (pick one, document)
- Mixed precision (fp16) when on GPU
- Early stopping on validation macro-F1
- Report: accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, calibration (ECE)

### 2.2 Aspect-Based Sentiment (ABSA)

Two-stage pipeline:

1. **Aspect Term Extraction (ATE):** token classification with BIO tags (`B-ASP`, `I-ASP`, `O`) on `bert-base-uncased`
2. **Aspect Polarity (APC):** sentence-pair classification. Input: `[CLS] sentence [SEP] aspect term [SEP]` -> `pos/neu/neg/conflict`

Metrics: ATE entity-level F1 (`seqeval`); APC accuracy and macro-F1.

Inference on unseen Amazon text: run ATE, then APC per extracted term. Normalize aspects (lowercase, lemma, merge synonyms via embedding clustering) for dashboard aggregation.

### 2.3 NER (PRODUCT, BRAND, FEATURE)

- **Problem:** no public gold labels for these classes on reviews
- **Available Amazon fields:** `parent_asin`, `text`, `rating`, and `timestamp`; no brand or product-name metadata is available or planned for download.
- **Approach:**
  1. Build a feature lexicon from ABSA aspects and weak BRAND/PRODUCT candidates from capitalization heuristics in review text; no metadata-backed gazetteer is used.
  2. Sample 300 reviews only from sentiment train and validation exports, balanced across the configured categories, excluding the sentiment gold review IDs.
  3. Pre-annotate matching ABSA terms as FEATURE and send weak predictions to Label Studio for correction.
  4. Hand-annotate the sample and split it by `review_id` into 150 train / 50 dev / 100 NER test reviews.
  5. Convert completed annotations to spaCy DocBin and report entity counts per label and split.
- Metrics: entity-level precision/recall/F1 per label on the gold test set

### 2.4 Topic Modeling

- Input: negative reviews only
- Embeddings: `all-MiniLM-L6-v2`
- Pipeline: UMAP (n_neighbors=15, n_components=5) -> HDBSCAN (min_cluster_size tuned) -> c-TF-IDF
- Reduce topics to a manageable number (~15-25); label each with top keywords plus a short human-written label
- Metrics: c_v coherence, topic diversity, manual review of 10 examples per topic

### 2.5 Unified inference pipeline

```
analyze(text):
    clean(text)
    sentiment = sentiment_model(text)
    aspects   = absa(text)            # [(term, polarity, start, end)]
    entities  = ner(text)             # [(text, label, start, end)]
    return merge(sentiment, aspects, entities, meta)
```

---

## 3. API Design

### 3.1 `POST /analyze`

Request:
```json
{ "text": "The battery life is amazing but the screen scratches easily." }
```

Response:
```json
{
  "request_id": "b7c1e2f0",
  "sentiment": {
    "label": "pos",
    "scores": { "neg": 0.12, "neu": 0.18, "pos": 0.70 }
  },
  "aspects": [
    { "term": "battery life", "polarity": "pos", "start": 4, "end": 16 },
    { "term": "screen", "polarity": "neg", "start": 38, "end": 44 }
  ],
  "entities": [
    { "text": "screen", "label": "FEATURE", "start": 38, "end": 44 }
  ],
  "model_versions": { "sentiment": "roberta-v1", "absa": "v1", "ner": "v1" },
  "latency_ms": 143
}
```

### 3.2 `POST /batch`
Request: `{ "texts": ["...", "..."] }` (max 100, each max 2000 chars). Response: `{ "results": [ <analyze response>, ... ] }`.

### 3.3 Meta endpoints
- `GET /health` -> `{ "status": "ok" }`
- `GET /models` -> loaded model names, versions, training dataset hash, metrics summary

### 3.4 Errors

| Code | HTTP | When |
|------|------|------|
| `EMPTY_TEXT` | 422 | text empty after cleaning |
| `TEXT_TOO_LONG` | 422 | over 2000 chars |
| `BATCH_TOO_LARGE` | 422 | over 100 items |
| `MODEL_UNAVAILABLE` | 503 | model failed to load |

Error body: `{ "error": { "code": "...", "message": "..." } }`

---

## 4. Dashboard Design

### 4.1 Pages

| Page | Content |
|------|---------|
| **Overview** | KPI cards (total reviews, % negative, avg sentiment), sentiment trend line, category filter |
| **Aspects** | Heatmap (aspect x sentiment share), top 10 negative aspects bar chart, drill-down to example reviews |
| **Topics** | Topic bar chart (size), keyword chips, 5 example reviews per topic |
| **Try it** | Text box -> highlighted entities (colored spans), aspect chips with polarity, sentiment gauge |
| **Models** | Metrics table: baseline vs. DistilBERT vs. RoBERTa, confusion matrix, latency |

### 4.2 UX rules
- Sidebar filters (category, date range) apply to all pages
- Every chart has a title, axis labels, and a one-line takeaway caption
- Colors: green = positive, grey = neutral, red = negative (consistent everywhere, colorblind-safe shades)
- Empty and loading states are handled explicitly
- Cache data loads with `st.cache_data`

---

## 5. Evaluation Design

| Layer | What | How |
|-------|------|-----|
| Intrinsic | Per-model metrics on held-out test | `scikit-learn`, `seqeval` |
| Comparative | Baseline vs. transformers | Same split, same metrics, results table |
| Statistical | Is the gain real? | Bootstrap confidence intervals (1000 resamples) on macro-F1 |
| Error analysis | Why does it fail? | Categorize errors: sarcasm, negation, mixed sentiment, domain terms, label noise |
| Robustness | Noisy text | Evaluate on Twitter subset, typo/emoji perturbations |
| Efficiency | Speed/size | p50/p95 latency, memory, params for each model |

Error analysis output: a notebook plus `docs/error_analysis.md` with 30+ categorized failures and proposed fixes.

---

## 6. Configuration Design

Example `configs/sentiment_transformer.yaml`:

```yaml
seed: 42
data:
  train_path: data/processed/train.parquet
  val_path: data/processed/val.parquet
  text_col: text
  label_col: label
model:
  name: distilbert-base-uncased
  max_length: 256
training:
  lr: 2.0e-5
  batch_size: 32
  epochs: 3
  warmup_ratio: 0.06
  weight_decay: 0.01
  fp16: true
  early_stopping_patience: 1
mlflow:
  experiment: sentiment
  run_name: distilbert-v1
```

Every script takes `--config path.yaml`; CLI overrides allowed (`--override training.lr=3e-5`).

---

## 7. Testing Design

| Type | Examples |
|------|----------|
| Unit | cleaning functions, label mapping, split has no `product_id` overlap, schema validation |
| Model | tiny-model smoke test overfits 32 samples; output shape/labels valid |
| API | `/analyze` happy path, validation errors, batch limit, model version present |
| Integration | docker compose up -> health check -> sample request |
| Regression | fixed set of 20 golden texts with expected sentiment, run in CI |

---

## 8. Model Card Template (per model, in `docs/model_cards/`)

- Intended use and out-of-scope use
- Training data (source, size, label mapping, license)
- Metrics (overall and per class, with CIs)
- Limitations and known failure modes
- Ethical considerations and bias notes
- Version, date, git SHA, config hash
