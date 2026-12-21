# MEMORY: Customer Feedback Intelligence Platform

> Living project memory. Read this **first** in every session (human or AI agent). Update it **last** before ending a session. Keep entries short, dated, and factual.

---

## 1. Project Snapshot

- **Name:** Customer Feedback Intelligence Platform (`cfip`)
- **One-liner:** NLP platform that turns reviews into sentiment, aspects, entities, and complaint topics, served via FastAPI and Streamlit.
- **Primary purpose:** Portfolio project aligned to an NLP Engineer / Data Scientist job description
- **Source docs:** `PRD.md`, `ARCHITECTURE.md`, `DESIGN.md`, `PHASES.md`, `RULES.md`
- **Start date:** YYYY-MM-DD
- **Target v1.0.0:** YYYY-MM-DD (start + ~4 weeks)

## 2. Current Status

| Field | Value |
|-------|-------|
| Current phase | Phase 3B: NER models and evaluation |
| Last completed task | Evaluated weak suggestions and trained/evaluated five spaCy NER seeds from the current DocBins; added transformer token-classification path and shared evaluation |
| Next task | Provide a local bert-base-uncased checkpoint and run the configured five-seed transformer NER variant; then resume Phase 3C topic modeling |
| Blockers | bert-base-uncased is not cached locally, so transformer NER was skipped without downloading. No real topic fit was run; gensim is absent, so c_v coherence remains uncomputed. |
| Last updated | 2026-12-15 |

## 3. Decisions Log

Format: `ID | Date | Decision | Why | Alternatives rejected`

| ID | Date | Decision | Why | Alternatives |
|----|------|----------|-----|--------------|
| D-001 | | Fine-tune pretrained models only | Time and compute limits | Training from scratch |
| D-002 | | Group split by `product_id` | Prevent leakage and inflated metrics | Random row split |
| D-003 | | Don't lowercase or lemmatize for transformer input | Tokenizers expect natural text | Apply uniformly |
| D-004 | | Dashboard reads precomputed aggregates; "Try it" calls API | Fast UI, single inference path | Load models in dashboard |
| D-005 | | Baseline (TF-IDF + LogReg) before any transformer | Justify complexity with evidence | Skip baseline |
| D-006 | | Hand-annotate 200-300 reviews for NER gold set | No public gold for PRODUCT/BRAND/FEATURE | Report only on weak labels |
| D-007 | 2026-12-07 | Use pip with a repository-local venv (`.venv`) and exact dependency pins in `pyproject.toml` | Matches Phase 0 setup and makes environments reproducible | Conda or unpinned installs |
| D-008 | 2026-12-07 | Use the SQLite MLflow backend (`sqlite:///mlflow.db`) because the file store is disabled by default in the installed MLflow | Persistent local tracking database and artifacts | File store |
| D-009 | 2026-12-07 | Set mypy `ignore_missing_imports` for optional heavy libraries | Allow base/dev installs without importing optional NLP stacks | Requiring every optional library for type checking |
| D-010 | 2026-12-07 | Provide `tasks.ps1` alongside Makefile for Windows | Windows is the primary platform | Makefile-only commands |
| D-011 | 2026-12-07 | Use the configured Hugging Face loader for Amazon with a documented local Parquet fallback; load SemEval XML and Twitter CSV from documented raw paths without guessing URLs | Network, login, licensing, and `datasets` loader compatibility may vary | Hardcoded download URLs |
| D-012 | 2026-12-07 | Preserve SemEval's official train/test membership and assign unlabeled Twitter rows to test; GroupShuffleSplit only rows marked unassigned | Matches the source evaluation design while keeping product-group splits for remaining reviews | Re-splitting official source test data |
| D-013 | 2026-12-07 | Use a stable sentence ID as SemEval's grouping key and reply-parent conversation ID as Twitter's grouping key | These sources do not provide Amazon-style product IDs | Random row splitting |
| D-014 | 2026-12-07 | Keep `datasets` in the NLP extra and add `langdetect` and `emoji` to that extra | These dependencies are limited to optional ingestion and cleaning workflows | Adding dependencies outside the approved list |
| D-015 | 2026-12-08 | Language filter uses `detect_langs` on the first 300 chars, short texts kept, undetectable texts dropped | Keep brief reviews while deterministically filtering detectable non-English text | Rejecting short text or guessing language when detection fails |
| D-016 | 2026-12-08 | Only Amazon reviews with rating-derived labels are eligible for sentiment training and headline evaluation; SemEval and Twitter are excluded | The label audit found all SemEval and Twitter labels null, while Amazon labels match the 1-2/3/4-5 rating map | Mixing unlabeled or non-rating labels into sentiment metrics |
| D-017 | 2026-12-08 | The 300-review gold subset is sampled from eligible Amazon TEST rows, 100 per rating-derived class [the archive backs n=300 but not the per-class sampling procedure]; therefore gold and test metrics are not independent, and no model or hyperparameter decision used either gold or test metrics | Oversample negative and neutral examples for manual review while keeping gold reporting separate from the rating-derived headline metric | Sampling proportional to the naturally imbalanced label distribution |
| D-018 | 2026-12-08 | Preprocessing comparison uses a seeded stratified 50,000-row TRAIN sample and the full VAL set | Bound CPU work while preserving a common validation comparison | Lemmatizing all 334,292 eligible training rows |
| D-019 | 2026-12-08 | Add NLTK to the NLP extra and matplotlib 3.11.2 to dev | Support Snowball stemming and the EDA plots; matplotlib 3.11.2 is present locally and NLTK is absent | New dependencies outside the approved extras |
| D-020 | 2026-12-09 | Use normalized inverse-frequency weighted cross-entropy as a config-switchable loss | Mitigate label imbalance while allowing an ablation | Unweighted cross-entropy only |
| D-021 | 2026-12-09 | Select and early-stop checkpoints on validation macro-F1; read TEST only in explicit final evaluation | Preserve the held-out test set for final model evaluation | Selecting checkpoints on TEST |
| D-022 | 2026-12-09 | Keep transformer `max_length` at 128 pending tokenizer length statistics from the smoke run | Measure the actual tokenizer distribution before changing truncation | Guessing a longer context length from raw word counts |
| D-023 | 2026-12-09 | Use a custom PyTorch training loop and epoch checkpoints/resume rather than Trainer | Avoid an `accelerate` dependency and keep resume state explicit | Adding another dependency |
| D-024 | 2026-12-10 | Drop `conflict` polarity terms from the default APC three-class run and report dropped counts; allow a configured four-class run | Keep the default headline metric comparable while preserving an explicit conflict-inclusive option | Silently mapping conflict to another class |
| D-025 | 2026-12-10 | Carve validation as a seeded 10% sample within each SemEval training domain, with one row per sentence | SemEval has no official development set; this preserves domain coverage without sentence leakage | Reading official test for selection |
| D-026 | 2026-12-10 | Use exact character span as the ATE headline and exact span plus polarity as the end-to-end headline; also report relaxed ATE overlap scores | Make strictness explicit and retain a diagnostic overlap metric | Treating overlap as exact correctness |
| D-027 | 2026-12-10 | Train ATE and APC jointly across the laptop and restaurant domains | Use the two annotated SemEval domains in one task model, then report metrics per domain and combined | Separate single-domain models |
| D-028 | 2026-12-10 | Sample Amazon aspect inference only from eligible TRAIN and VAL rows | Keep the held-out sentiment test split untouched | Sampling from all available splits |
| D-029 | 2026-12-10 | Set the full SemEval ATE and APC configs to 8 epochs with patience 2 to match the owner's trained runs | Keep config metadata aligned with the reported runs | Retaining the prior 3-epoch/1-patience values |
| D-030 | 2026-12-10 | Use the existing configurable Amazon TRAIN/VAL input paths with an explicit `amazon_input_format`; default the Colab pipeline to validated slim transformer exports | Avoid uploading the full processed schema while keeping support for local processed Parquet | Requiring source/rating columns in Colab exports |
| D-031 | 2026-12-10 | Micro-batch ABSA inference with 32 ATE texts and 64 APC pairs by default, sort by encoded length, and restore order | Reduce GPU padding and peak activation memory while preserving result ordering | Forwarding an entire review chunk at once |
| D-032 | 2026-12-11 | Persist exact span-and-polarity end-to-end test metrics, counts, and sentence-bootstrap confidence intervals in the configured model run output folder | Keep test results available after Colab VM storage is removed | Relying only on transient console output or MLflow |
| D-033 | 2026-12-11 | Match end-to-end tuples within each sentence row and only then aggregate by domain | Character offsets repeat across unrelated sentences and cannot serve as global keys | Flattening spans into one global set |
| D-034 | 2026-12-11 | Move all checkpointed Torch RNG byte tensors to CPU before restoring generator or CPU/CUDA RNG state | `torch.load(map_location=device)` can map RNG states to CUDA, while RNG restoration APIs require CPU byte tensors | Passing mapped RNG tensors directly to restore APIs |
| D-035 | 2026-12-11 | Use exact span plus polarity as the end-to-end ABSA headline and match tuples row by row before aggregation | Span offsets repeat across sentences; 0.596 was caused by cross-sentence collisions and is superseded by corrected F1 0.71316 | Global span-tuple deduplication |
| D-036 | 2026-12-11 | Treat a 50,000-review Amazon ABSA run as practical on the owner's RTX 3050, with an estimated duration of about 1 h 32 min [UNBACKED: command/date not recorded] | Owner-reported 200- and 400-review timings imply 250 resumable chunks [UNBACKED: command/date not recorded]; the full run remains a projection [UNBACKED] | Extrapolating without recording the smaller measured runs |
| D-037 | 2026-12-11 | Treat the Amazon sample's no-aspect and polarity distribution as a domain-shift quality limitation, not a pipeline bug [UNBACKED: command/date/hardware not recorded] | The 200-review output contains aspects for 168 reviews and reports the polarity counts below [UNBACKED: command/date/hardware not recorded] | Assuming every review must yield an aspect |
| D-038 | 2026-12-12 | Use average-linkage cosine clustering with 0.18 maximum average distance and a 0.18 representative cutoff, capped at 50 members per cluster; flag clusters under 5 mentions as rare and emit diagnostics at 0.20, 0.30, and 0.40 | Reduce single-linkage chaining and expose cluster members and size tradeoffs for review | Unbounded threshold-connected components |
| D-039 | 2026-12-12 | NER PRODUCT and BRAND candidates come from review-text capitalization heuristics; FEATURE candidates come from ABSA terms. Do not use a metadata brand gazetteer because Amazon data has no brand or product-name fields and none will be downloaded. | Respect the available source schema and keep weak candidates reviewable | Metadata-backed gazetteer |
| D-040 | 2026-12-14 | Fit topics only on the seeded negative TRAIN/VAL sample and cache embeddings by ordered review-ID hash; seed UMAP and HDBSCAN | Avoid repeated embedding work while preserving sentiment test isolation | Re-embedding each run; reading sentiment TEST |
| D-041 | 2026-12-15 | Convert Label Studio offsets against exact `data.text` using spaCy's `spacy.blank("en")` tokenizer; trim edge whitespace, contract-snap only within 2 characters, and report/drop unresolved spans after writing outputs | Preserve valid reviews and make every alignment correction auditable without silently accepting large span changes | Stop conversion at first token-alignment error |
| D-042 | 2026-12-15 | Compare NER agreement on both raw and edge-whitespace-trimmed offsets; use exact label-aware matches as the primary score and report span-only and one-to-one IoU overlap diagnostics separately | Distinguish boundary artifacts from label and span disagreements, including weak-label carryover | Relying on one exact F1 score |
Paired bootstrap, DistilBERT vs baseline (seed 42 [UNBACKED: comparison JSONs omit seed], 1000 resamples, same review IDs). Test (n=41,176): 0.6938 to 0.7200, difference +0.0262, 95% CI [0.0197, 0.0329]. Gold (n=300, human labels): 0.6670 to 0.7781, difference +0.1111, 95% CI [0.0558, 0.1704]. These metric values match `comparison_distilbert_test.json` and `comparison_distilbert_gold.json` respectively. Both exclude zero. The test gain is below the 5-pt PRD target. Gold is a single-annotator, class-balanced sample, so treat the large gold gap as suggestive; gold and test metrics are not independent because the gold subset came from test.
- ABSA end-to-end headline: exact span plus polarity, row-scoped matching. Corrected test result: 1,758 gold, 1,784 predicted, 1,263 true positives; precision 0.70796, recall 0.71843, F1 0.71316; sentence-bootstrap 95% CI [0.6887, 0.7354]. The earlier F1 0.596 is superseded because global tuple matching collapsed repeated offsets across different sentences.
- Owner-reported RTX 3050 6GB Amazon ABSA inference timings [UNBACKED: command/date not recorded]: 200 reviews in 30.1 s; 400 reviews in 52.2 s total, including about 8 s one-time model load, with 22.1 s per additional 200-review chunk. CPU baseline: 200 reviews in 157 s. A 50,000-review run is projected at about 1 h 32 min across 250 chunks [UNBACKED]; it has not been measured end to end.
-Amazon aspect precision (100 random unique (review, term) triples, single annotator; correct = real product aspect AND polarity matches the reviewer): 68/100 = 0.680, Wilson 95% CI [0.583, 0.763]; Electronics 0.758, Beauty 0.647, Home & Kitchen 0.636 (n=33-34 each, intervals overlap). Precision does not increase with model confidence (bands 0-0.6: 0.85, 0.6-0.8: 0.70, 0.8-0.9: 0.56, 0.9-1.0: 0.625; n=18-32), so no confidence cutoff is applied. Precision by polarity: neg 0.667 (n=9), neu 0.674 (n=43), pos 0.688 (n=48).
- 2026-12-15 NER converter alignment repair was checked with synthetic spans covering edge whitespace, token contraction, punctuation, unresolved spans, emoji, and a newline. Full local checks: Ruff passed; format check reported 97 files already formatted; mypy passed on 37 source files; pytest passed 123 tests with one existing MLflow SQLAlchemy deprecation warning. No real Label Studio export was processed in this workspace.
- 2026-12-15 NER agreement diagnostics passed synthetic coverage for whitespace trimming, label mismatch, boundary mismatch, pass-only entities, weak-label counts, JSON format reporting, and diagnostics output. Ruff passed; format check reported 97 files already formatted; mypy passed on 37 source files; pytest passed 124 tests with one existing MLflow SQLAlchemy deprecation warning. The owner's 30-review agreement result was not recomputed here.
- NER (Phase 3B), final labels. 300 reviews (train 150 / dev 50 / test 100), single annotator; test entities PRODUCT 64, BRAND 21, FEATURE 165. Test read once per variant after the label fixes. Rules-only (accept all heuristic suggestions): micro-F1 0.287 (95% CI 0.180-0.397); per-label F1 PRODUCT 0.333, BRAND 0.262, FEATURE 0.280. spaCy blank-en NER, 5 seeds: micro-F1 0.237 ± 0.021; best-dev seed 71: 0.225 (CI 0.174-0.275). BERT-base token classification, 5 seeds, RTX 3050: micro-F1 0.315 ± 0.022, relaxed-overlap F1 0.391 ± 0.015, per-label F1 (seed mean) PRODUCT 0.274, BRAND 0.244, FEATURE 0.338; best-dev seed 29: 0.349 (CI 0.289-0.416). Headline = seed mean. Transformer vs rules-only not established (intervals overlap). Pre-fix rules baseline scored 0.424 because BRAND gold labels were mostly unreviewed heuristic output (80 of about 142 BRAND spans removed in manual review). Annotation agreement (2 passes, 30 reviews, before BRAND cleanup): label-aware exact F1 0.439, overlap F1 0.503. MLflow test runs: rules 4733fa0fd9504d87a97e4b35626d5980, spaCy 7aa9106d07a64272a7601aca2992d1a5, transformer cbf5d0cc6b3d48d9874d76ec8ca26b7a.
- Topics (Phase 3C), first real run. 30,000 negative train/val reviews, 19 topics, outlier share 0.428, topic diversity 0.379, 0 test reviews; keywords dominated by stopwords, topics largely product types; c_v skipped (gensim not installed). To be re-run after keyword fix.
- Topics, re-run (Phase 3C). 30,000 negative train/val reviews, nr_topics 20, stopword-filtered keywords; outlier share 0.428 before reduction, 0.046 after (11,459 reassigned), topic diversity 0.847; 0 test reviews. Hand check (blind, 10 reviews for each of 19 topics, one blank row, single annotator, criterion "same complaint theme"): 75/189 = 40% fit, only topics 0 and 8 at 80%; topics 4 and 12 are product mixtures; topic 13 is a coherent product type (bedding) with varied complaints. Topics are exploratory product-type groups, not complaint themes. Complaint view comes from ABSA aspects (aspect_summary.parquet): price 904 negative mentions of 4,521 (20%), battery highest negative share (27%). min_topic_size 15 and 30 gave identical results because nr_topics=20 forced a merge; with nr_topics unset, 10/20/40 gave 287/155/93 topics.
- NER paired bootstrap (test, 1,000 review resamples, seed 42; transformer minus rules). Seeds 13/29/42/71/101: +0.024, +0.062, +0.035, +0.026, -0.008; every 95% interval includes zero (about ±0.14). The transformer's advantage over rules-only is not established.
- API (Phase 3, built). FastAPI service (/analyze, /batch, /health, /models): DistilBERT sentiment, ABSA aspects, optional NER; models load once at startup. Benchmark by Antigravity on the owner's laptop (RTX 3050 6 GB), 50 sequential /analyze calls on validation reviews of varied length, one run: GPU p50 72.7 ms, p95 250 ms; CPU p50 250.7 ms, p95 2,296.8 ms; /batch of 100 reviews on GPU 5.6 s; startup 20.8 s (GPU) and 23.5 s (CPU). PRD target of p95 < 500 ms on CPU not met, met on GPU. Dependent mostly on aspects per review (one APC forward each). NER weights are saved per seed under
- models/ner/transformer/seed_<n>/best_model; the API's NER option was not exercised in this run.
- Dashboard (Phase 4). Streamlit app, five pages (Overview, Aspects, Topics, Try it, Models) built on train+val-only aggregates in data/insights/dashboard/ (sentiment by category 9 rows, monthly trend 1,900 rows, aspect summary 1,254 rows, aspect examples 1,435, topic summary 20, topic examples 100); every Models-page number is read from docs/results/. Verified by Antigravity with Streamlit's test harness against the live API; browser check by the owner pending.
- API with NER enabled (seed-29 checkpoint, owner's RTX 3050, 30 sequential calls on validation reviews, one run): p50 56.3 ms, p95 93.7 ms; GPU memory 2,336 MiB vs 1,886 MiB without NER. Entities returned included opinion phrases ("great", "Easy to install") as FEATURE, consistent with the annotation-style disagreement between the two passes.

## 4. Environment

| Item | Value |
|------|-------|
| Python | 3.11.9 (`.python-version`: 3.11; `requires-python`: `==3.11.*`) |
| Package manager | pip + repository-local venv (`.venv`) |
| Local hardware | Windows, CPU only (owner-reported) |
| GPU for training | Colab / Kaggle (note sessions, limits) |
| MLflow URI | `sqlite:///mlflow.db` |
| Key libs | setuptools 80.9.0 (build); pandas 3.1.2, pyarrow 26.0.1, scikit-learn 1.9.1, PyYAML 6.0.4, pydantic 2.14.4, pydantic-settings 2.16.4, mlflow 3.18.0; `datasets==5.2.0`, `langdetect==1.0.9`, `emoji==2.16.0`, NLTK (unversioned, not installed here), matplotlib 3.11.2 |

Pinned optional groups from `pyproject.toml`: transformers 5.26.0, torch 2.15.0, datasets 5.2.0, spaCy 3.8.18, BERTopic 0.17.4, sentence-transformers 6.3.0, seqeval 1.2.2; FastAPI 0.165.2, uvicorn 0.55.0, Streamlit 1.68.0, Plotly 7.2.0; pytest 9.2.0, pytest-cov 7.0.0, Ruff 0.17.6, mypy 2.4.1, pre-commit 4.7.0. `types-PyYAML` is listed without a version pin.

## 5. Data Notes

| Dataset | Categories / splits | Size used | License | Notes |
|---------|--------------------|-----------|---------|-------|
| Amazon Reviews 2023 | Electronics 136,082; Home_and_Kitchen 136,230; Beauty_and_Personal_Care 138,334 [UNBACKED: no source file in docs/results] | 410,646 cleaned [UNBACKED: no source file in docs/results] | Not verified | Only source with rating-derived sentiment labels |
| SemEval-2014 Task 4 | Laptops 3,676; Restaurants 3,674 [UNBACKED: no source file in docs/results] | 7,350 cleaned [UNBACKED: no source file in docs/results] | Not verified | Official source splits preserved; labels null in canonical table |
| Twitter Customer Support | Customer support | 44,656 cleaned [UNBACKED: no source file in docs/results] | Not verified | Labels null in canonical table; assigned to test |

- **Label mapping:** 1-2 neg, 3 neu, 4-5 pos
- **Pipeline rows:** 507,686 ingested; 462,652 cleaned [UNBACKED: no source file in docs/results]
- **Split rows:** train 334,292; val 40,978; test 87,382 [UNBACKED: no source file in docs/results]. Overall ratios differ from 80/10/10 because SemEval official split membership and Twitter's test assignment are preserved.
- **Amazon label shares:** positive ~0.806, negative ~0.113, neutral ~0.080 (among labeled rows) [UNBACKED: no source file in docs/results]
- **Split manifest SHA-256:** `2d9cb67a8abeaf35cbc4ea0c96434c5d0f3d4316cd59411e4d33796bfa3621b0`
- **Pipeline:** full ingest, clean, and split ran locally on real data (owner-reported; UNBACKED here: no run artifact in docs/results)
- **Label audit:** Amazon labels match rating mapping; all SemEval and Twitter labels are null. Eligible sentiment counts: Amazon train 328,492, val 40,978, test 41,176 [UNBACKED: no source file in docs/results].
- **Known data issues:** SemEval sentence and Twitter conversation grouping keys are proxies, not actual product IDs; SemEval aspect annotations remain only in untouched XML; dataset licenses remain unverified.
- **EDA:** neutrals have longer mean text (76.31 tokens) than negatives (60.24) and positives (61.97); normalized exact duplicates are 0.23%; 1.37% of cleaned rows have three or fewer tokens. The 25-negative-term screen flags 25.86% of 4/5-star Amazon reviews as candidates for human review; this is a keyword proxy, not verified label disagreement. Near-duplicate estimate was 0/500 at cosine >=0.95 and is sample-limited. These figures are UNBACKED by files in `docs/results/`. See `docs/eda_findings.md`.
- Gold subset (n=300, single annotator, class-balanced by derived label): rating-derived labels agree with human labels on 76.3% of rows (backed by `sentiment-distilbert/metrics_gold.json:rating_human_agreement`, 0.7633). Baseline/rating-derived macro-F1 0.765, 95% CI 0.720-0.808, and per-class F1 neg 0.778, neu 0.657, pos 0.860 are UNBACKED by files in `docs/results/`. Neutral is the least reliable.
- **Sentiment baseline (Amazon, eligible rows). Val macro-F1**: LogReg C=0.1/1/10 = 0.658/0.668/0.647 and LinearSVC C=1/10 = 0.666/0.632 are UNBACKED by files in `docs/results/`; selected LinearSVC C=0.1 validation macro-F1 0.6899 is backed by `sentiment-baseline/best_params.json:validation_macro_f1` (0.6898665). Test macro-F1 0.6938 is backed by `sentiment-baseline/comparison_distilbert_test.json:first_macro_f1` (0.693824); its individual 95% CI 0.6876-0.7009, accuracy 0.876, and majority-class accuracy 0.807 are UNBACKED by files in `docs/results/`. Gold (n=300): agreement 76.3% is backed by `sentiment-distilbert/metrics_gold.json:rating_human_agreement` (0.7633); macro-F1 0.765 and its CI 0.720-0.808 are UNBACKED. The claim that disagreement is almost entirely at the neutral boundary is UNBACKED by these files.
- **Transformer export:** `data/export/{train,val,test}.parquet` and `gold_sentiment.csv` are present locally. The train, validation, and test file hashes match the DistilBERT `run_summary.json`.
- **Transformer results:** DistilBERT was trained and evaluated; its test metrics, validation selection, and MLflow IDs are in Section 6. The saved run is DistilBERT only; RoBERTa training/evaluation is not recorded.
- Sentiment, DistilBERT (distilbert-base-uncased, max_length 128, class-weighted CE, lr 2e-5, bs 32, best epoch 2 of 3, early stopping). Val macro-F1 0.7211. Test macro-F1 0.7200 (95% CI 0.7140-0.7259), accuracy 0.8653, ECE 0.033; per-class F1 neg 0.752 / neu 0.468 / pos 0.941. Gold (n=300): macro-F1 0.778 (CI 0.728-0.825), model/human agreement 77.7% vs 76.3% rating/human agreement. These are backed by the DistilBERT run summary and `metrics_{test,gold}.json`. Baseline test macro-F1 0.6938 and paired gain +2.6 pts are backed by `comparison_distilbert_test.json`; below the 5-pt PRD target. Neutral precision 0.355 is backed by the test classification report. Ablation on a 20k subsample, 1 epoch (weights on 0.650 vs off 0.605 validation macro-F1) is UNBACKED by files in `docs/results/`. Best epoch 2 of 3 and Colab T4 are in the run summary.
- **ABSA:** SemEval preparation, ATE/APC training, official test evaluation, and corrected row-scoped end-to-end evaluation are backed by files in Section 6. The owner reports that Amazon sample inference and aspect normalization ran; Amazon aspect precision remains pending human review labels in `human_ok`. Owner-reported Amazon timing and quality figures remain unbacked here because command/date/hardware are not recorded alongside them. Manual cluster corrections via `configs/aspect_overrides.csv` remain to be reviewed and applied.

## 6. Results Log

Record **real numbers only**. Include run ID so every claim is traceable.

### Sentiment

| Date (SQLite record) | Model | Config | Macro-F1 | Acc | 95% CI | MLflow run ID | Notes |
|----------------------|-------|--------|----------|-----|--------|---------------|-------|
| 2026-12-08 | Amazon sentiment baseline | TF-IDF + LinearSVC, C=0.1 | 0.6938 | 0.876 [UNBACKED] | [0.6876, 0.7009] [UNBACKED] | `f8c7e20481d844249994f71419d0cbf8` | Macro-F1 matches `sentiment-baseline/comparison_distilbert_test.json:first_macro_f1`; this archive has no baseline accuracy or single-model CI file. |
| 2026-12-10 | DistilBERT (`distilbert-base-uncased`) | Best epoch 2 of 3 | 0.7200 | 0.8653 | [0.7140, 0.7259] | `b00ef50600be498eb5510cb3cb8f6e75` | Saved training run ID `62a2a344bbc44bb8955f86185535e991`; val macro-F1 0.7211; ECE 0.033; per-class test F1 neg 0.752 / neu 0.468 / pos 0.941; gain +2.6 pts, below the 5-pt target; neutral precision 0.36. |

### ABSA

| Date (SQLite record) | Task | Metric | Value | Run ID |
|----------------------|------|--------|-------|--------|
| 2026-12-10 | ATE | Exact-span P/R/F1; 95% CI | 0.8576 / 0.8557 / 0.8567; [0.8394, 0.8737] | `bb71ae21c14946e2a3c964a654e40a5a` (saved training run `cf132b20beba42acbaeb6ec2e949a30e`) |
| 2026-12-10 | ATE | Overlap F1; laptops / restaurants exact F1 | 0.9194; 0.8062 / 0.8854 | `bb71ae21c14946e2a3c964a654e40a5a` |
| 2026-12-10 | APC | Accuracy / macro-F1; 95% CI | 0.8259 / 0.7686; [0.7460, 0.7905] | `b389e1150da7402b96a04a6cff109c3b` (saved training run `16c2491feab24349a706901126fe1975`) |
| 2026-12-10 | APC | Test n; domain accuracy; per-class F1 | 1,758, 30 conflicts dropped; laptops 0.795 / restaurants 0.844; pos 0.908 / neu 0.628 / neg 0.770 | `b389e1150da7402b96a04a6cff109c3b` |
| 2026-12-11 | End-to-end exact span + polarity | Gold / predicted / TP; P/R/F1; sentence-bootstrap 95% CI | 1,758 / 1,784 / 1,263; 0.70796 / 0.71843 / 0.71316; [0.6887, 0.7354] | `ed5a85d958e04fbf9ce9b0f8d92b7f55` |
| 2026-12-11 | End-to-end exact span + polarity | Sentences; laptops / restaurants F1 | 1,600; 0.6427 / 0.7530 | `ed5a85d958e04fbf9ce9b0f8d92b7f55` |

### NER (gold test)

| Date | Variant | Metric | Value | MLflow run ID |
|------|---------|--------|-------|---------------|
| 2026-12-15 | Rules-only weak suggestions | Test micro F1; 95% review-bootstrap CI; macro F1 | 0.4235; [0.3183, 0.5256]; 0.4494 | 4240ebff7db64cd5b37aa4bee2e01146 |
| 2026-12-15 | Rules-only weak suggestions | BRAND / PRODUCT / FEATURE F1 | 0.7304 / 0.3377 / 0.2800 | 4240ebff7db64cd5b37aa4bee2e01146 |
| 2026-12-15 | spaCy NER, five seeds | Dev micro F1 mean ± std; macro F1 mean ± std | 0.2482 ± 0.0105; 0.2463 ± 0.0137 | per-seed runs below |
| 2026-12-15 | spaCy NER, five seeds | Test micro F1 mean ± std; macro F1 mean ± std | 0.2614 ± 0.0120; 0.2882 ± 0.0090 | ce620571c75545eca49d45bec8da693f |
| 2026-12-15 | spaCy NER, five seeds | Test PRODUCT / BRAND / FEATURE F1 mean ± std | 0.1075 ± 0.0279 / 0.5146 ± 0.0473 / 0.2424 ± 0.0212 | ce620571c75545eca49d45bec8da693f |

spaCy development seed runs: 13 `970bbaabd65741a6a08150025a156ce7`; 29 `8e7b91500b8f434390ce4158fbb4529f`; 42 `5aaf13b4adc2404fa82336b0bd77e276`; 71 `9372afeb4c524b07b61979b4357ff237`; 101 `ebfbc3b8bce646f9ad7a051d099286fe`. Best dev seed: 71. The local transformer variant was skipped because bert-base-uncased is not cached; no test data was read for that variant.

### Topics

No completed topic-model runs.

### Serving

| Date | Workload | Measured or projected time | Hardware | MLflow run ID / source |
|------|----------|----------------------------|----------|------------------------|
| unknown | Amazon ABSA inference, 200 reviews [UNBACKED: command/date absent] | 30.1 s total [UNBACKED] | RTX 3050 6GB | unknown; command/date absent; owner-reported |
| unknown | Amazon ABSA inference, 400 reviews [UNBACKED: command/date absent] | 52.2 s total; about 8 s initial model load and 22.1 s per additional 200-review chunk [UNBACKED] | RTX 3050 6GB | unknown; command/date absent; owner-reported |
| unknown | Amazon ABSA CPU baseline, 200 reviews [UNBACKED: command/date absent] | 157 s total [UNBACKED] | CPU | unknown; command/date absent; owner-reported |
| unknown | Amazon ABSA inference, 50,000 reviews [UNBACKED projection] | about 1 h 32 min projected; 250 resumable chunks [UNBACKED] | RTX 3050 6GB | unknown; command/date absent; projection from owner-reported measurements, not a completed run |

## 7. Lessons Learned and Gotchas

Append as you go. Examples of the kind of entry to write:
- `YYYY-MM-DD`: What failed, why, and the fix.
- `2026-12-18`: Owner-measured on RTX 3050 6 GB (`torch 2.15.0+cu132`): `HF_HUB_OFFLINE=1` cut the NER smoke run (`configs/ner_transformer_smoke.yaml`) from 116 s to 62 s by avoiding hub network lookups; 20 BERT training steps at batch 4 x 128 tokens took 1.8 s on GPU vs 30.6 s on CPU; low GPU utilization is normal for batch-4 training.
- `2026-12-07`: The project owner verified Windows with Python 3.11.9, five passing tests, and clean Ruff/mypy checks. In this Codex sandbox, Ruff and pytest commands are unavailable, while `mypy src` exits 1 without output; `tasks.ps1` parses, its Phase stubs exit 0, Python sources compile, and `pyproject.toml` parses.
- `2026-12-08`: The project owner reports that ingest, clean, and split completed locally on real data. The supplied split manifest SHA-256 is `2d9cb67a8abeaf35cbc4ea0c96434c5d0f3d4316cd59411e4d33796bfa3621b0`; row counts and class balance remain unfilled.
- `2026-12-08`: Phase 1B verification: Ruff check passed; Ruff format check reported 57 files already formatted; mypy passed on 28 source files (with the existing unused-optional-override note); pytest reported 47 passed and one upstream MLflow/SQLAlchemy deprecation warning. The real-data label audit passed; EDA figures/findings and the 300-row gold TODO CSV were generated. Baseline and preprocessing training were not run; the test set was not opened by the baseline CLI.
- `2026-12-08`: NLTK and the spaCy `en_core_web_sm` model are absent in this environment. The preprocessing study will require NLTK for stemming and will skip the lemmatized variant unless the model is present; no download was attempted.
- `2026-12-09`: Phase 2A transformer/export/comparison/import code, configs, tests, and Colab/Kaggle docs added. No pretrained weights, network, or project transformer training run was used. The optional local integration test used a randomly initialized tiny BERT only, and verified overfit on 32 synthetic rows plus checkpoint resume.
- `2026-12-09`: Phase 2A verification in the repository Python 3.11.9 venv: `ruff check .` passed; `ruff format --check .` reported 67 files already formatted; `mypy src` passed on 30 source files (with the existing unused-optional-override note); `pytest -q` reported 56 passed and one upstream MLflow/SQLAlchemy deprecation warning. No dependency install or network command was run.
- `2026-12-10`: Phase 2B synthetic-only verification in the repository Python 3.11.9 venv: Ruff passed; format check reported 80 files already formatted; mypy passed on 35 source files (with the existing unused-optional-override note); pytest reported 68 passed and one upstream MLflow/SQLAlchemy deprecation warning. No ABSA training, real SemEval preparation/evaluation, Amazon inference, network command, or dependency installation was run.
- `2026-12-10`: Added required MLflow settings to the ABSA pipeline config and routed pipeline MLflow reads through the shared required-key helper; full ATE/APC configs now use 8 epochs and patience 2 per owner-reported trained settings. The CLI config contract test covers every active CLI YAML and classifies placeholder YAMLs; offline checks: Ruff passed, format check reported 81 files already formatted, mypy passed on 35 source files (existing unused-override note), and pytest reported 82 passed with one upstream MLflow/SQLAlchemy deprecation warning. No network or training command was run.
- `2026-12-10`: Amazon ABSA inference now accepts validated slim TRAIN/VAL exports as well as the full processed schema; config defaults point at `data/export/train.parquet` and `val.parquet`. Added tests that load those columns and prove the application path does not need a TEST file. No real Amazon inference or network access was run.
- `2026-12-10`: Amazon export-input verification in the repository venv: Ruff passed, format check reported 81 files already formatted, mypy passed on 35 source files (existing unused-override note), and pytest reported 84 passed with one upstream MLflow/SQLAlchemy deprecation warning. No network access or inference run was used.
- `2026-12-10`: Added configurable ATE/APC inference micro-batches with length sorting, original-order restoration, and `torch.inference_mode()` for both forwards. Tiny random-BERT outputs matched for batch sizes 1 and 7 within 1e-6; both forward hooks confirmed inference mode. Offline checks: Ruff passed, format check reported 81 files already formatted, mypy passed on 35 source files (existing unused-override note), and pytest reported 85 passed with one upstream MLflow/SQLAlchemy deprecation warning. No network or GPU inference was run.
- `2026-12-11`: End-to-end SemEval TEST evaluation now logs precision/recall/F1, writes counts and sentence-bootstrap confidence intervals to `metrics_test.json`, and reports point metrics in the console; `model_run_output_dir` can point to persistent Drive. The stub-pipeline test passed. Full offline checks: `ruff check .` passed; `ruff format --check .` found the unrelated existing formatting issue in `scripts/inspect_aspects.py`; mypy passed on 35 source files (unused optional-override note); pytest had 83 passed and 3 BERT tests failed because installed torchvision raises `RuntimeError: operator torchvision::nms does not exist` during Transformers import. No network command was run.
- `2026-12-11`: Investigated the 1,246 combined gold count. Raw/local prepared test data has 1,788 kept terms (654 laptops, 1,134 restaurants), including 30 conflicts (16/14), leaving 1,758. There are 1,600 test sentences (800 per domain), no raw sentence-ID overlap, and parser IDs are domain-prefixed. A global set of `(start,end,polarity)` has exactly 1,246 unique tuples, collapsing 512 cross-sentence repeats; matching must be row-scoped. Added a two-domain colliding-ID regression test and per-domain count/sentence logging. A real local model rerun was blocked by the installed torchvision/Transformers import error; no network was used.
- `2026-12-11`: Fixed resume checkpoint restoration to move DataLoader, Torch CPU, and saved CUDA RNG tensors back to CPU before calling RNG restore APIs; ATE/APC resume paths already moved the CPU RNG state but now also normalize CUDA RNG states. Added a CPU regression test simulating device-mapped RNG state. The existing tiny-BERT resume test runs on whichever device PyTorch selects, including CUDA when available.
- `2026-12-11`: Checkpoint fix verification: `ruff check .` passed; `ruff format --check .` reported 84 files already formatted; `mypy src` passed on 35 files with the existing unused-override note; the new CPU RNG regression passed. Full `pytest -q` reported 87 passed and one failure: the tiny-BERT integration test stopped before resume because its overfit score was 0.569 against the 0.95 threshold [verification outputs are not archived in `docs/results/`]. The isolated test reproduced the same failure. No network or installs were used.
- `2026-12-11`: `test_tiny_bert_overfits_and_resume_restores_checkpoint` failed only in the full suite (87 passed, 1 failed), but passed alone. Cause: the test builds the tiny model before `train_transformer` calls `set_seed`, so model init came from whatever global Torch RNG state earlier tests left behind. With no seed before init the run reached only 0.569 val macro-F1 after 100 epochs; with `set_seed(13)` before init it reaches 1.0. Probe over seeds 13, 42, 0, 1 all reached 1.0. These numeric verification results are UNBACKED by files in `docs/results/`. Fix: the test now calls `set_seed(13)` before both tiny-model constructions. Full suite then reported 88 passed; ruff check, ruff format check (84 files) and mypy (35 files) passed.
- `2026-12-07`: Phase 1A synthetic tests cover cleaning, label mapping, canonical schema validation, group leakage, ratios, determinism, and manifest hashing. The dataset loader fallback contracts are in `docs/data_ingestion.md`.
- `2026-12-07`: Phase 1A verification in the repository Python 3.11.9 venv: Ruff check and format check passed; mypy passed with an unused-override note; pytest reported 31 passed and one upstream MLflow/SQLAlchemy deprecation warning. All three module `--help` commands, all six config YAML parses/SQLite URI checks, docker-compose YAML parsing, and PowerShell syntax parsing passed.
- `2026-12-11`: Synced Phase 1/2 completion, current Phase 3 handoff, model cards, and results tables to the newest FINISHED SQLite MLflow runs and saved summaries. The 200/400-review RTX 3050 timing and Amazon quality figures are UNBACKED here because command and date were not recorded alongside them; the 50,000-review duration is an UNBACKED projection. Removed the NUL-corrupted README tail. Documentation-only verification: `ruff check .` passed; `ruff format --check .` reported 86 files already formatted; `mypy src` passed on 35 source files (existing unused-override note); `pytest -q` reported 88 passed and one upstream MLflow/SQLAlchemy deprecation warning. No network or code/config/test changes.
- `2026-12-12`: Routed Parquet and CSV result writes through a same-directory temporary file and replace-after-success helper; a simulated mid-write failure confirms an existing result survives and the temporary file is cleaned up. Verification: `ruff check .` passed; `ruff format --check .` reported 92 files already formatted; `mypy src` passed on 36 source files (existing unused-override note); `pytest -q` reported 97 passed and one upstream MLflow/SQLAlchemy deprecation warning. No network or installs.
- `2026-12-12`: Added aspect-normalization CSV overrides for merge, split, and drop; dropped mentions remain recorded with `is_dropped`, and the output includes `canonical_aspect_final` plus per-rule changed term/mention counts. Tests cover all actions, repeat application, and conflicting rules. Verification: Ruff passed; format check reported 92 files already formatted; mypy passed on 36 source files (existing unused-override note); pytest reported 99 passed and one upstream MLflow/SQLAlchemy deprecation warning. No network or installs.
- `2026-12-12`: Inspected the existing 143,900-row normalized artifact before changes: 22,389 canonical groups; the largest were scent (14,421 mentions / 1,522 members) and cable (6,136 / 722). Added punctuation/low-quality term flags, configurable generic terms, rare flags, average-linkage clustering with representative-distance and size guards, count-sorted cluster summaries, and per-cluster diagnostics for configured thresholds. Synthetic verification only; the real embedding pipeline was not rerun. Final checks: Ruff passed; format check reported 92 files already formatted; mypy passed on 36 source files (existing unused-override note); pytest reported 104 passed and one upstream MLflow/SQLAlchemy deprecation warning. No network or installs.
- `2026-12-14`: NER conversion now excludes cancelled and unannotated tasks, ignores predictions as labels, reports task counts, counts exact unchanged weak suggestions by label/split, selects the configured 100-review NER test partition before applying the 3:1 train/dev split, and warns for test labels below the configured 30-entity threshold. Added seeded 30-review reannotation export with a label-free import and matching first-pass annotations. Synthetic-only verification: Ruff passed; format check reported 95 files already formatted; mypy passed on 37 source files (existing unused-override note); `pytest -q` reported 115 passed and one upstream MLflow/SQLAlchemy deprecation warning. No network or installs.
- `2026-12-14`: Added Phase 3C topic modeling code and `topic_review_sample.py`. Sampling reads only train/val exports, keeps rating-derived `neg`, filters short texts, and balances categories; embeddings are batch-encoded and cached by ordered input IDs. The pipeline configures seeded UMAP/HDBSCAN/BERTopic, topic reduction, outlier/diversity/coherence reporting, grid diagnostics, and atomic outputs. The blind review CSV contains only topic IDs and reviews, with no keywords. Synthetic tests cover the sampler, schemas, cache reuse, review samples, and `transform` assignment. No real fit/download was run; `gensim` is not installed in this environment. Verification: Ruff passed; format check reported 97 files already formatted; mypy passed on 37 source files (existing unused-override note); `pytest -q` reported 121 passed and one upstream MLflow/SQLAlchemy deprecation warning. No network or installs.
- `2026-12-15`: Fixed NER export conversion to ignore export `predictions` and compare human spans with the original Label Studio import, matching by review ID then task ID and marking unmatched entities as weak-unknown. Conversion selects the latest non-cancelled annotation, reports converted/skipped/ignored counts and key usage, and warns/reduces the test partition when fewer than 150 reviews are completed. Synthetic Label Studio-shape tests cover integer/dict/missing predictions, skipped and cancelled work, multiple annotations, weak matches, split sizing, and reannotation. Full verification: Ruff passed; format check reported 97 files already formatted; mypy passed on 37 source files (existing unused-override note); `pytest -q` reported 122 passed and one upstream MLflow/SQLAlchemy deprecation warning. No real export was run; no network or installs.
- `2026-12-15`: The initial spaCy NER early-stopping settings stopped before the model emitted entities. Training loss decreased and dev predictions began appearing after several epochs, so the configured maximum was raised to 30 and patience to 8. Five final seeds trained on CPU; their test evaluation ran only after dev selection. The transformer checkpoint was unavailable locally and was not downloaded.
- `2026-12-15`: Phase 3B NER evaluation uses the current DocBins, reports rules-only and five-seed spaCy results in Section 6, and records test metrics/predictions/error analysis only under explicit `--eval-test`. The transformer path is local-cache-only and skipped because bert-base-uncased is absent. Verification: Ruff passed; format check reported 100 files already formatted; mypy passed on 38 source files; pytest reported 134 passed with one MLflow/SQLAlchemy deprecation warning. No dependency installation or network command was run.
- `2026-12-12`: Closed out Phase 2 in `PHASES.md`; carryovers are manual aspect-cluster corrections, Amazon aspect precision after human labels, and the 100-example sentiment error analysis. RoBERTa and multi-seed runs remain optional. Added configurable edge function-word stripping after existing aspect term cleaning, with cleaning-report counts and synthetic examples. Implemented Phase 3A NER data preparation: TRAIN/VAL-only seeded balanced sampling excluding sentiment gold IDs, weak Label Studio suggestions, review-ID-disjoint DocBin conversion/data card, and exact entity agreement helper. Removed the metadata-gazetteer proposal because Amazon contains no brand/product-name metadata. No real annotation sample was generated and no training/model code was added. Verification: `ruff check .` passed; `ruff format --check .` reported 95 files already formatted; `mypy src` passed on 37 source files (with existing unused-override note); `pytest -q` reported 114 passed and one upstream MLflow/SQLAlchemy deprecation warning. No network or installs.

## 8. Open Questions

- [ ] Which 2-3 Amazon categories to use?
- [ ] Keep neutral class or collapse to binary for the headline metric?
- [ ] Publish a Hugging Face Space demo?

## 9. Glossary

| Term | Meaning |
|------|---------|
| ABSA | Aspect-Based Sentiment Analysis |
| ATE | Aspect Term Extraction |
| APC | Aspect Polarity Classification |
| BIO | Begin-Inside-Outside tagging scheme |
| ECE | Expected Calibration Error |
| c_v | Topic coherence measure |
| Gold set | Human-verified labeled evaluation subset |
| Weak labels | Automatically generated, noisy labels (e.g., from rules) |

## 10. Session Handoff Template

Copy to the top of this file's Section 2 at the end of each session:

```
Session date:
Done:
In progress (file/function):
Next 3 steps:
Gotchas for next session:
```
