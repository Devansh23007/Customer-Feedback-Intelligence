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
| Current phase | Phase 2B: ABSA implementation complete; training and evaluation pending |
| Last completed task | ABSA XML preparation, ATE/APC training and evaluation code, inference pipeline, normalization, tests, and docs |
| Next task | Export SemEval train/val and gold test locally, then run ABSA smoke configs on Colab before full training |
| Blockers | ABSA model training/evaluation requires a remote GPU; no ABSA training or real-data evaluation was run in this workspace |
| Last updated | 2026-12-10 |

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
| D-017 | 2026-12-08 | The 300-review gold subset is sampled from eligible Amazon TEST rows, 100 per rating-derived class | Oversample negative and neutral examples for manual review; keep the subset separate from headline test metrics | Sampling proportional to the naturally imbalanced label distribution |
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
Paired bootstrap, DistilBERT vs baseline (seed 42, 1000 resamples, same review IDs). Test (n=41,176): 0.6938 to 0.7200, difference +0.0262, 95% CI [0.0197, 0.0329]. Gold (n=300, human labels): 0.6670 to 0.7781, difference +0.1111, 95% CI [0.0558, 0.1704]. Both exclude zero. The test gain is below the 5-pt PRD target. Gold is a single-annotator, class-balanced sample, so treat the large gold gap as suggestive.
- ABSA, SemEval-2014 Task 4, test (read once per model; bert-base-uncased, joint laptops+restaurants, single seed). ATE: exact F1 0.8567 (CI 0.8394-0.8737), overlap F1 0.9194; laptops 0.8062, restaurants 0.8854. APC (gold terms, conflict dropped, n=1,758): accuracy 0.8259, macro-F1 0.7686 (CI 0.7460-0.7905); per-class F1 pos 0.908 / neu 0.628 / neg 0.770; laptops acc 0.795, restaurants acc 0.844. Validation: ATE best epoch 6 (exact F1 0.838), APC best epoch 3 (macro-F1 0.702, acc 0.740). Training time on a Colab T4: ATE 423 s, APC 260 s. End-to-end: TBD.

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
| Amazon Reviews 2023 | Electronics 136,082; Home_and_Kitchen 136,230; Beauty_and_Personal_Care 138,334 | 410,646 cleaned | Not verified | Only source with rating-derived sentiment labels |
| SemEval-2014 Task 4 | Laptops 3,676; Restaurants 3,674 | 7,350 cleaned | Not verified | Official source splits preserved; labels null in canonical table |
| Twitter Customer Support | Customer support | 44,656 cleaned | Not verified | Labels null in canonical table; assigned to test |

- **Label mapping:** 1-2 neg, 3 neu, 4-5 pos
- **Pipeline rows:** 507,686 ingested; 462,652 cleaned
- **Split rows:** train 334,292; val 40,978; test 87,382. Overall ratios differ from 80/10/10 because SemEval official split membership and Twitter's test assignment are preserved.
- **Amazon label shares:** positive ~0.806, negative ~0.113, neutral ~0.080 (among labeled rows)
- **Split manifest SHA-256:** `2d9cb67a8abeaf35cbc4ea0c96434c5d0f3d4316cd59411e4d33796bfa3621b0`
- **Pipeline:** full ingest, clean, and split ran locally on real data (owner-reported)
- **Label audit:** Amazon labels match rating mapping; all SemEval and Twitter labels are null. Eligible sentiment counts: Amazon train 328,492, val 40,978, test 41,176.
- **Known data issues:** SemEval sentence and Twitter conversation grouping keys are proxies, not actual product IDs; SemEval aspect annotations remain only in untouched XML; dataset licenses remain unverified.
- **EDA:** neutrals have longer mean text (76.31 tokens) than negatives (60.24) and positives (61.97); normalized exact duplicates are 0.23%; 1.37% of cleaned rows have three or fewer tokens. The 25-negative-term screen flags 25.86% of 4/5-star Amazon reviews as candidates for human review; this is a keyword proxy, not verified label disagreement. Near-duplicate estimate was 0/500 at cosine >=0.95 and is sample-limited. See `docs/eda_findings.md`.
- Gold subset (n=300, single annotator, class-balanced by derived label): rating-derived labels agree with human labels on 76.3% of rows (macro-F1 0.765, 95% CI 0.720-0.808). Per-class F1: neg 0.778, neu 0.657, pos 0.860. Neutral is the least reliable.
- **Sentiment baseline (Amazon, eligible rows). Val macro-F1**: LogReg C=0.1/1/10 = 0.658/0.668/0.647; LinearSVC C=0.1/1/10 = 0.690/0.666/0.632. Selected: LinearSVC C=0.1 (best C is at the grid edge). Test, evaluated once: macro-F1 0.6938 (95% CI 0.6876-0.7009), accuracy 0.876; majority-class accuracy 0.807. Gold (n=300, single annotator): star-derived labels agree with human labels 76.3% (macro-F1 0.765); disagreement is almost entirely at the neutral boundary.
- **Transformer export:** not yet generated in this workspace; use `python scripts/export_training_data.py` after confirming the local source data and completed gold CSV are available.
- **Transformer results:** no DistilBERT or RoBERTa training/evaluation has been run; Results Log remains empty for these models.
- Sentiment, DistilBERT (distilbert-base-uncased, max_length 128, class-weighted CE, lr 2e-5, bs 32, best epoch 2 of 3, early stopping). Val macro-F1 0.7211. Test (read once): macro-F1 0.7200 (95% CI 0.7140-0.7259), accuracy 0.8653, ECE 0.033; per-class F1 neg 0.752 / neu 0.468 / pos 0.941. Gold (n=300, single annotator): macro-F1 0.778 (CI 0.728-0.825), agreement with human labels 77.7% vs 76.3% for star-derived labels. Baseline test macro-F1 0.6938, so the gain is +2.6 pts, below the 5-pt PRD target. Neutral precision is the main weakness (0.355). Ablation on a 20k subsample, 1 epoch: weights on 0.650 vs off 0.605 val macro-F1. Trained on a Colab T4.
- **ABSA:** parser, split/export, ATE/APC training/evaluation scaffolding, end-to-end pipeline, Amazon sample inference, and normalization code are implemented with synthetic tests. No real SemEval ABSA preparation, model training, test evaluation, or Amazon inference/normalization was run here. ABSA Results Log remains empty.

## 6. Results Log

Record **real numbers only**. Include run ID so every claim is traceable.

### Sentiment

| Date | Model | Config | Macro-F1 | Acc | 95% CI | MLflow run ID | Notes |
|------|-------|--------|----------|-----|--------|---------------|-------|
| | TF-IDF + LogReg | | | | | | baseline |
| | DistilBERT | | | | | | |
| | RoBERTa | | | | | | |

### ABSA

| Date | Task | Metric | Value | Run ID |
|------|------|--------|-------|--------|
| | ATE | F1 | | |
| | APC | Acc / Macro-F1 | | |

### NER (gold test)

| Date | Model | PRODUCT F1 | BRAND F1 | FEATURE F1 | Overall F1 | Run ID |
|------|-------|-----------|----------|-----------|-----------|--------|
| | Ruler only | | | | | |
| | Trained spaCy | | | | | |

### Topics

| Date | Config | #Topics | c_v | Notes |
|------|--------|---------|-----|-------|

### Serving

| Date | Model | p50 ms | p95 ms | Memory MB | Hardware |
|------|-------|--------|--------|-----------|----------|

## 7. Lessons Learned and Gotchas

Append as you go. Examples of the kind of entry to write:
- `YYYY-MM-DD`: What failed, why, and the fix.
- `2026-12-07`: The project owner verified Windows with Python 3.11.9, five passing tests, and clean Ruff/mypy checks. In this Codex sandbox, Ruff and pytest commands are unavailable, while `mypy src` exits 1 without output; `tasks.ps1` parses, its Phase stubs exit 0, Python sources compile, and `pyproject.toml` parses.
- `2026-12-08`: The project owner reports that ingest, clean, and split completed locally on real data. The supplied split manifest SHA-256 is `2d9cb67a8abeaf35cbc4ea0c96434c5d0f3d4316cd59411e4d33796bfa3621b0`; row counts and class balance remain unfilled.
- `2026-12-08`: Phase 1B verification: Ruff check passed; Ruff format check reported 57 files already formatted; mypy passed on 28 source files (with the existing unused-optional-override note); pytest reported 47 passed and one upstream MLflow/SQLAlchemy deprecation warning. The real-data label audit passed; EDA figures/findings and the 300-row gold TODO CSV were generated. Baseline and preprocessing training were not run; the test set was not opened by the baseline CLI.
- `2026-12-08`: NLTK and the spaCy `en_core_web_sm` model are absent in this environment. The preprocessing study will require NLTK for stemming and will skip the lemmatized variant unless the model is present; no download was attempted.
- `2026-12-09`: Phase 2A transformer/export/comparison/import code, configs, tests, and Colab/Kaggle docs added. No pretrained weights, network, or project transformer training run was used. The optional local integration test used a randomly initialized tiny BERT only, and verified overfit on 32 synthetic rows plus checkpoint resume.
- `2026-12-09`: Phase 2A verification in the repository Python 3.11.9 venv: `ruff check .` passed; `ruff format --check .` reported 67 files already formatted; `mypy src` passed on 30 source files (with the existing unused-optional-override note); `pytest -q` reported 56 passed and one upstream MLflow/SQLAlchemy deprecation warning. No dependency install or network command was run.
- `2026-12-10`: Phase 2B synthetic-only verification in the repository Python 3.11.9 venv: Ruff passed; format check reported 80 files already formatted; mypy passed on 35 source files (with the existing unused-optional-override note); pytest reported 68 passed and one upstream MLflow/SQLAlchemy deprecation warning. No ABSA training, real SemEval preparation/evaluation, Amazon inference, network command, or dependency installation was run.
- `2026-12-10`: Added required MLflow settings to the ABSA pipeline config and routed pipeline MLflow reads through the shared required-key helper; full ATE/APC configs now use 8 epochs and patience 2 per owner-reported trained settings. The CLI config contract test covers every active CLI YAML and classifies placeholder YAMLs; offline checks: Ruff passed, format check reported 81 files already formatted, mypy passed on 35 source files (existing unused-override note), and pytest reported 82 passed with one upstream MLflow/SQLAlchemy deprecation warning. No network or training command was run.
- `2026-12-07`: Phase 1A synthetic tests cover cleaning, label mapping, canonical schema validation, group leakage, ratios, determinism, and manifest hashing. The dataset loader fallback contracts are in `docs/data_ingestion.md`.
- `2026-12-07`: Phase 1A verification in the repository Python 3.11.9 venv: Ruff check and format check passed; mypy passed with an unused-override note; pytest reported 31 passed and one upstream MLflow/SQLAlchemy deprecation warning. All three module `--help` commands, all six config YAML parses/SQLite URI checks, docker-compose YAML parsing, and PowerShell syntax parsing passed.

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
