# RULES: Customer Feedback Intelligence Platform

Non-negotiable conventions for anyone (human or AI agent) working in this repo. If a rule must be broken, log the exception and reason in `MEMORY.md` under Decisions.

---

## 1. Workflow Rules

1. **Read `MEMORY.md` first, update it last** in every session.
2. Work **one phase at a time** per `PHASES.md`; check exit criteria before moving on.
3. **Baseline before complexity.** No transformer result is reported without the classical baseline on the same split.
4. **Small steps.** One logical change per commit; keep the repo runnable at every commit.
5. **Ask before scope changes.** Anything outside `PRD.md` MVP/Should-have goes to the stretch backlog, not into the codebase.
6. **Do not invent results.** Metrics in docs, README, or resume lines come only from logged runs (MLflow run ID in `MEMORY.md`).

## 2. Code Style

- Python 3.11, type hints on all public functions
- Formatter/linter: `ruff` (format + lint); type check: `mypy` on `src/`
- Line length 100; docstrings (Google style) on public modules, classes, functions
- Names: `snake_case` functions/vars, `PascalCase` classes, `UPPER_CASE` constants
- Functions do one thing; keep under ~40 lines where reasonable
- No `print` in `src/` (use `logging`); no wildcard imports; no commented-out code
- No hardcoded paths, hyperparameters, or model names: they live in `configs/*.yaml`
- Pure functions for data transforms (input -> output, no hidden global state)

## 3. Data Rules

- `data/raw/` is **immutable**; never edit in place
- Every transform reads one artifact and writes a new one
- **Never** re-split data inside a training script; use the saved split manifest
- **Always** split by `product_id` (group split) to prevent leakage
- Test set is touched **only** for final evaluation, never for tuning or model selection
- Strip personal identifiers (usernames, handles, emails, phone numbers) before saving processed data
- Do not commit data or model files; track with checksums/DVC and document how to regenerate
- Record dataset licenses in README
- MLflow uses the SQLite backend URI `sqlite:///mlflow.db`; persist its database and `mlartifacts/` directory and do not commit them

## 4. NLP and ML Rules

- **Transformers:** do not lowercase, stem, or lemmatize inputs; use the model's own tokenizer
- **Classical baseline:** apply preprocessing inside the sklearn `Pipeline` so it is fit only on training data
- Fit vectorizers/scalers on **train only**
- Set seeds (`random`, `numpy`, `torch`) via `utils/seed.py` at the start of every script
- Select models on **validation macro-F1**, not accuracy (classes are imbalanced)
- Report **macro-F1 plus per-class** precision/recall/F1, and a confusion matrix
- Report **confidence intervals** (bootstrap) for headline comparisons
- NER and ABSA term extraction: use **entity-level** metrics (`seqeval`), not token accuracy
- Every model gets an **error analysis** (categorized failures), not just a score
- Keep a small human-verified **gold subset**; report metrics on it separately from rating-derived labels
- Compare one change at a time; no multi-variable "improvements" without ablation

## 5. Experiment Tracking Rules

Every training or evaluation run logs to MLflow:

- Tracking URI: `sqlite:///mlflow.db` by default; `MLFLOW_TRACKING_URI` may override the application setting

- Params: full config, seed, model name
- Metrics: train/val curves and final test metrics (test only at the end)
- Artifacts: model, confusion matrix, classification report, config file
- Tags: git SHA, data split hash, phase
- Run names are descriptive: `sentiment-distilbert-lr2e-5-v1`

## 6. API Rules

- Validate every input with Pydantic; enforce max lengths and batch limits
- Load models **once** at startup (lifespan), never per request
- Return stable error codes (`EMPTY_TEXT`, `TEXT_TOO_LONG`, etc.), never raw stack traces
- Every response includes `model_versions` and `request_id`
- Log request ID, latency, and status; **never log full user text at INFO level**
- Changing a response schema requires updating `DESIGN.md` and tests in the same commit

## 7. Dashboard Rules

- Read precomputed aggregates; do not load heavy models in the dashboard process
- Cache data loads (`st.cache_data`)
- Consistent color semantics: green positive, grey neutral, red negative
- Every chart: title, axis labels, one-line takeaway caption
- Handle empty/loading/error states explicitly

## 8. Testing Rules

- New logic in `src/` ships with tests in the same commit
- Required tests: cleaning functions, label mapping, **split leakage check**, schema validation, API happy path and error paths
- Model smoke test: tiny model must overfit 32 samples
- Keep a golden set of ~20 texts with expected sentiment for regression
- Tests must be deterministic and run on CPU in under a few minutes
- CI must pass (lint, type check, tests) before merging

## 9. Git Rules

- Branches: `main` (stable), `feat/<name>`, `fix/<name>`, `exp/<name>`
- Commit format (Conventional Commits): `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`
- Never commit secrets, data, model weights, `mlflow.db`, `mlartifacts/`, `mlruns/`, or notebook outputs
- Tag releases with semver (`v1.0.0`)

## 10. Documentation Rules

- README must let a stranger run the project in under 15 minutes
- Update the relevant doc in the **same commit** as the change it describes
- Each model has a model card in `docs/model_cards/` (template in `DESIGN.md` Section 8)
- Notebooks: outputs stripped, runnable top-to-bottom, narrative markdown between cells
- Document limitations honestly; negative results are valuable, record them

## 11. Security and Ethics

- No API keys or tokens in code; use `.env` (git-ignored) and provide `.env.example`
- Respect dataset licenses and terms of use
- Note biases (category skew, label noise, English-only) in model cards and README
- Do not present model output as ground truth; show confidence where relevant

## 12. AI Agent Rules (when using Claude Code or similar)

1. Read `MEMORY.md`, then the relevant section of `PHASES.md`, before writing code
2. State a short plan before multi-file changes; wait for approval on architecture-affecting changes
3. Prefer editing existing files over creating new ones; follow the structure in `ARCHITECTURE.md`
4. Run `make lint test` after changes and report the actual output; do not claim success without running
5. Never fabricate metrics, dataset statistics, or library behavior; say "unknown" and verify
6. Do not add dependencies without noting them in `pyproject.toml` and `MEMORY.md`
7. Keep diffs minimal and scoped to the task; no drive-by refactors
8. At session end: update `MEMORY.md` (status, results, decisions, next steps)

## 13. Definition of Done (per task)

- [ ] Code runs and is typed, linted, and formatted
- [ ] Tests added/updated and passing
- [ ] Config-driven (no hardcoded values)
- [ ] Experiment logged to MLflow (if model-related)
- [ ] Docs updated (README / DESIGN / model card as relevant)
- [ ] `MEMORY.md` updated
