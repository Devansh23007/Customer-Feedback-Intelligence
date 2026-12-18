# AGENTS.md

Rules for AI coding agents (Antigravity, Codex, others) working in the **Customer Feedback Intelligence Platform** (`cfip`) repo. Antigravity loads this file as an always-on rule, so keep it short and exact.

**One-liner:** NLP platform that turns reviews into sentiment, aspects, entities, and complaint topics, served via FastAPI and a Streamlit dashboard.

This file works with or without the Ponytail and Caveman plugins. Everything the plugins would add is spelled out below.

---

## 1. Start here

1. Read `MEMORY.md` (current state, decisions, results).
2. Read `RULES.md` (conventions).
3. Read only the doc sections your task needs (routing table, Sec 4).
4. Several agents have edited this repo. Do not trust earlier work: read every file you touch before changing it.

---

## 2. How to write code: Ponytail ladder

Applies to feature work. Read the code the change touches and trace the real data flow first. Be lazy about the solution, never about reading. Then stop at the first rung that holds:

1. Does this need to exist? If no, skip it.
2. Is it already in this repo? Reuse it.
3. Does the standard library do it? Use it.
4. Does the platform or an installed dependency do it? Use it.
5. Can it be one line? Write the line.
6. Otherwise write the minimum that works.

Never skip these, even under YAGNI (they are correctness, not extras):

- Tests for new logic in `src/`, and type hints on public functions.
- Config-driven values (no hardcoded paths, hyperparameters, model names).
- Test-set isolation, split rules, seeds, atomic result writes (Sec 5).
- Running ruff, mypy and pytest before saying a task is done.

If this section conflicts with `RULES.md`, `RULES.md` wins.
Plugin: `/ponytail [lite|full|ultra|off]` sets intensity. If the plugin and this section both load, follow the stricter one.

---

## 3. How to reply: Caveman (lite)

Applies to **chat replies only**. Short, blunt, no filler, no pleasantries, no restating the task. Default level is lite (drop filler, keep grammar). Owner can change the level word here: `lite`, `full`, `ultra`. Plugin: `/caveman [lite|full|ultra]`; the user saying "normal mode" or "stop caveman" turns it off.

Caveman style does NOT apply to:

- Code, comments, docstrings, commit messages, error messages, config files.
- Docs (`*.md`, model cards, reports).
- Commands, file paths, numbers, metric values, hashes: keep them byte-exact.
- Warnings about data loss, test-set leakage, destructive actions, or security: write these in plain, complete sentences.

Never drop bad news to stay short. Every reply must state, if true:

- what was NOT run, skipped, or could not be verified;
- any failing or flaky check, with the real output;
- any assumption you made.

Reply format (nothing else needed):

1. What changed: files, one line each.
2. Checks: real output of ruff, mypy, pytest (or "not run: reason").
3. Commands the owner must run (exact, PowerShell).
4. Unverified or risky items.

Do not edit `MEMORY.md`, `PHASES.md` or other docs unless the task asks for it.

---

## 4. Document map and routing

| File | Purpose |
|------|---------|
| `MEMORY.md` | Current state, decisions, results log (owner updates it) |
| `RULES.md` | How to work |
| `PRD.md` | What to build |
| `ARCHITECTURE.md` | How it fits together |
| `DESIGN.md` | Detailed specs |
| `PHASES.md` | Order of work |
| `docs/results/` | Archived run summaries and metrics JSON (source for every reported number) |
| `docs/model_cards/` | Sentiment, ABSA, NER cards |
| `docs/absa.md` | ABSA pipeline, aspect normalization, overrides |
| `docs/ner_annotation_guide.md` | NER label rules |
| `docs/colab_training.md` | Colab GPU workflow |
| `docs/data_ingestion.md`, `docs/eda_findings.md` | Data sources, EDA findings |

Conflicts: `RULES.md` > `PRD.md` > `ARCHITECTURE.md` > `DESIGN.md` > `PHASES.md`.

| Task | Read |
|------|------|
| Data cleaning, splits | `DESIGN.md` Sec 1, `RULES.md` Sec 3 |
| Sentiment models | `DESIGN.md` Sec 2.1, `RULES.md` Sec 4-5 |
| ABSA, aspects | `DESIGN.md` Sec 2.2, `docs/absa.md` |
| NER | `DESIGN.md` Sec 2.3, `docs/ner_annotation_guide.md` |
| Topics | `DESIGN.md` Sec 2.4 |
| API | `DESIGN.md` Sec 3, `ARCHITECTURE.md` Sec 5, `RULES.md` Sec 6 |
| Dashboard | `DESIGN.md` Sec 4, `ARCHITECTURE.md` Sec 6, `RULES.md` Sec 7 |
| Docker, CI | `ARCHITECTURE.md` Sec 7, `PHASES.md` Phase 4 |
| Tests | `DESIGN.md` Sec 7, `RULES.md` Sec 8 |
| Colab training | `docs/colab_training.md` |
| Scope question | `PRD.md` Sec 4 and 11; ask before building |

---

## 5. Hard rules (agents break these most)

- **Never invent metrics.** Only report numbers from run summaries or MLflow.
- **Test data:** read only behind an explicit eval flag (`--eval-test`). Never tune on test. Do not add new test reads.
- **Gold set:** the 300 sentiment gold reviews were sampled from the test partition, so gold and test results are not independent.
- **Splits:** group split by `product_id`; never re-split inside a training script. Labels: rating 1-2 neg, 3 neu, 4-5 pos.
- **Transformers:** no lowercasing, stemming or lemmatizing of input.
- **Result files:** write to a temp file in the same folder, then rename. An interrupted run must not leave a half-written file.
- **Seeds:** set via `src/cfip/utils/seed.py`.
- **API (when built):** models load once at startup, never per request.
- **CI installs only `.[dev]`.** Heavy libraries are optional: tests that need torch use `pytest.importorskip`; mypy must pass with and without the extras; do not use `cast()` (use explicit annotations, `str()` or `float()`).
- **Never commit:** `data/`, `models/`, `mlflow.db`, `mlruns/`, `*.zip`, `*.tar.gz`, `data/ner/` (contains review text), tokens or secrets. GitHub rejects files over 100 MB.
- **Frozen annotation files:** do not overwrite `data/ner/frozen/*` or any Label Studio export. `ner_prep --mode reannotate` overwrites its output files: do not run it without asking.
- **No new dependencies** without saying so in the reply.

---

## 6. Environment and limits

- Owner machine: Windows, PowerShell, Python 3.11 venv at `.venv`, RTX 3050 6 GB, `torch 2.15.0+cu132`. Ollama may hold VRAM; stop it before GPU jobs.
- Large training runs on Colab T4. Colab is Python 3.13, so install with `--ignore-requires-python`. Keep output on Drive; `/content` is wiped on reset.
- Antigravity runs on the owner's machine and can use the local RTX 3050. It may run tests, linters and training or evaluation commands when the task says so, but must not install packages, download models or datasets, or use the network without asking. Other agents (Codex) run in a sandbox with no GPU, network or installs: they write code and give the owner the command. Never claim a result you did not see.
- Label Studio lives in its own env (`C:\tools\labelstudio`) and is not a project dependency.
- Hugging Face downloads are rate-limited when unauthenticated. If needed the owner sets `HF_TOKEN` in the shell. Never write a token to a file.

---

## 7. Commands

```powershell
./tasks.ps1 setup | lint | test | data | train-baseline   # Windows
make setup | lint | test | data | train-baseline          # make equivalent
./tasks.ps1 serve                                          # stub until the API exists
docker compose up                                          # full stack, when built
```

Module CLIs (all take `--config <yaml>`; evaluation on test needs `--eval-test`):

```powershell
python -m cfip.models.baseline            # sentiment baseline
python -m cfip.models.transformer         # DistilBERT sentiment (--eval-test, --eval-gold, --resume)
python -m cfip.data.semeval_absa          # SemEval ABSA data card
python -m cfip.models.absa_ate            # aspect term extraction
python -m cfip.models.absa_apc            # aspect polarity
python -m cfip.models.absa_pipeline       # end-to-end ABSA eval
python scripts/apply_absa_to_amazon.py    # aspects over Amazon reviews
python -m cfip.features.aspect_normalize  # aspect clustering
python -m cfip.data.ner_prep --mode prepare|convert|reannotate|agreement
python -m cfip.models.ner_eval            # rules, spaCy, transformer NER
```

MLflow URI: `sqlite:///mlflow.db`.

---

## 8. Definition of done

- Code runs, typed, linted, formatted.
- Tests added or updated and passing.
- Config-driven, no hardcoded values.
- Model run logged to MLflow, summary written to the run folder.
- Reply follows the format in Sec 3, including everything not run or not verified.

Doc and `MEMORY.md` updates happen only when the task asks for them.

---

## 9. If unclear

Follow the conflict order in Sec 4. If the decision affects architecture, data splits or scope, stop and ask. Do not guess.