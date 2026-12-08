# AGENTS.md

Instructions for Codex (and any AI coding agent) working in the **Customer Feedback Intelligence Platform** (`cfip`) repo. This file is the entry point: it tells you what documents exist, what each one is for, and when to read it.

**One-liner:** NLP platform that turns reviews into sentiment, aspects, entities, and complaint topics, served via FastAPI and a Streamlit dashboard.

---

## 1. Start Here (every session)

Do these in order before writing any code:

1. Read `MEMORY.md`: current phase, last task, next task, blockers, decisions, results so far.
2. Read `RULES.md`: conventions you must follow (skim if you read it last session and nothing changed).
3. Open `PHASES.md` and find the current phase from `MEMORY.md`. Work only on that phase's tasks.
4. Read the doc sections listed in the routing table below for your specific task.

Before ending a session, update `MEMORY.md` (status, results, decisions, next steps).

---

## 2. Document Map

| File | What it contains | Authority |
|------|------------------|-----------|
| `AGENTS.md` | This file: index and reading guide | Entry point |
| `MEMORY.md` | Live status, decisions log, environment, data notes, results log, lessons, handoff template | Source of truth for **current state** |
| `RULES.md` | Workflow, code style, data/ML/API/dashboard/testing/git/doc rules, agent rules, definition of done | Source of truth for **how to work** |
| `PRD.md` | Goals, non-goals, personas, functional requirements (FR-1..FR-18), NFRs, success metrics, scope tiers, risks | Source of truth for **what to build** |
| `ARCHITECTURE.md` | System diagram, components, tech stack, data layout and schema, repo structure, deployment, architectural decisions | Source of truth for **how it fits together** |
| `DESIGN.md` | Data cleaning steps, model configs, API contracts, dashboard pages, evaluation plan, config examples, testing plan, model card template | Source of truth for **detailed specs** |
| `PHASES.md` | Phases 0-5 with tasks, deliverables, and exit criteria; stretch backlog; cut order | Source of truth for **order of work** |

**Conflict resolution:** `RULES.md` > `PRD.md` > `ARCHITECTURE.md` > `DESIGN.md` > `PHASES.md`. If two docs disagree, follow the higher one, then fix the lower one in the same change and note it in `MEMORY.md`.

---

## 3. When to Read What

| If your task is... | Read first | Then |
|--------------------|-----------|------|
| Starting any session | `MEMORY.md` | `RULES.md`, `PHASES.md` (current phase) |
| Setting up repo, tooling, CI | `PHASES.md` Phase 0 | `ARCHITECTURE.md` Sec 8 (repo structure), `RULES.md` Sec 2, 8, 9 |
| Downloading or cleaning data | `DESIGN.md` Sec 1 | `ARCHITECTURE.md` Sec 3 (schema), `RULES.md` Sec 3 |
| Splitting data | `DESIGN.md` Sec 1.4 | `RULES.md` Sec 3 (group split, no leakage) |
| EDA | `PHASES.md` Phase 1 | `DESIGN.md` Sec 1 |
| Baseline sentiment model | `DESIGN.md` Sec 2.1 | `RULES.md` Sec 4, 5 |
| Fine-tuning transformers | `DESIGN.md` Sec 2.1, 6 | `RULES.md` Sec 4, 5; `PHASES.md` Phase 2 |
| ABSA | `DESIGN.md` Sec 2.2 | `ARCHITECTURE.md` Sec 4 |
| NER | `DESIGN.md` Sec 2.3 | `PRD.md` risks (no gold labels); `PHASES.md` Phase 3 |
| Topic modeling | `DESIGN.md` Sec 2.4 | `PHASES.md` Phase 3 |
| Evaluation or error analysis | `DESIGN.md` Sec 5 | `RULES.md` Sec 4, 5 |
| Logging experiments (MLflow) | `RULES.md` Sec 5 | `DESIGN.md` Sec 6 (config example) |
| Building the API | `DESIGN.md` Sec 3 | `ARCHITECTURE.md` Sec 5; `RULES.md` Sec 6 |
| Building the dashboard | `DESIGN.md` Sec 4 | `ARCHITECTURE.md` Sec 6; `RULES.md` Sec 7 |
| Docker / deployment | `ARCHITECTURE.md` Sec 7 | `PHASES.md` Phase 4 |
| Writing tests | `DESIGN.md` Sec 7 | `RULES.md` Sec 8 |
| Writing a model card | `DESIGN.md` Sec 8 | `RULES.md` Sec 10 |
| Writing README or report | `RULES.md` Sec 10 | `PHASES.md` Phase 5, `MEMORY.md` Sec 6 (real results) |
| Adding a dependency or changing scope | `PRD.md` Sec 4, 11 | `RULES.md` Sec 1, 12; log in `MEMORY.md` |
| Unsure what is in scope | `PRD.md` Sec 11 | Ask before building |
| Making an architectural choice | `ARCHITECTURE.md` Sec 10 | Add a decision to `MEMORY.md` Sec 3 |

---

## 4. Working Agreement (short version)

Full details are in `RULES.md`. The ones agents break most often:

- **Never invent metrics.** Only report numbers from logged runs; cite the MLflow run ID in `MEMORY.md`.
- **Baseline before transformers.** Same split, same metrics.
- **Group split by `product_id`.** Never re-split inside a training script.
- **Test set only for final evaluation.** Select models on validation macro-F1.
- **No lowercasing or lemmatizing for transformer input.**
- **No hardcoded paths or hyperparameters.** Use `configs/*.yaml`.
- **Models load once at API startup**, never per request.
- **Run `make lint test` and report the real output** before saying a task is done.
- **Minimal diffs.** No drive-by refactors; no new dependencies without logging them.
- **Stay in the current phase.** Extras go to the stretch backlog in `PHASES.md`.

---

## 5. Commands

Targets are defined in Phase 0; confirm they exist in the `Makefile` before relying on them.

```bash
make setup                 # create env, install deps, install pre-commit
./tasks.ps1 setup          # Windows equivalent
make lint
./tasks.ps1 lint
make test
./tasks.ps1 test
make data                  # ingest, clean, and group-split configured data
./tasks.ps1 data
make train-baseline        # Phase 1 stub until implemented
./tasks.ps1 train-baseline
make serve                 # Phase 3 stub until implemented
./tasks.ps1 serve
docker compose up          # full stack (API, dashboard, MLflow)
```

The local MLflow tracking URI is `sqlite:///mlflow.db`; Compose persists its database and artifacts in a named volume.

---

## 6. Repo Layout (quick reference)

```
configs/        YAML configs for data and each model
src/cfip/       data/, features/, models/, evaluation/, serving/, utils/
dashboard/      Streamlit app and pages
notebooks/      EDA and error analysis (outputs stripped)
tests/          unit, model, API, integration
docs/           model cards, report, diagrams
data/ models/   git-ignored artifacts
```

Full tree and rationale: `ARCHITECTURE.md` Sec 8.

---

## 7. Definition of Done

A task is done only when all of these hold (details in `RULES.md` Sec 13):

- [ ] Code runs, typed, linted, formatted
- [ ] Tests added or updated and passing
- [ ] Config-driven, no hardcoded values
- [ ] Experiment logged to MLflow (if model-related)
- [ ] Relevant docs updated in the same change
- [ ] `MEMORY.md` updated

---

## 8. If Something Is Unclear

1. Check the routing table above and read the listed sections.
2. If docs are silent or conflicting, follow the conflict order in Section 2.
3. If still ambiguous and the decision affects architecture, data splits, or scope, **stop and ask** rather than guessing.
4. Record the question or resolution in `MEMORY.md` (Open Questions or Decisions).
