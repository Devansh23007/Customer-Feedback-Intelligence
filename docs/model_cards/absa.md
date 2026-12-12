# ABSA model card

## Model details

- Tasks: aspect term extraction (ATE), aspect polarity classification (APC), and exact-span-plus-polarity end-to-end evaluation.
- Base model and tokenizer: `bert-base-uncased` for both ATE and APC.
- Intended use: assistive aspect and polarity signals for English laptop and restaurant reviews.
- Out-of-scope use: high-stakes decisions or unsupported languages/domains.
- Run records: ATE was recorded in local SQLite MLflow on 2026-12-10 (database import run `bb71ae21c14946e2a3c964a654e40a5a`; saved training run ID `cf132b20beba42acbaeb6ec2e949a30e`). APC was recorded on 2026-12-10 (database import run `b389e1150da7402b96a04a6cff109c3b`; saved training run ID `16c2491feab24349a706901126fe1975`). End-to-end evaluation run: `ed5a85d958e04fbf9ce9b0f8d92b7f55` (2026-12-11).
- Training date and git SHA in the saved ATE/APC run summaries: unknown; their `git_sha` field is `unavailable`, and the summaries contain no training date. Config hash: unknown; not recorded in the run summaries or SQLite metrics.
- ATE/APC were trained for the configured eight epochs with early-stopping patience two; best validation epochs were six for ATE and three for APC. Training hardware recorded in the summaries: Tesla T4.

## Training and evaluation data

- Source: SemEval-2014 Task 4 official laptop and restaurant XML.
- Official test set: 800 sentences per domain (1,600 total). ATE evaluated 654 laptop and 1,134 restaurant gold terms (1,788 total). APC and end-to-end evaluation excluded 30 conflict terms and used 638 laptop plus 1,120 restaurant terms (1,758 total).
- Validation metric support recorded in run outputs: 630 ATE terms and 615 APC terms. Training sentence/term counts and validation sentence counts: unknown; not recorded in the saved run summaries or MLflow metrics.
- Conflict policy: drop `conflict` polarity terms for three-class APC and end-to-end headline results; 30 test terms were dropped. ATE's span-only result includes all annotated terms.
- Split manifest SHA-256: `2d967171b4ec0c9138b7c890d83888d62b5c019add215f994b11b59acc2e1604`.
- Dataset license and redistribution terms: unknown; not recorded in the run outputs or MLflow.

## Metrics

- ATE exact span, combined test set: precision 0.8576, recall 0.8557, F1 0.8567 (bootstrap 95% CI [0.8394, 0.8737]); 1,530 true positives, 1,784 predicted terms, and 1,788 gold terms.
- ATE exact-span F1 by domain: laptops 0.8062; restaurants 0.8854.
- ATE relaxed overlap, combined test set: precision 0.9204, recall 0.9183, F1 0.9194.
- APC, gold terms with conflict dropped (n=1,758): accuracy 0.8259; macro-F1 0.7686 (bootstrap 95% CI [0.7460, 0.7905]). Per-class F1: positive 0.9078, neutral 0.6283, negative 0.7697. The test confusion matrix (rows and columns ordered positive, neutral, negative) is `[[965, 69, 35], [73, 213, 79], [19, 31, 274]]`.
- APC accuracy by domain: laptops 0.795; restaurants 0.844.
- End-to-end exact span and polarity, row-scoped matching (n=1,758 gold): 1,263 true positives, 1,784 predicted, precision 0.70796, recall 0.71843, F1 0.71316 (sentence-bootstrap 95% CI [0.6887, 0.7354]); 1,600 test sentences evaluated.
- End-to-end F1 by domain: laptops 0.6427; restaurants 0.7530. Laptops recall was 0.644 and is weak.
- The earlier end-to-end F1 of 0.596 is superseded. It was computed with a cross-sentence span-collision bug; the corrected metric matches aspect tuples within each sentence before aggregation.
- ATE/APC source training IDs and the local SQLite import/evaluation IDs are listed above; the end-to-end metrics are in the run's `metrics_test.json` artifact.

## Limitations and known failure modes

- Laptops-domain end-to-end recall (0.644) is weak; the test result is materially lower in that domain than in restaurants.
- Neutral is the weakest APC polarity class by F1 (0.628).
- Conflict terms are excluded from three-class APC and end-to-end results; the headline does not measure conflict-polarity performance.
- SemEval laptops and restaurants do not cover Amazon Beauty or Home & Kitchen. Applying these models to Amazon reviews is a domain-shifted use case and requires manual quality review.
- The reported metrics come from one configured seed. Dataset license and redistribution terms are unknown.
- The 50,000-review Amazon runtime is an UNBACKED projection from owner-reported RTX 3050 timings; the command and date for those timings are not recorded here or in `docs/results/`.

## Ethical considerations and recommendations

Treat predictions as assistive aggregate feedback signals. Review errors and human-check Amazon samples before making product decisions. Do not present predicted aspect polarity as ground truth.
