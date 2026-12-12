# Sentiment model card

## Model details

- Models: TF-IDF + LinearSVC baseline (`C=0.1`) and DistilBERT (`distilbert-base-uncased`).
- Intended use: three-class sentiment classification of English Amazon customer reviews.
- Out-of-scope use: high-stakes decisions or unsupported domains/languages.
- Baseline test MLflow run ID (newest finished in `sentiment-baseline`): `f8c7e20481d844249994f71419d0cbf8`.
- DistilBERT local SQLite evaluation/import run ID (newest finished in `sentiment-transformers`): `b00ef50600be498eb5510cb3cb8f6e75`; saved training run ID from `run_summary.json`: `62a2a344bbc44bb8955f86185535e991`.
- DistilBERT training date and git SHA: unknown; the run summary has no training date and records `git_sha` as `unavailable`. The local metrics import was recorded on 2026-12-10. Config hash: unknown; not recorded.
- DistilBERT validation macro-F1 was 0.7211 at best epoch 2 of 3. The run summary records a Tesla T4.

## Training data

- Source: eligible Amazon Reviews 2023 rows with rating-derived labels.
- Label mapping: ratings 1–2 negative, 3 neutral, and 4–5 positive.
- Test set: 41,176 reviews, as recorded in the saved test metrics. Validation support totals 40,978 reviews in the saved run summary. Training row count: unknown; not recorded in the saved run summary or MLflow metrics.
- Split manifest SHA-256: `2d9cb67a8abeaf35cbc4ea0c96434c5d0f3d4316cd59411e4d33796bfa3621b0`.
- The 300-review gold subset was sampled from the test partition, so gold and test metrics are not independent. No model or hyperparameter decision used either gold or test metrics.
- Dataset license and redistribution terms: unknown; not recorded in the run outputs or MLflow.

## Evaluation

- LinearSVC baseline, test: macro-F1 0.6938 (backed by `sentiment-baseline/comparison_distilbert_test.json:first_macro_f1`); accuracy 0.876 and single-model macro-F1 bootstrap 95% CI [0.6876, 0.7009] are UNBACKED by files in `docs/results/`.
- DistilBERT, test: macro-F1 0.7200; accuracy 0.8653; ECE 0.033; macro-F1 bootstrap 95% CI [0.7140, 0.7259].
- DistilBERT per-class F1: negative 0.752, neutral 0.468, positive 0.941. Neutral precision is 0.36, the weakest precision (0.355 in the saved test metrics).
- DistilBERT's gain over the baseline is +2.6 points, below the 5-point target. The target was not met.
- Test evaluation run IDs: baseline `f8c7e20481d844249994f71419d0cbf8`; DistilBERT `b00ef50600be498eb5510cb3cb8f6e75` (training run ID `62a2a344bbc44bb8955f86185535e991`).

## Limitations and risks

- Amazon star ratings are weak sentiment labels and can disagree with human judgments near the neutral boundary.
- Neutral sentiment is a clear weakness: DistilBERT test F1 is 0.468 and precision is 0.36.
- DistilBERT did not meet the 5-point macro-F1 improvement target over the baseline.
- Performance outside the supported English Amazon review data is unknown. Calibration is summarized by ECE; subgroup behavior is unknown.

## Ethical considerations and recommendations

Use predictions as aggregate customer-feedback signals with human review for important decisions. Do not infer protected traits or treat sentiment as a measure of an individual reviewer.

## Version and provenance

- Model versions: LinearSVC baseline v1 and DistilBERT v1 (run names in SQLite).
- Evaluation record dates: baseline 2026-12-08; DistilBERT local import 2026-12-10. Original DistilBERT training date: unknown.
- Baseline git SHA: `ae0913c277ff999c48185435c56adc71ee8cd276` (MLflow tag). DistilBERT training git SHA: unknown (`run_summary.json` records `unavailable`).
- Config hashes: unknown; not recorded in run outputs or MLflow.
