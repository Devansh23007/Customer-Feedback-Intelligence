# Archived result files

Each JSON file below is present in this directory. Where an artifact does not
record its own run ID, that absence is stated rather than inferred.

- `README.md` — this manually maintained file index; no model run produced it.
- `absa-amazon/aspect_cleaning_report.csv` — aspect cleaning summary counts (`data/insights/aspect_cleaning_report.csv`).
- `absa-amazon/aspect_overrides_report.csv` — aspect normalization overrides summary (`data/insights/aspect_overrides_report.csv`).
- `absa-amazon/aspect_precision.json` — human-annotated 100-review Amazon aspect precision and Wilson 95% CIs.
- `absa-apc/metrics_test.json` — APC test metrics; associated run `b389e1150da7402b96a04a6cff109c3b` (saved training run `16c2491feab24349a706901126fe1975`).
- `absa-apc/metrics_val.json` — APC validation metrics; saved training run `16c2491feab24349a706901126fe1975`.
- `absa-apc/run_summary.json` — APC training summary; run ID `16c2491feab24349a706901126fe1975`.
- `absa-ate/metrics_test.json` — ATE test metrics; associated run `bb71ae21c14946e2a3c964a654e40a5a` (saved training run `cf132b20beba42acbaeb6ec2e949a30e`).
- `absa-ate/metrics_val.json` — ATE validation metrics; saved training run `cf132b20beba42acbaeb6ec2e949a30e`.
- `absa-ate/run_summary.json` — ATE training summary; run ID `cf132b20beba42acbaeb6ec2e949a30e`.
- `absa-end-to-end/end_to_end_metrics_test.json` — corrected row-scoped end-to-end test metrics; run `ed5a85d958e04fbf9ce9b0f8d92b7f55`.
- `absa-end-to-end/end_to_end_metrics_test_before_fix.json` — superseded pre-fix end-to-end metrics; run `398bef7029f240b79bd6e4cb6b6dfb5d`.
- `absa-end-to-end/metrics_test.json` — corrected end-to-end test metrics, same values as `end_to_end_metrics_test.json`; run `ed5a85d958e04fbf9ce9b0f8d92b7f55`.
- `api/benchmark.json` — FastAPI GPU and CPU latency benchmark (`50` sequential `/analyze` calls, `100`-item `/batch`).
- `data/label_audit.txt` — label eligibility and split counts from `scripts/label_audit.py`.
- `ner-comparison/paired_bootstrap.json` — paired review-bootstrap comparison (`1000` resamples, `seed=42`) of transformer NER seeds vs rules baseline.
- `ner-rules/metrics_test.json` — NER rules-only test metrics; associated run `4733fa0fd9504d87a97e4b35626d5980` (no run ID field in JSON).
- `ner-rules/metrics_test_pre_label_fix.json` — pre-label-fix NER rules-only test metrics archived before rerun (no run ID field in JSON).
- `ner-rules/run_summary.json` — NER rules-only run summary; associated run `4733fa0fd9504d87a97e4b35626d5980` (no run ID field in JSON).
- `ner-spacy/metrics_test.json` — 5-seed spaCy NER test metrics; associated aggregate test run `7aa9106d07a64272a7601aca2992d1a5` (no run ID field in JSON).
- `ner-spacy/metrics_test_pre_label_fix.json` — pre-label-fix 5-seed spaCy NER test metrics archived before rerun (no run ID field in JSON).
- `ner-spacy/metrics_val.json` — 5-seed spaCy NER dev metrics; per-seed runs `44b286b735204f54ae978abbefd72a0c` (13), `635536a0c8b54cc39b5b70d432d2de73` (29), `10bd3d073ea24c63acfab85e07eab821` (42), `bf19997004154699a9423c8d777ded3e` (71), `e86ce813c8724c878c413ce41055e701` (101) (no run ID field in JSON).
- `ner-spacy/run_summary.json` — 5-seed spaCy NER run summary; associated aggregate test run `7aa9106d07a64272a7601aca2992d1a5` (no run ID field in JSON).
- `ner-transformer/metrics_test.json` — 5-seed transformer NER test metrics; associated aggregate test run `cbf5d0cc6b3d48d9874d76ec8ca26b7a` (no run ID field in JSON).
- `ner-transformer/metrics_val.json` — 5-seed transformer NER dev metrics; per-seed runs `298edd00d7964668874142e81fb0f4d0` (13), `de1713def35c497392e627c477a47195` (29), `6172ad85119b4a80b1baf79df622174a` (42), `6c413943f2054427bc5c2bb0cde096ad` (71), `5cd13a621d94463c945866220e8b6765` (101) (no run ID field in JSON).
- `ner-transformer/run_summary.json` — 5-seed transformer NER run summary; associated aggregate test run `cbf5d0cc6b3d48d9874d76ec8ca26b7a` (no run ID field in JSON).
- `ner-transformer/run_summary_before_fix.json` — earlier transformer NER run summary archived in `models/ner/transformer` (no run ID field in JSON).
- `sentiment-baseline/best_params.json` — selected LinearSVC parameters and validation score; baseline test run `f8c7e20481d844249994f71419d0cbf8` is associated in MEMORY.md, but this JSON has no run ID field.
- `sentiment-baseline/comparison_distilbert_gold.json` — paired gold comparison; compares baseline and DistilBERT results, but the JSON has no comparison-run ID.
- `sentiment-baseline/comparison_distilbert_test.json` — paired test comparison; compares baseline and DistilBERT results, but the JSON has no comparison-run ID.
- `sentiment-baseline/logistic_regression_best_params.json` — selected LogisticRegression C; the JSON has no run ID field.
- `sentiment-baseline/mlflow_runs.csv` — exported MLflow baseline run records.
- `sentiment-distilbert/classification_report_gold.json` — DistilBERT gold classification report; training run `62a2a344bbc44bb8955f86185535e991` (local evaluation import `b00ef50600be498eb5510cb3cb8f6e75`).
- `sentiment-distilbert/classification_report_test.json` — DistilBERT test classification report; training run `62a2a344bbc44bb8955f86185535e991` (local evaluation import `b00ef50600be498eb5510cb3cb8f6e75`).
- `sentiment-distilbert/classification_report_val.json` — DistilBERT validation classification report; training run `62a2a344bbc44bb8955f86185535e991`.
- `sentiment-distilbert/confusion_matrix_gold.json` — DistilBERT gold confusion matrix; training run `62a2a344bbc44bb8955f86185535e991` (local evaluation import `b00ef50600be498eb5510cb3cb8f6e75`).
- `sentiment-distilbert/confusion_matrix_test.json` — DistilBERT test confusion matrix; training run `62a2a344bbc44bb8955f86185535e991` (local evaluation import `b00ef50600be498eb5510cb3cb8f6e75`).
- `sentiment-distilbert/confusion_matrix_val.json` — DistilBERT validation confusion matrix; training run `62a2a344bbc44bb8955f86185535e991`.
- `sentiment-distilbert/metrics_gold.json` — DistilBERT gold metrics; training run `62a2a344bbc44bb8955f86185535e991` (local evaluation import `b00ef50600be498eb5510cb3cb8f6e75`).
- `sentiment-distilbert/metrics_test.json` — DistilBERT test metrics; training run `62a2a344bbc44bb8955f86185535e991` (local evaluation import `b00ef50600be498eb5510cb3cb8f6e75`).
- `sentiment-distilbert/run_summary.json` — DistilBERT training summary; run ID `62a2a344bbc44bb8955f86185535e991`.
- `topics/topic_grid.csv` — BERTopic `min_topic_size x nr_topics` grid diagnostics (`data/insights/topic_grid.csv`).
- `topics/topic_metrics.json` — BERTopic run metrics (`sample_size`, `outlier_share_before`, `outlier_share_after`, `topic_diversity`).
- `topics/topic_review_fit.json` — blind human check counts (`1`/`0`/blank) per topic from `data/insights/topic_review_sample.csv`.
