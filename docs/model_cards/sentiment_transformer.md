# Transformer sentiment model card

## Model details

- Model family: DistilBERT / RoBERTa (fill for each trained artifact)
- Base checkpoint: TBD
- Fine-tuning date and run ID: TBD
- Intended use: three-class sentiment classification of customer reviews
- Out-of-scope use: high-stakes decisions or unsupported domains/languages

## Training data

- Source: eligible Amazon Reviews 2023 rows with rating-derived labels
- Train / validation / test rows: TBD per exported data manifest
- Label mapping: ratings 1–2 negative, 3 neutral, 4–5 positive
- Split manifest SHA-256: `2d9cb67a8abeaf35cbc4ea0c96434c5d0f3d4316cd59411e4d33796bfa3621b0`
- Human gold annotation: 300 reviews; single annotator; agreement TBD per model

## Evaluation

- Test macro-F1, accuracy, per-class precision/recall/F1: TBD
- Bootstrap confidence interval: TBD
- Confusion matrix and ECE: TBD
- Gold macro-F1 and agreement: TBD
- Baseline comparison: TBD; baseline reference macro-F1 is 0.6938
- Evaluation split and run ID: TBD

## Limitations and risks

- Amazon star ratings are weak sentiment labels; neutral-boundary disagreement
  is present in the source labels.
- Performance outside the supported English Amazon review data is unknown.
- Calibration and subgroup behavior are TBD until measured.

## Ethical considerations

Use predictions as aggregate customer-feedback signals with human review for
important decisions. Do not infer protected traits or treat sentiment as a
measure of an individual reviewer.

## Caveats and recommendations

Populate all TBD fields from the saved run summary and evaluation artifacts.
Do not publish performance claims until the run ID and split are recorded.
