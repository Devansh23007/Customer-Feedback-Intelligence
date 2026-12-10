# ABSA model card

## Model details

- Tasks: ATE span extraction and APC polarity classification
- ATE checkpoint and APC checkpoint: TBD
- Base model, tokenizer, run IDs, date, git SHA: TBD
- Intended use: aspect and polarity signals on English laptop and restaurant reviews
- Out-of-scope use: high-stakes decisions or unsupported languages/domains

## Training and evaluation data

- Source: SemEval-2014 Task 4 official laptop and restaurant XML
- Train, validation, and test sentence/term counts: TBD from the saved data card
- Validation: seeded, domain-stratified 10% carve-out from official train
- Test: official gold test files, read only for explicit final evaluation
- Conflict policy: TBD per run; default three-class headline drops conflict labels
- License and redistribution terms: verify before publication

## Metrics

- ATE exact-span entity precision/recall/F1 and bootstrap interval: TBD
- ATE relaxed overlap metrics: TBD
- APC accuracy, macro-F1, per-class metrics, confusion matrix, CIs: TBD
- End-to-end exact span-and-polarity precision/recall/F1: TBD
- MLflow run IDs and split hashes: TBD

## Limitations

- SemEval laptops and restaurants do not cover Amazon Beauty or Home & Kitchen;
  Amazon inference is affected by domain shift and needs manual quality review.
- SemEval polarity labels are not a comprehensive ontology; conflict handling
  depends on the run configuration.
- Results use a single configured seed unless additional seeded runs are recorded.
- Near-synonym clusters are proposals from observed strings and embeddings,
  not a validated aspect taxonomy.
- Performance outside the evaluated domains, language, and annotation protocol
  is unknown.

## Ethical considerations and recommendations

Treat predictions as assistive aggregate feedback signals. Review errors and
human-check Amazon samples before making product decisions. Do not present
predicted aspect polarity as ground truth.
