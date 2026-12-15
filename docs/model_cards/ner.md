# NER model card

## Intended use

Identify PRODUCT, BRAND, and FEATURE mentions in English customer reviews for
analysis. This model is not a source of verified product metadata and should
not be used for decisions about individual reviewers.

## Training data

- Source: 300 hand-reviewed customer reviews in the configured spaCy DocBins.
- Split: 150 train, 50 development, 100 NER test reviews; the current DocBins
  are read at run time, so entity counts are never fixed in code.
- Supplied entity counts at the time this card was drafted (PRODUCT / BRAND /
  FEATURE): train 111 / 63 / 240; dev 43 / 23 / 73; test 63 / 52 / 165.
- Eleven annotations were dropped for alignment in the initial conversion;
  repaired and re-exported spans may change these counts.
- About 91% of BRAND annotations were unchanged capitalization-heuristic
  suggestions, making BRAND results optimistic for an independently annotated
  model.

## Metrics

- Rules-only baseline test: micro F1 0.4235 (95% review-bootstrap CI
  [0.3183, 0.5256]), macro F1 0.4494. Per-label F1 PRODUCT 0.3377, BRAND
  0.7304, FEATURE 0.2800. MLflow run: 4240ebff7db64cd5b37aa4bee2e01146.
- spaCy NER across five seeds: development micro F1 0.2482 ± 0.0105, macro
  F1 0.2463 ± 0.0137; test micro F1 0.2614 ± 0.0120, macro F1 0.2882 ±
  0.0090. Test per-label F1 PRODUCT 0.1075 ± 0.0279, BRAND 0.5146 ± 0.0473,
  FEATURE 0.2424 ± 0.0212. Best development seed: 71. Aggregate test MLflow
  run: ce620571c75545eca49d45bec8da693f.
- Transformer NER results: **TBD**; bert-base-uncased was not cached locally,
  so that variant was skipped.
- The evaluation reports exact span-and-label precision, recall, and F1 per
  label, micro and macro F1, relaxed overlap F1 at IoU >= 0.5, and review-level
  bootstrap 95% confidence intervals.
- Best-seed-on-development error analysis: **TBD**.
- MLflow run IDs, seed summaries, and final metrics: **TBD**.

## Limitations

- The gold set is small and single-annotator; it may not represent all review
  categories or writing styles.
- The BRAND baseline is optimistic because most BRAND gold labels were retained
  from weak capitalization suggestions.
- NER labels represent the annotation guide's decisions; PRODUCT versus
  FEATURE can depend on what is being reviewed.
- The transformer run requires a local bert-base-uncased cache and never
  downloads a model. If it is absent, that variant is skipped.
