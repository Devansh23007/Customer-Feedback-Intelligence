# Preprocessing comparison

Not run yet. The table is populated by
`python -m cfip.models.preprocessing_study --config configs/sentiment_baseline.yaml`
after baseline tuning creates the selected LogisticRegression C. No metrics are
reported until that command runs.

The study uses a seeded stratified sample of 50,000 eligible TRAIN rows and the
full eligible VAL set. It compares raw text, NLTK Snowball stemming, and
spaCy lemmatization with the parser and NER disabled. If
`en_core_web_sm` is unavailable, the lemma variant is skipped without a
download.

| Variant | Train rows | Validation rows | Accuracy | Macro-F1 | 95% CI |
|---|---:|---:|---:|---:|---|
| raw | unfilled | unfilled | unfilled | unfilled | unfilled |
| stemmed | unfilled | unfilled | unfilled | unfilled | unfilled |
| lemmatized | unfilled | unfilled | unfilled | unfilled | unfilled |
