# Preprocessing comparison

Training uses a seeded stratified sample of 50,000 rows; validation uses all 40,978 eligible rows. The same LogisticRegression C=1 is used for each variant.

| Variant | Train rows | Validation rows | Accuracy | Macro-F1 | 95% CI |
|---|---:|---:|---:|---:|---|
| raw | 50000 | 40978 | 0.8270 | 0.6494 | [0.6433, 0.6560] |
| stemmed | 50000 | 40978 | 0.8264 | 0.6487 | [0.6419, 0.6552] |
| lemmatized | 50000 | 40978 | 0.8242 | 0.6478 | [0.6412, 0.6538] |
