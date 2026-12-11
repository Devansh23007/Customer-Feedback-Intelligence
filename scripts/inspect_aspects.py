import pandas as pd

d = pd.read_parquet("data/insights/aspects_test1000.parquet")
print(len(d), "rows;", d.review_id.nunique(), "reviews with at least one aspect")
print("mean aspects per review with any:", round(len(d) / d.review_id.nunique(), 2))
print(d.polarity.value_counts(normalize=True).round(3).to_dict())
if "category" in d:
    print(d.category.value_counts().to_dict())
print(d.term.str.lower().value_counts().head(25).to_string())
print(d.sample(25, random_state=1)[["category", "term", "polarity", "confidence"]].to_string())
