"""Print row counts and class balance for the data pipeline outputs."""

from pathlib import Path

import pandas as pd

raw = pd.read_parquet("data/interim/reviews.parquet")
clean = pd.read_parquet("data/interim/reviews_cleaned.parquet")
print(f"ingested: {len(raw):,}  cleaned: {len(clean):,}  dropped: {len(raw) - len(clean):,}")
print("\ncleaned rows by source/category:")
print(clean.groupby(["source", "category"]).size().to_string())

for path in sorted(Path("data/processed").glob("*.parquet")):
    df = pd.read_parquet(path)
    print(f"\n{path.name}: {len(df):,} rows")
    if "label" in df.columns:
        print(df["label"].value_counts(normalize=True).round(3).to_dict())
    if "product_id" in df.columns:
        print("unique products:", df["product_id"].nunique())
