"""Print deduplicated aspect summaries from a Parquet file.

A file name containing ``test1000`` means a trial run here, not the held-out
sentiment test partition.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cfip.utils.seed import set_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet_path", type=Path)
    parser.add_argument("--sample-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    set_seed(args.seed)

    frame = pd.read_parquet(args.parquet_path)
    required = {"review_id", "term", "polarity"}
    missing = required.difference(frame.columns)
    if missing:
        parser.error(f"Parquet file missing columns: {', '.join(sorted(missing))}")
    aspects = frame.drop_duplicates(["review_id", "term"]).reset_index(drop=True)
    review_count = aspects["review_id"].nunique()
    print(f"{len(aspects)} unique aspects; {review_count} reviews with at least one aspect")
    mean = len(aspects) / review_count if review_count else 0.0
    print("mean aspects per review with any:", round(mean, 2))
    print(aspects.polarity.value_counts(normalize=True).round(3).to_dict())
    if "category" in aspects:
        print(aspects.category.value_counts().to_dict())
    print(aspects.term.astype(str).str.lower().value_counts().head(25).to_string())
    sample_columns = [
        column
        for column in ("category", "review_id", "term", "polarity", "confidence")
        if column in aspects
    ]
    print(
        aspects.sample(min(args.sample_size, len(aspects)), random_state=args.seed)[
            sample_columns
        ].to_string()
    )


if __name__ == "__main__":
    main()
