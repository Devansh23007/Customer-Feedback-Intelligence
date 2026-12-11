"""Build a small, human-markable spot check from finished ABSA chunk files.

Reads the per-chunk parquet files that ``apply_absa_to_amazon.py`` writes while
it runs, joins the review text back, and writes a CSV where each row shows only
the sentence around the predicted aspect term. Fill ``human_ok`` with "good" or
"bad" to measure aspect precision without waiting for the full run.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

CONTEXT_CHARS = 110


def load_texts(config: dict[str, Any]) -> pd.DataFrame:
    """Return review_id -> text for the configured Amazon partitions."""
    data = config["data"]
    frames = [
        pd.read_parquet(path, columns=["review_id", "text"])
        for path in (data["amazon_train_path"], data["amazon_val_path"])
    ]
    return pd.concat(frames, ignore_index=True).drop_duplicates("review_id")


def context_around(text: str, term: str) -> str:
    """Return a short window of ``text`` around ``term``."""
    haystack = text.lower()
    position = haystack.find(term.lower())
    if position < 0:
        return text[: 2 * CONTEXT_CHARS].strip() + "..."
    start = max(0, position - CONTEXT_CHARS)
    end = min(len(text), position + len(term) + CONTEXT_CHARS)
    prefix = "..." if start else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/absa_pipeline.yaml")
    parser.add_argument("--rows", type=int, default=25)
    parser.add_argument("--out", default="data/insights/spotcheck_live.csv")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output_path = Path(config["data"]["amazon_output_path"])
    chunks_dir = output_path.parent / f".{output_path.stem}_chunks"
    chunk_paths = sorted(chunks_dir.glob("part-*.parquet"))
    if not chunk_paths:
        raise SystemExit(f"No finished chunks in {chunks_dir} yet.")

    aspects = pd.concat([pd.read_parquet(path) for path in chunk_paths], ignore_index=True)
    joined = aspects.merge(load_texts(config), on="review_id", how="left")
    joined = joined[joined["text"].notna()]

    rows = int(min(args.rows, len(joined)))
    # Lowest confidence first: the hardest cases show the error rate fastest.
    chosen = joined.sort_values("confidence").head(rows).copy()
    chosen["context"] = [
        context_around(str(text), str(term))
        for text, term in zip(chosen["text"], chosen["term"], strict=False)
    ]
    chosen["human_ok"] = ""
    columns = ["review_id", "category", "term", "polarity", "confidence", "context", "human_ok"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chosen[columns].to_csv(out_path, index=False, encoding="utf-8")

    reviews_with_any = aspects["review_id"].nunique()
    print(f"finished chunks: {len(chunk_paths)} ({len(aspects)} aspects)")
    print(f"reviews that gave at least one aspect: {reviews_with_any}")
    print(f"wrote {rows} rows (lowest confidence first) to {out_path}")


if __name__ == "__main__":
    main()
