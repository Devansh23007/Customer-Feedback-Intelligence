"""Create a human review CSV for random or low-confidence Amazon aspects.

Mark ``human_ok`` as ``1`` for a correct aspect and ``0`` for an incorrect one.
Random mode samples unique ``(review_id, term)`` rows with balanced category
allocation and hides model confidence. Hard-cases mode prioritizes the lowest
confidence predictions; it is useful for reviewing difficult examples but
cannot estimate overall aspect precision.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from cfip.utils.io import write_csv_atomic
from cfip.utils.seed import set_seed


def deduplicate_aspects(aspects: pd.DataFrame) -> pd.DataFrame:
    """Keep the highest-confidence row for each review and aspect term."""
    required = {"review_id", "category", "term", "polarity", "confidence"}
    missing = required.difference(aspects.columns)
    if missing:
        raise ValueError(f"Aspect input missing columns: {', '.join(sorted(missing))}")
    return (
        aspects.sort_values("confidence", ascending=False, kind="stable")
        .drop_duplicates(["review_id", "term"], keep="first")
        .reset_index(drop=True)
    )


def _balanced_allocations(counts: pd.Series, sample_size: int) -> dict[str, int]:
    """Allocate a sample as evenly as possible across available categories."""
    categories = sorted(counts.index.astype(str))
    allocation = dict.fromkeys(categories, 0)
    remaining = min(sample_size, int(counts.sum()))
    while remaining:
        available = [category for category in categories if allocation[category] < counts[category]]
        if not available:
            break
        per_category = max(1, remaining // len(available))
        for category in available:
            take = min(per_category, int(counts[category]) - allocation[category], remaining)
            allocation[category] += take
            remaining -= take
            if not remaining:
                break
    return allocation


def random_aspect_sample(aspects: pd.DataFrame, *, sample_size: int, seed: int) -> pd.DataFrame:
    """Take a seeded, category-balanced sample of unique aspect rows."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    unique = deduplicate_aspects(aspects)
    counts = unique["category"].astype(str).value_counts().sort_index()
    allocation = _balanced_allocations(counts, sample_size)
    samples = []
    for index, category in enumerate(sorted(allocation)):
        if allocation[category]:
            group = unique.loc[unique["category"].astype(str).eq(category)]
            samples.append(group.sample(n=allocation[category], random_state=seed + index))
    if not samples:
        raise ValueError("No aspect rows are available for review")
    return (
        pd.concat(samples, ignore_index=True)
        .sort_values(["category", "review_id", "term"], kind="stable")
        .reset_index(drop=True)
    )


def load_texts(config: dict[str, Any]) -> pd.DataFrame:
    """Return review text from the configured Amazon train and validation exports."""
    data = config["data"]
    frames = [
        pd.read_parquet(path, columns=["review_id", "text"])
        for path in (data["amazon_train_path"], data["amazon_val_path"])
    ]
    texts = pd.concat(frames, ignore_index=True)
    text_counts = texts.groupby("review_id", dropna=False)["text"].nunique(dropna=False)
    if text_counts.gt(1).any():
        raise ValueError("Review IDs have conflicting text across train and validation")
    return texts.drop_duplicates("review_id")


def prepare_random_review(
    aspects: pd.DataFrame,
    texts: pd.DataFrame,
    *,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    """Sample unique aspects, join their review text, and add an empty label."""
    sampled = random_aspect_sample(aspects, sample_size=sample_size, seed=seed)
    joined = sampled.merge(
        texts[["review_id", "text"]], on="review_id", how="left", validate="many_to_one"
    )
    if joined["text"].isna().any():
        raise ValueError("Some sampled aspect rows have no matching train/validation review text")
    joined["human_ok"] = ""
    return joined[["review_id", "category", "text", "term", "polarity", "human_ok"]]


def hardcases_review(
    aspects: pd.DataFrame, texts: pd.DataFrame, *, sample_size: int
) -> pd.DataFrame:
    """Select lowest-confidence examples for targeted review, not precision estimation."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    joined = aspects.merge(texts[["review_id", "text"]], on="review_id", how="left")
    joined = joined.loc[joined["text"].notna()]
    chosen = joined.sort_values("confidence", kind="stable").head(sample_size).copy()
    chosen["context"] = [
        context_around(str(text), str(term))
        for text, term in zip(chosen["text"], chosen["term"], strict=True)
    ]
    chosen["human_ok"] = ""
    return chosen[
        ["review_id", "category", "term", "polarity", "confidence", "context", "human_ok"]
    ]


def context_around(text: str, term: str, *, context_chars: int = 110) -> str:
    """Return a short window of review text around an aspect term."""
    position = text.lower().find(term.lower())
    if position < 0:
        return text[: 2 * context_chars].strip() + "..."
    start = max(0, position - context_chars)
    end = min(len(text), position + len(term) + context_chars)
    prefix = "..." if start else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def hardcases_output_path(path: Path) -> Path:
    """Return a path with the required ``_hardcases.csv`` suffix."""
    stem = path.stem.removesuffix("_hardcases")
    return path.with_name(f"{stem}_hardcases.csv")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/absa_pipeline.yaml")
    parser.add_argument("--mode", choices=("random", "hard-cases"), default="random")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data = config["data"]
    seed = int(config["seed"] if args.seed is None else args.seed)
    set_seed(seed)
    output_path = Path(data["amazon_output_path"])
    if args.mode == "random":
        aspects = pd.read_parquet(output_path)
        result = prepare_random_review(
            aspects,
            load_texts(config),
            sample_size=args.sample_size,
            seed=seed,
        )
        default_out = output_path.with_name("spotcheck_random.csv")
    else:
        chunks_dir = output_path.parent / f".{output_path.stem}_chunks"
        chunk_paths = sorted(chunks_dir.glob("part-*.parquet"))
        if not chunk_paths:
            raise SystemExit(f"No finished chunks in {chunks_dir} yet.")
        aspects = pd.concat([pd.read_parquet(path) for path in chunk_paths], ignore_index=True)
        result = hardcases_review(aspects, load_texts(config), sample_size=args.sample_size)
        default_out = output_path.with_name("spotcheck_hardcases.csv")

    out_path = Path(args.out) if args.out else default_out
    if args.mode == "hard-cases":
        out_path = hardcases_output_path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(result, out_path, index=False, encoding="utf-8")
    print(f"wrote {len(result)} {args.mode} review rows to {out_path}")


if __name__ == "__main__":
    main()
