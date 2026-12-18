"""Pure builders for precomputed dashboard aggregates (TRAIN/VAL only)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from cfip.utils.io import atomic_write, write_parquet_atomic

LOGGER = logging.getLogger(__name__)
VALID_SENTIMENT_LABELS = ("neg", "neu", "pos")


def build_sentiment_by_category(reviews: pd.DataFrame) -> pd.DataFrame:
    """Compute rating-derived label counts and shares per category on TRAIN+VAL."""
    filtered = reviews.loc[reviews["label"].isin(VALID_SENTIMENT_LABELS)].copy()
    columns = ["category", "label", "count", "share"]
    if filtered.empty:
        return pd.DataFrame(columns=columns)
    counts = (
        filtered.groupby(["category", "label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    totals = counts.groupby("category")["count"].transform("sum")
    counts["share"] = counts["count"] / totals
    return counts[columns].sort_values(["category", "label"]).reset_index(drop=True)


def build_sentiment_trend(reviews: pd.DataFrame) -> pd.DataFrame | None:
    """Compute monthly rating-derived label counts and shares if timestamp exists."""
    if "timestamp" not in reviews.columns:
        return None
    filtered = reviews.loc[
        reviews["label"].isin(VALID_SENTIMENT_LABELS) & reviews["timestamp"].notna()
    ].copy()
    if filtered.empty:
        return None
    parsed = pd.to_datetime(filtered["timestamp"], errors="coerce", utc=True)
    filtered = filtered.loc[parsed.notna()].copy()
    if filtered.empty:
        return None
    filtered["month"] = (
        parsed.loc[parsed.notna()].dt.tz_localize(None).dt.to_period("M").astype(str)
    )
    counts = (
        filtered.groupby(["category", "month", "label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    totals = counts.groupby(["category", "month"])["count"].transform("sum")
    counts["share"] = counts["count"] / totals
    return (
        counts[["category", "month", "label", "count", "share"]]
        .sort_values(["category", "month", "label"])
        .reset_index(drop=True)
    )


def build_aspect_examples(
    aspects_normalized: pd.DataFrame,
    aspect_summary: pd.DataFrame,
    reviews: pd.DataFrame,
    *,
    top_aspects: int = 40,
    examples_per_group: int = 5,
    max_chars: int = 400,
) -> pd.DataFrame:
    """Select up to examples_per_group review snippets per (category, aspect, polarity)."""
    columns = ["category", "canonical_aspect", "polarity", "review_id", "text"]
    aspect_col = (
        "canonical_aspect_final"
        if "canonical_aspect_final" in aspects_normalized.columns
        else "canonical_aspect"
    )
    top_names = set(
        aspect_summary.loc[aspect_summary["category"].eq("ALL")]
        .sort_values("mentions", ascending=False)
        .head(top_aspects)["canonical_aspect"]
        .astype(str)
    )
    if not top_names:
        return pd.DataFrame(columns=columns)

    keep = pd.Series(True, index=aspects_normalized.index)
    for flag in ("is_dropped", "is_generic", "is_rare"):
        if flag in aspects_normalized.columns:
            keep &= ~aspects_normalized[flag].fillna(False).astype(bool)
    filtered = aspects_normalized.loc[keep].copy()
    filtered["canonical_aspect"] = filtered[aspect_col].fillna("").astype(str).str.strip()
    filtered = filtered.loc[filtered["canonical_aspect"].isin(top_names)]
    if filtered.empty:
        return pd.DataFrame(columns=columns)

    filtered = filtered.drop_duplicates(
        subset=["category", "canonical_aspect", "polarity", "review_id"]
    )
    sampled = (
        filtered.sort_values(["category", "canonical_aspect", "polarity", "review_id"])
        .groupby(["category", "canonical_aspect", "polarity"], as_index=False)
        .head(examples_per_group)
    )
    joined = sampled.merge(
        reviews[["review_id", "text"]].drop_duplicates("review_id"), on="review_id"
    )
    joined["text"] = joined["text"].fillna("").astype(str).str.slice(0, max_chars)
    return joined[columns].reset_index(drop=True)


def build_topic_examples(
    topics: pd.DataFrame,
    reviews: pd.DataFrame,
    *,
    examples_per_topic: int = 5,
    max_chars: int = 400,
) -> pd.DataFrame:
    """Select up to examples_per_topic reviews per topic_id, preserving reassigned."""
    columns = ["topic_id", "review_id", "category", "reassigned", "text"]
    if topics.empty:
        return pd.DataFrame(columns=columns)
    work = topics.copy()
    if "reassigned" not in work.columns:
        work["reassigned"] = False
    sampled = (
        work.sort_values(["topic_id", "review_id"])
        .groupby("topic_id", as_index=False)
        .head(examples_per_topic)
    )
    joined = sampled.merge(
        reviews[["review_id", "text"]].drop_duplicates("review_id"), on="review_id"
    )
    joined["text"] = joined["text"].fillna("").astype(str).str.slice(0, max_chars)
    return joined[columns].reset_index(drop=True)


def _read_json_with_source(path: Path) -> dict[str, Any]:
    """Read a JSON file and attach its repo-relative source_file path."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return {"source_file": path.as_posix(), **data}
    return {"source_file": path.as_posix(), "value": data}


def build_models_summary(results_dir: str | Path) -> dict[str, Any]:
    """Aggregate archived metrics from docs/results/ with source paths and superseded list."""
    root = Path(results_dir)
    superseded: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        if "pre_label_fix" in path.name or "before_fix" in path.name:
            superseded.append(_read_json_with_source(path))

    def maybe(rel: str) -> dict[str, Any] | None:
        target = root / rel
        return _read_json_with_source(target) if target.is_file() else None

    return {
        "sentiment": {
            "baseline_best_params": maybe("sentiment-baseline/best_params.json"),
            "comparison_test": maybe("sentiment-baseline/comparison_distilbert_test.json"),
            "comparison_gold": maybe("sentiment-baseline/comparison_distilbert_gold.json"),
            "distilbert_test": maybe("sentiment-distilbert/metrics_test.json"),
            "distilbert_gold": maybe("sentiment-distilbert/metrics_gold.json"),
            "distilbert_confusion_matrix_test": maybe(
                "sentiment-distilbert/confusion_matrix_test.json"
            ),
        },
        "absa": {
            "ate_test": maybe("absa-ate/metrics_test.json"),
            "apc_test": maybe("absa-apc/metrics_test.json"),
            "end_to_end_test": maybe("absa-end-to-end/metrics_test.json"),
        },
        "ner": {
            "rules_test": maybe("ner-rules/metrics_test.json"),
            "spacy_test": maybe("ner-spacy/metrics_test.json"),
            "transformer_test": maybe("ner-transformer/metrics_test.json"),
            "paired_bootstrap": maybe("ner-comparison/paired_bootstrap.json"),
        },
        "api": {
            "benchmark": maybe("api/benchmark.json"),
        },
        "superseded": superseded,
    }


def run_build_dashboard_data(config: dict[str, Any]) -> dict[str, int]:
    """Build all precomputed dashboard artifacts atomically and return row counts."""
    data_cfg = config["data"]
    out_dir = Path(config["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    proc_train = pd.read_parquet(data_cfg["processed_train_path"])
    proc_val = pd.read_parquet(data_cfg["processed_val_path"])
    proc_reviews = pd.concat([proc_train, proc_val], ignore_index=True)

    export_train = pd.read_parquet(data_cfg["export_train_path"])
    export_val = pd.read_parquet(data_cfg["export_val_path"])
    export_reviews = pd.concat([export_train, export_val], ignore_index=True)

    counts: dict[str, int] = {}

    sent_by_cat = build_sentiment_by_category(proc_reviews)
    write_parquet_atomic(sent_by_cat, out_dir / "sentiment_by_category.parquet", index=False)
    counts["sentiment_by_category"] = len(sent_by_cat)

    trend = build_sentiment_trend(proc_reviews)
    if trend is not None:
        write_parquet_atomic(trend, out_dir / "sentiment_trend.parquet", index=False)
        counts["sentiment_trend"] = len(trend)
    else:
        LOGGER.info("Skipping sentiment_trend.parquet: no valid timestamp column.")
        counts["sentiment_trend"] = 0

    aspect_summary = pd.read_parquet(data_cfg["aspect_summary_path"])
    write_parquet_atomic(aspect_summary, out_dir / "aspect_summary.parquet", index=False)
    counts["aspect_summary"] = len(aspect_summary)

    aspects_norm = pd.read_parquet(data_cfg["aspects_normalized_path"])
    aspect_examples = build_aspect_examples(
        aspects_norm,
        aspect_summary,
        export_reviews,
        top_aspects=int(config["top_aspects_for_examples"]),
        examples_per_group=int(config["examples_per_group"]),
        max_chars=int(config["max_example_chars"]),
    )
    write_parquet_atomic(aspect_examples, out_dir / "aspect_examples.parquet", index=False)
    counts["aspect_examples"] = len(aspect_examples)

    topic_summary = pd.read_csv(data_cfg["topic_summary_path"])
    write_parquet_atomic(topic_summary, out_dir / "topic_summary.parquet", index=False)
    counts["topic_summary"] = len(topic_summary)

    topics_df = pd.read_parquet(data_cfg["topics_path"])
    topic_examples = build_topic_examples(
        topics_df,
        export_reviews,
        examples_per_topic=int(config["examples_per_group"]),
        max_chars=int(config["max_example_chars"]),
    )
    write_parquet_atomic(topic_examples, out_dir / "topic_examples.parquet", index=False)
    counts["topic_examples"] = len(topic_examples)

    models_summary = build_models_summary(data_cfg["results_dir"])
    payload = json.dumps(models_summary, ensure_ascii=False, indent=2) + "\n"

    def _write_summary(tmp: Path) -> None:
        tmp.write_text(payload, encoding="utf-8")

    atomic_write(out_dir / "models_summary.json", _write_summary)
    counts["superseded_files"] = len(models_summary["superseded"])

    for name, count in counts.items():
        LOGGER.info("dashboard_data %s: %d", name, count)
    return counts
