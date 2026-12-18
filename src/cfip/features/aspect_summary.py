"""Summarize normalized ABSA aspects into complaint counts by category and overall."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import write_parquet_atomic

LOGGER = logging.getLogger(__name__)
TIMESTAMP_COLUMNS = ("timestamp", "created_at", "review_date", "date")


def summarize_aspects(frame: pd.DataFrame, *, min_mentions: int = 30) -> pd.DataFrame:
    """Aggregate valid ABSA mentions into per-category and ALL complaint summaries."""
    if min_mentions < 1:
        raise ValueError("min_mentions must be positive")
    aspect_col = (
        "canonical_aspect_final"
        if "canonical_aspect_final" in frame.columns
        else "canonical_aspect"
    )
    required = {"review_id", "category", "polarity", aspect_col}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Aspect input missing columns: {', '.join(sorted(missing))}")

    keep = pd.Series(True, index=frame.index)
    for flag in ("is_dropped", "is_generic", "is_rare"):
        if flag in frame.columns:
            keep &= ~frame[flag].fillna(False).astype(bool)

    aspects = frame[aspect_col].fillna("").astype(str).str.strip()
    keep &= aspects.ne("")
    filtered = frame.loc[keep, ["review_id", "category", "polarity"]].copy()
    filtered["canonical_aspect"] = aspects.loc[keep]

    columns = [
        "category",
        "canonical_aspect",
        "mentions",
        "pos",
        "neu",
        "neg",
        "neg_share",
        "review_count",
    ]
    if filtered.empty:
        return pd.DataFrame(columns=columns)

    filtered["polarity"] = filtered["polarity"].fillna("").astype(str).str.lower()
    filtered["pos"] = filtered["polarity"].eq("pos").astype(int)
    filtered["neu"] = filtered["polarity"].eq("neu").astype(int)
    filtered["neg"] = filtered["polarity"].eq("neg").astype(int)

    def _agg(df: pd.DataFrame, category_value: str | None = None) -> pd.DataFrame:
        group_cols = (
            ["canonical_aspect"] if category_value is not None else ["category", "canonical_aspect"]
        )
        grouped = df.groupby(group_cols, as_index=False).agg(
            mentions=("canonical_aspect", "size"),
            pos=("pos", "sum"),
            neu=("neu", "sum"),
            neg=("neg", "sum"),
            review_count=("review_id", "nunique"),
        )
        if category_value is not None:
            grouped["category"] = category_value
        grouped = grouped.loc[grouped["mentions"].ge(min_mentions)].copy()
        grouped["neg_share"] = grouped["neg"] / grouped["mentions"]
        return grouped[columns]

    parts = [_agg(filtered, category_value="ALL"), _agg(filtered, category_value=None)]
    result = pd.concat(parts, ignore_index=True)
    return result.sort_values(
        ["category", "neg", "mentions", "canonical_aspect"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)


def _find_timestamp_column(paths: Sequence[str | Path]) -> str | None:
    """Return the first timestamp column present in configured review exports, if any."""
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        for col in TIMESTAMP_COLUMNS:
            if col in frame.columns:
                return col
    return None


def run_aspect_summary(config: dict[str, Any]) -> dict[str, Any]:
    """Run aspect summary aggregation, optional timestamp trends, and top-complaint logging."""
    aspects_frame = pd.read_parquet(config["data"]["input_path"])
    min_mentions = int(config.get("min_mentions", 30))
    top_n = int(config.get("top_n", 30))
    summary = summarize_aspects(aspects_frame, min_mentions=min_mentions)
    summary_path = Path(config["output"]["summary_path"])
    write_parquet_atomic(summary, summary_path, index=False)

    export_paths = [str(p) for p in config["data"].get("review_export_paths", [])]
    ts_col = _find_timestamp_column(export_paths)
    trends_written = False
    if ts_col is None:
        LOGGER.info("Skipping aspect_trends.parquet: no timestamp column in review exports.")
    else:
        exports = pd.concat(
            [
                pd.read_parquet(p, columns=["review_id", ts_col])
                for p in export_paths
                if Path(p).exists()
            ],
            ignore_index=True,
        ).drop_duplicates("review_id")
        merged = aspects_frame.merge(exports, on="review_id", how="inner")
        merged["period"] = (
            pd.to_datetime(merged[ts_col], errors="coerce").dt.to_period("M").astype(str)
        )
        trends = merged.groupby(["category", "period"], as_index=False).agg(
            mentions=("review_id", "size")
        )
        write_parquet_atomic(trends, config["output"]["trends_path"], index=False)
        trends_written = True

    for cat in ["ALL", *sorted(c for c in summary["category"].unique() if c != "ALL")]:
        top = summary.loc[summary["category"].eq(cat)].head(top_n)
        LOGGER.info("Top %d negative aspects [%s]:", top_n, cat)
        for row in top.itertuples(index=False):
            LOGGER.info(
                "  %-25s neg=%4d mentions=%5d neg_share=%.3f reviews=%4d",
                row.canonical_aspect,
                int(row.neg),
                int(row.mentions),
                float(row.neg_share),
                int(row.review_count),
            )

    return {"summary": summary, "trends_written": trends_written}


def main() -> None:
    """CLI entry point for ABSA complaint summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/aspect_summary.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_yaml(args.config)
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(config, args.override)
    run_aspect_summary(config)


if __name__ == "__main__":
    main()
