"""Audit source and split label coverage before sentiment modeling."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from cfip.data.ingest import map_rating_to_label
from cfip.utils.config import load_yaml

LOGGER = logging.getLogger(__name__)
SPLIT_NAMES = ("train", "val", "test")
REQUIRED_COLUMNS = {"source", "split", "rating", "label"}


def audit_frames(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize row counts, null-label shares, and label counts per source/split."""
    rows: list[dict[str, object]] = []
    for expected_split, frame in frames.items():
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"{expected_split} data missing columns: {', '.join(sorted(missing))}")
        observed = frame.copy()
        observed["split"] = observed["split"].fillna(expected_split)
        for (source, split), group in observed.groupby(["source", "split"], dropna=False):
            labels = group["label"].value_counts(dropna=False)
            labeled_count = int(group["label"].notna().sum())
            rows.append(
                {
                    "source": str(source),
                    "split": str(split),
                    "rows": len(group),
                    "null_label_share": float(group["label"].isna().mean()),
                    "neg": int(labels.get("neg", 0)),
                    "neu": int(labels.get("neu", 0)),
                    "pos": int(labels.get("pos", 0)),
                    "neg_share_labeled": labels.get("neg", 0) / labeled_count
                    if labeled_count
                    else 0.0,
                    "neu_share_labeled": labels.get("neu", 0) / labeled_count
                    if labeled_count
                    else 0.0,
                    "pos_share_labeled": labels.get("pos", 0) / labeled_count
                    if labeled_count
                    else 0.0,
                    "other_non_null": int(
                        group["label"].notna().sum()
                        - labels.get("neg", 0)
                        - labels.get("neu", 0)
                        - labels.get("pos", 0)
                    ),
                }
            )
    return pd.DataFrame(rows).sort_values(["source", "split"], ignore_index=True)


def validate_rating_labels(frame: pd.DataFrame) -> None:
    """Ensure Amazon labels are rating-derived and other sources remain unlabeled."""
    amazon = frame.loc[frame["source"].eq("amazon")]
    expected = amazon["rating"].map(map_rating_to_label)
    mismatch = amazon["label"].fillna("<null>").ne(expected.fillna("<null>"))
    if mismatch.any():
        raise ValueError(f"{int(mismatch.sum())} Amazon labels do not match the rating mapping")
    non_amazon_labeled = frame.loc[frame["source"].ne("amazon"), "label"].notna()
    if non_amazon_labeled.any():
        raise ValueError(
            "Non-Amazon rows contain labels; audit their derivation before training or evaluation"
        )


def run_audit(config_path: str | Path) -> pd.DataFrame:
    """Read configured split parquet files, audit label eligibility, and log the report."""
    config = load_yaml(config_path)
    data = config["data"]
    frames = {
        split: pd.read_parquet(data[f"{split}_path"])
        for split in SPLIT_NAMES
        if Path(data[f"{split}_path"]).exists()
    }
    if set(frames) != set(SPLIT_NAMES):
        missing = sorted(set(SPLIT_NAMES).difference(frames))
        raise FileNotFoundError(f"Missing processed split files: {', '.join(missing)}")
    combined = pd.concat(frames.values(), ignore_index=True)
    validate_rating_labels(combined)
    report = audit_frames(frames)
    eligible = combined["source"].eq("amazon") & combined["label"].notna()
    LOGGER.info(
        "Eligible sentiment rows: Amazon rows with rating-derived labels (%s)", int(eligible.sum())
    )
    LOGGER.info("Non-Amazon labels: none; SemEval and Twitter excluded from headline metrics")
    LOGGER.info("\n%s", report.to_string(index=False))
    return report


def main() -> None:
    """Run the label audit CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sentiment_baseline.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_audit(args.config)


if __name__ == "__main__":
    main()
