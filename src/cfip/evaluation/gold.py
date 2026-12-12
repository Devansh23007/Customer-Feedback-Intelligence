"""Sampling and scoring a human-labeled sentiment audit subset."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from cfip.data.ingest import map_rating_to_label
from cfip.evaluation.metrics import classification_metrics
from cfip.utils.config import load_yaml
from cfip.utils.io import write_csv_atomic

LOGGER = logging.getLogger(__name__)
LABELS = ["neg", "neu", "pos"]
GOLD_COLUMNS = ["review_id", "text", "derived_label", "human_label"]


def sample_gold_reviews(
    test_frame: pd.DataFrame,
    *,
    per_class: int,
    seed: int,
) -> pd.DataFrame:
    """Sample equal counts per rating-derived class from eligible test rows."""
    required = {"review_id", "source", "split", "rating", "label", "text"}
    missing = required.difference(test_frame.columns)
    if missing:
        raise ValueError(f"Test data missing columns: {', '.join(sorted(missing))}")
    eligible = test_frame.loc[test_frame["source"].eq("amazon")].copy()
    if eligible["split"].ne("test").any():
        raise ValueError("Gold sampling accepts TEST rows only")
    expected = eligible["rating"].map(map_rating_to_label)
    if eligible["label"].fillna("<null>").ne(expected.fillna("<null>")).any():
        raise ValueError("Amazon TEST labels must match their rating-derived labels")
    eligible = eligible.loc[eligible["label"].isin(LABELS)]
    samples = []
    for label in LABELS:
        class_frame = eligible.loc[eligible["label"].eq(label)]
        if len(class_frame) < per_class:
            raise ValueError(f"Need {per_class} test reviews for {label}; found {len(class_frame)}")
        samples.append(class_frame.sample(n=per_class, random_state=seed))
    result = pd.concat(samples, ignore_index=True)
    result = result.rename(columns={"label": "derived_label"})
    result["human_label"] = ""
    return result[GOLD_COLUMNS].sample(frac=1, random_state=seed).reset_index(drop=True)


def evaluate_gold_file(
    path: str | Path,
    *,
    seed: int,
    resamples: int = 1000,
) -> dict[str, Any] | None:
    """Score a completed gold CSV or return None when human labels are incomplete."""
    gold = pd.read_csv(path, keep_default_na=False)
    missing = set(GOLD_COLUMNS).difference(gold.columns)
    if missing:
        raise ValueError(f"Gold file missing columns: {', '.join(sorted(missing))}")
    complete = gold["human_label"].astype(str).str.strip().ne("")
    if not complete.all():
        return None
    invalid = set(gold["human_label"].unique()).difference(LABELS)
    if invalid:
        raise ValueError(f"Invalid human labels: {', '.join(sorted(invalid))}")
    result = classification_metrics(
        gold["human_label"],
        gold["derived_label"],
        labels=LABELS,
        resamples=resamples,
        seed=seed,
    )
    result["agreement_rate"] = float(gold["derived_label"].eq(gold["human_label"]).mean())
    return result


def _read_config(path: str) -> dict[str, Any]:
    """Read a baseline config for gold subset paths and seed."""
    return load_yaml(path)


def main() -> None:
    """Sample a TODO annotation CSV or evaluate its completed human labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sample", "evaluate"))
    parser.add_argument("--config", default="configs/sentiment_baseline.yaml")
    parser.add_argument("--input", default=None, help="Gold CSV path for evaluation")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = _read_config(args.config)
    gold_config = config["gold"]
    if args.action == "sample":
        test = pd.read_parquet(config["data"]["test_path"])
        sampled = sample_gold_reviews(
            test,
            per_class=int(gold_config["per_class"]),
            seed=int(config["seed"]),
        )
        output = Path(gold_config["path"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_csv_atomic(sampled, output, index=False)
        LOGGER.info(
            "Wrote %s TODO annotations to %s (100 per class; intentionally oversamples neg/neu)",
            len(sampled),
            output,
        )
        return
    gold_path = Path(args.input) if args.input else Path(gold_config["path"])
    metrics = evaluate_gold_file(gold_path, seed=int(config["seed"]))
    if metrics is None:
        LOGGER.info("Gold labels are incomplete; fill every human_label cell before evaluation.")
        return
    LOGGER.info("Derived-label agreement: %.4f", metrics["agreement_rate"])
    LOGGER.info(
        "Gold subset metrics (separate from rating-derived test metrics): "
        "macro-F1 %.4f; accuracy %.4f",
        metrics["macro_f1"],
        metrics["accuracy"],
    )
    LOGGER.info(
        "Gold subset macro-F1 95%% CI: [%.4f, %.4f]; per-class report: %s",
        metrics["macro_f1_ci_lower"],
        metrics["macro_f1_ci_upper"],
        json.dumps(metrics["per_class"], sort_keys=True),
    )


if __name__ == "__main__":
    main()
