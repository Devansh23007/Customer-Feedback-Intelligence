"""Compare saved-model predictions with a paired macro-F1 bootstrap.

The baseline export command only loads the saved final model. It never
re-tunes hyperparameters or selects a model on TEST or gold predictions.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cfip.models.baseline import LABELS, eligible_rows
from cfip.utils.config import load_yaml
from cfip.utils.io import write_parquet_atomic

LOGGER = logging.getLogger(__name__)
PREDICTION_COLUMNS = ["review_id", "y_true", "y_pred"]


def _macro_f1_from_counts(matrices: np.ndarray) -> np.ndarray:
    """Compute macro-F1 from one or multiple confusion matrices."""
    true_positive = np.diagonal(matrices, axis1=-2, axis2=-1)
    predicted = matrices.sum(axis=-2)
    actual = matrices.sum(axis=-1)
    denominator = predicted + actual
    scores = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(true_positive, dtype=float),
        where=denominator != 0,
    )
    return np.asarray(scores.mean(axis=-1), dtype=float)


def paired_bootstrap_macro_f1_difference(
    first: pd.DataFrame,
    second: pd.DataFrame,
    *,
    labels: list[str] = LABELS,
    resamples: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, float | int]:
    """Estimate second-minus-first macro-F1 with paired row resampling."""
    if resamples < 1 or not 0 < confidence_level < 1:
        raise ValueError("resamples must be positive and confidence_level must be between 0 and 1")
    required = set(PREDICTION_COLUMNS)
    for name, frame in (("first", first), ("second", second)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} predictions missing columns: {', '.join(sorted(missing))}")
        if frame["review_id"].isna().any() or frame["review_id"].duplicated().any():
            raise ValueError(f"{name} review_id values must be non-null and unique")
    left = first[PREDICTION_COLUMNS].sort_values("review_id").reset_index(drop=True)
    right = second[PREDICTION_COLUMNS].sort_values("review_id").reset_index(drop=True)
    if not left["review_id"].equals(right["review_id"]):
        raise ValueError("Prediction files must contain the same review_ids")
    if not left["y_true"].equals(right["y_true"]):
        raise ValueError("Prediction files disagree on y_true labels")
    label_to_id = {label: index for index, label in enumerate(labels)}
    unknown = (
        set(left["y_true"].unique()) | set(left["y_pred"].unique()) | set(right["y_pred"].unique())
    ).difference(labels)
    if unknown:
        raise ValueError(f"Prediction files contain unknown labels: {', '.join(sorted(unknown))}")
    y_true = left["y_true"].map(label_to_id).to_numpy(dtype=int)
    first_pred = left["y_pred"].map(label_to_id).to_numpy(dtype=int)
    second_pred = right["y_pred"].map(label_to_id).to_numpy(dtype=int)
    class_count = len(labels)
    joint_counts = np.zeros((class_count, class_count, class_count), dtype=np.int64)
    np.add.at(joint_counts, (y_true, first_pred, second_pred), 1)
    first_matrix = joint_counts.sum(axis=2)
    second_matrix = joint_counts.sum(axis=1)
    observed = float(_macro_f1_from_counts(second_matrix) - _macro_f1_from_counts(first_matrix))
    rng = np.random.default_rng(seed)
    probabilities = joint_counts.ravel() / joint_counts.sum()
    sampled = rng.multinomial(len(y_true), probabilities, size=resamples).reshape(
        resamples,
        class_count,
        class_count,
        class_count,
    )
    first_samples = sampled.sum(axis=3)
    second_samples = sampled.sum(axis=2)
    differences = _macro_f1_from_counts(second_samples) - _macro_f1_from_counts(first_samples)
    alpha = (1.0 - confidence_level) / 2
    lower, upper = np.quantile(differences, [alpha, 1.0 - alpha])
    return {
        "first_macro_f1": float(_macro_f1_from_counts(first_matrix)),
        "second_macro_f1": float(_macro_f1_from_counts(second_matrix)),
        "macro_f1_difference_second_minus_first": observed,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "resamples": resamples,
    }


def _baseline_probabilities(model: Any, texts: pd.Series, labels: list[str]) -> np.ndarray:
    """Return probability columns; LinearSVC margins use softmax and are uncalibrated."""
    estimator = model.named_steps["classifier"]
    classes = [str(label) for label in estimator.classes_]
    if hasattr(model, "predict_proba"):
        raw = np.asarray(model.predict_proba(texts), dtype=float)
    else:
        margins = np.asarray(model.decision_function(texts), dtype=float)
        if margins.ndim == 1:
            margins = np.column_stack([-margins, margins])
        shifted = margins - margins.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        raw = exponentials / exponentials.sum(axis=1, keepdims=True)
    columns = [classes.index(label) for label in labels]
    return raw[:, columns]


def write_saved_baseline_predictions(
    config_path: str | Path,
    *,
    split: str,
    model_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Write test or gold predictions from the saved final baseline without re-tuning."""
    if split not in {"test", "gold"}:
        raise ValueError("split must be either 'test' or 'gold'")
    config = load_yaml(config_path)
    model_dir = Path(config["training"]["model_dir"])
    best_path = model_dir / "best_params.json"
    if model_path is None:
        if not best_path.exists():
            raise FileNotFoundError(f"Saved baseline metadata is missing: {best_path}")
        best = json.loads(best_path.read_text(encoding="utf-8"))
        model_path = model_dir / f"{best['model']}.pkl"
    with Path(model_path).open("rb") as stream:
        model = pickle.load(stream)
    if split == "test":
        data = eligible_rows(
            pd.read_parquet(config["data"]["test_path"]),
            expected_split="test",
        )
        true_label_column = "label"
    else:
        data = pd.read_csv(config["gold"]["path"], keep_default_na=False)
        if data["human_label"].astype(str).str.strip().eq("").any():
            raise ValueError("Gold file is incomplete; human_label must be filled")
        true_label_column = "human_label"
    labels = list(LABELS)
    prediction = pd.DataFrame(
        {
            "review_id": data["review_id"].astype(str),
            "y_true": data[true_label_column].astype(str),
            "y_pred": model.predict(data["text"]),
        }
    )
    probabilities = _baseline_probabilities(model, data["text"], labels)
    for index, label in enumerate(labels):
        prediction[f"prob_{label}"] = probabilities[:, index]
    destination = Path(output_path) if output_path else model_dir / f"predictions_{split}.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(prediction, destination, index=False)
    LOGGER.info(
        "Wrote %s predictions from the saved baseline model to %s; no tuning was performed",
        len(prediction),
        destination,
    )
    return prediction


def main() -> None:
    """Compare predictions or export saved-baseline predictions for paired analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--first", required=True)
    compare_parser.add_argument("--second", required=True)
    compare_parser.add_argument("--output", default=None)
    compare_parser.add_argument("--seed", type=int, default=42)
    compare_parser.add_argument("--resamples", type=int, default=1000)
    compare_parser.add_argument("--confidence-level", type=float, default=0.95)
    baseline_parser = subparsers.add_parser("baseline-predictions")
    baseline_parser.add_argument("--config", default="configs/sentiment_baseline.yaml")
    baseline_parser.add_argument("--model", default=None)
    baseline_parser.add_argument("--split", choices=("test", "gold"), required=True)
    baseline_parser.add_argument("--output", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.action == "baseline-predictions":
        write_saved_baseline_predictions(
            args.config,
            split=args.split,
            model_path=args.model,
            output_path=args.output,
        )
        return
    result = paired_bootstrap_macro_f1_difference(
        pd.read_parquet(args.first),
        pd.read_parquet(args.second),
        resamples=args.resamples,
        seed=args.seed,
        confidence_level=args.confidence_level,
    )
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    LOGGER.info("Paired comparison: %s", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
