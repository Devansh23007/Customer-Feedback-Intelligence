"""Train, tune, and evaluate classical sentiment baselines."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from cfip.data.ingest import map_rating_to_label
from cfip.evaluation.metrics import classification_metrics
from cfip.utils.config import load_yaml
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
LABELS = ["neg", "neu", "pos"]


def validate_eligible_rows(frame: pd.DataFrame, *, expected_split: str) -> pd.DataFrame:
    """Reject any row not in the Amazon rating-derived sentiment subset."""
    required = {"source", "split", "rating", "label", "text"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Model data missing columns: {', '.join(sorted(missing))}")
    eligible = frame["source"].eq("amazon") & frame["split"].eq(expected_split)
    eligible &= frame["label"].isin(LABELS) & frame["text"].notna()
    derived = frame["rating"].map(map_rating_to_label)
    eligible &= frame["label"].eq(derived)
    if not eligible.all():
        raise ValueError(
            f"{expected_split} frame contains rows outside eligible Amazon labeled rows"
        )
    if frame.empty:
        raise ValueError(f"No eligible rows found for {expected_split}")
    return frame


def eligible_rows(frame: pd.DataFrame, *, expected_split: str) -> pd.DataFrame:
    """Select only Amazon rating-labeled rows for the requested split."""
    required = {"source", "split", "rating", "label", "text"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Model data missing columns: {', '.join(sorted(missing))}")
    mask = frame["source"].eq("amazon") & frame["split"].eq(expected_split)
    mask &= frame["label"].isin(LABELS) & frame["text"].notna()
    mask &= frame["rating"].map(map_rating_to_label).eq(frame["label"])
    result = frame.loc[mask].copy().reset_index(drop=True)
    return validate_eligible_rows(result, expected_split=expected_split)


def build_pipeline(
    config: dict[str, Any],
    *,
    estimator_name: str,
    c_value: float,
) -> Pipeline:
    """Create a configured TF-IDF and class-weighted classifier pipeline."""
    vectorizer_config = config["model"]["tfidf"]
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(int(value) for value in vectorizer_config["ngram_range"]),
        min_df=int(vectorizer_config["min_df"]),
        sublinear_tf=bool(vectorizer_config["sublinear_tf"]),
        max_features=int(vectorizer_config["max_features"]),
    )
    if estimator_name == "logistic_regression":
        estimator = LogisticRegression(
            C=c_value,
            class_weight=config["model"]["class_weight"],
            max_iter=int(config["model"]["logistic_regression"]["max_iter"]),
            random_state=int(config["seed"]),
        )
    elif estimator_name == "linear_svc":
        estimator = LinearSVC(
            C=c_value,
            class_weight=config["model"]["class_weight"],
            max_iter=int(config["model"]["linear_svc"]["max_iter"]),
        )
    else:
        raise ValueError(f"Unsupported baseline estimator: {estimator_name}")
    return Pipeline([("tfidf", vectorizer), ("classifier", estimator)])


def _git_sha() -> str:
    """Read the current commit ID without contacting a remote."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _split_hash(path: str | Path) -> str:
    """Read the saved manifest SHA-256 token."""
    return Path(path).read_text(encoding="utf-8").split()[0]


def _log_validation_run(
    *,
    config: dict[str, Any],
    estimator_name: str,
    c_value: float,
    y_true: pd.Series,
    y_pred: Any,
) -> None:
    """Log candidate validation metrics and supporting artifacts to MLflow."""
    metric_result = classification_metrics(
        y_true,
        y_pred,
        labels=LABELS,
        resamples=int(config["training"]["bootstrap_resamples"]),
        seed=int(config["seed"]),
        confidence_level=float(config["training"]["confidence_level"]),
    )
    with mlflow.start_run(run_name=f"sentiment-tfidf-{estimator_name}-C{c_value:g}-v1-val"):
        mlflow.log_params(
            {
                "model": estimator_name,
                "C": c_value,
                "seed": int(config["seed"]),
                "split": "val",
            }
        )
        mlflow.log_metrics(
            {
                "val_accuracy": metric_result["accuracy"],
                "val_macro_f1": metric_result["macro_f1"],
                "val_macro_f1_ci_lower": metric_result["macro_f1_ci_lower"],
                "val_macro_f1_ci_upper": metric_result["macro_f1_ci_upper"],
            }
        )
        mlflow.log_dict(config, "config.json")
        mlflow.log_dict(metric_result["classification_report"], "classification_report.json")
        mlflow.log_dict(
            {"labels": LABELS, "matrix": metric_result["confusion_matrix"].tolist()},
            "confusion_matrix.json",
        )
        mlflow.set_tags(
            {
                "git_sha": _git_sha(),
                "split_hash": _split_hash(config["data"]["split_hash_path"]),
                "phase": "1B",
            }
        )


def run_baseline(config_path: str | Path) -> dict[str, Any]:
    """Tune on train/validation and save the selected model without opening test data."""
    config = load_yaml(config_path)
    set_seed(int(config["seed"]))
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    train = eligible_rows(pd.read_parquet(config["data"]["train_path"]), expected_split="train")
    validation = eligible_rows(pd.read_parquet(config["data"]["val_path"]), expected_split="val")
    candidates: list[tuple[float, str, float, Pipeline, Any]] = []
    for estimator_name in config["model"]["candidates"]:
        c_values = config["model"][estimator_name]["c_grid"]
        for c_value in c_values:
            pipeline = build_pipeline(config, estimator_name=estimator_name, c_value=float(c_value))
            pipeline.fit(train["text"], train["label"])
            predictions = pipeline.predict(validation["text"])
            score = float(
                f1_score(validation["label"], predictions, labels=LABELS, average="macro")
            )
            candidates.append((score, estimator_name, float(c_value), pipeline, predictions))
            _log_validation_run(
                config=config,
                estimator_name=estimator_name,
                c_value=float(c_value),
                y_true=validation["label"],
                y_pred=predictions,
            )
            LOGGER.info("Validation macro-F1: %s C=%s score=%.4f", estimator_name, c_value, score)
    score, estimator_name, c_value, best_pipeline, val_predictions = max(
        candidates, key=lambda item: (item[0], item[1], -item[2])
    )
    model_dir = Path(config["training"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{estimator_name}.pkl"
    with model_path.open("wb") as model_file:
        pickle.dump(best_pipeline, model_file)
    val_metrics = classification_metrics(
        validation["label"],
        val_predictions,
        labels=LABELS,
        resamples=int(config["training"]["bootstrap_resamples"]),
        seed=int(config["seed"]),
        confidence_level=float(config["training"]["confidence_level"]),
    )
    best_params = {"model": estimator_name, "C": c_value, "validation_macro_f1": score}
    best_params_path = model_dir / "best_params.json"
    best_params_path.write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    logistic_best = max(
        (candidate for candidate in candidates if candidate[1] == "logistic_regression"),
        key=lambda candidate: (candidate[0], -candidate[2]),
    )
    logistic_params_path = model_dir / "logistic_regression_best_params.json"
    logistic_params_path.write_text(
        json.dumps({"model": logistic_best[1], "C": logistic_best[2]}, indent=2),
        encoding="utf-8",
    )
    with mlflow.start_run(run_name=f"sentiment-tfidf-{estimator_name}-C{c_value:g}-v1"):
        mlflow.log_params({"model": estimator_name, "C": c_value, "seed": int(config["seed"])})
        mlflow.log_metrics({"val_macro_f1": score, "val_accuracy": val_metrics["accuracy"]})
        mlflow.log_dict(config, "config.json")
        mlflow.log_dict(val_metrics["classification_report"], "classification_report_val.json")
        mlflow.log_dict(
            {"labels": LABELS, "matrix": val_metrics["confusion_matrix"].tolist()},
            "confusion_matrix_val.json",
        )
        mlflow.log_artifact(str(best_params_path))
        mlflow.log_artifact(str(logistic_params_path))
        mlflow.log_artifact(str(model_path))
        mlflow.set_tags(
            {
                "git_sha": _git_sha(),
                "split_hash": _split_hash(config["data"]["split_hash_path"]),
                "phase": "1B",
            }
        )
    return {"model": estimator_name, "C": c_value, "validation": val_metrics}


def evaluate_saved_model_on_test(config_path: str | Path) -> dict[str, Any]:
    """Evaluate the selected saved model once on eligible test rows and log the run."""
    config = load_yaml(config_path)
    model_dir = Path(config["training"]["model_dir"])
    best_params_path = model_dir / "best_params.json"
    if not best_params_path.exists():
        raise FileNotFoundError("Run baseline tuning first; no selected model metadata exists")
    best_params = json.loads(best_params_path.read_text(encoding="utf-8"))
    model_path = model_dir / f"{best_params['model']}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Selected baseline model is missing: {model_path}")
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    test = eligible_rows(pd.read_parquet(config["data"]["test_path"]), expected_split="test")
    predictions = model.predict(test["text"])
    metrics = classification_metrics(
        test["label"],
        predictions,
        labels=LABELS,
        resamples=int(config["training"]["bootstrap_resamples"]),
        seed=int(config["seed"]),
        confidence_level=float(config["training"]["confidence_level"]),
    )
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    with mlflow.start_run(
        run_name=f"sentiment-tfidf-{best_params['model']}-C{best_params['C']:g}-v1-test"
    ):
        mlflow.log_params(
            {
                "model": best_params["model"],
                "C": best_params["C"],
                "seed": int(config["seed"]),
                "split": "test",
            }
        )
        mlflow.log_metrics(
            {
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1": metrics["macro_f1"],
                "test_macro_f1_ci_lower": metrics["macro_f1_ci_lower"],
                "test_macro_f1_ci_upper": metrics["macro_f1_ci_upper"],
            }
        )
        mlflow.log_dict(config, "config.json")
        mlflow.log_dict(metrics["classification_report"], "classification_report_test.json")
        mlflow.log_dict(
            {"labels": LABELS, "matrix": metrics["confusion_matrix"].tolist()},
            "confusion_matrix_test.json",
        )
        mlflow.log_artifact(str(model_path))
        mlflow.set_tags(
            {
                "git_sha": _git_sha(),
                "split_hash": _split_hash(config["data"]["split_hash_path"]),
                "phase": "1B",
            }
        )
    LOGGER.info(
        "Final test metrics: accuracy=%.4f macro-F1=%.4f 95%% CI=[%.4f, %.4f]",
        metrics["accuracy"],
        metrics["macro_f1"],
        metrics["macro_f1_ci_lower"],
        metrics["macro_f1_ci_upper"],
    )
    return metrics


def main() -> None:
    """Tune without test access or, with --eval-test, evaluate the saved model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sentiment_baseline.yaml")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.eval_test:
        evaluate_saved_model_on_test(args.config)
    else:
        run_baseline(args.config)


if __name__ == "__main__":
    main()
