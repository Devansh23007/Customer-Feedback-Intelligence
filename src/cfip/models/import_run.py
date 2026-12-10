"""Import a completed remote transformer run into local SQLite MLflow."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from cfip.models.transformer import validate_run_summary

LOGGER = logging.getLogger(__name__)


def import_run(run_dir: str | Path, *, tracking_uri: str | None = None) -> str:
    """Log a completed run directory and its artifacts to the configured MLflow store."""
    directory = Path(run_dir)
    summary_path = directory / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Run summary is missing: {summary_path}")
    summary: dict[str, Any] = validate_run_summary(
        json.loads(summary_path.read_text(encoding="utf-8"))
    ).model_dump(mode="json")
    metrics_candidates = [
        directory / "metrics_test.json",
        directory / "end_to_end_metrics_test.json",
    ]
    metrics = {}
    for metrics_path in metrics_candidates:
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            break
    import mlflow

    uri = tracking_uri or str(
        summary.get("config", {}).get("mlflow", {}).get("tracking_uri", "sqlite:///mlflow.db")
    )
    experiment = str(
        summary.get("config", {}).get("mlflow", {}).get("experiment", "sentiment-transformers")
    )
    phase = str(summary.get("phase", summary.get("config", {}).get("phase", "2A")))
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"import-{summary['model_name']}") as run:
        mlflow.set_tags(
            {
                "git_sha": summary.get("git_sha") or "unknown",
                "split_hash": summary.get("split_manifest_hash") or "unknown",
                "phase": phase,
            }
        )
        mlflow.log_params({"model_name": summary["model_name"], "seed": summary["seed"]})
        for key, value in _flatten_numeric(metrics).items():
            mlflow.log_metric(key, value)
        mlflow.log_artifact(str(summary_path))
        for artifact in (
            "metrics_test.json",
            "metrics_val.json",
            "end_to_end_metrics_test.json",
            "classification_report_test.json",
            "confusion_matrix_test.json",
            "predictions_test.parquet",
            "metrics_gold.json",
            "classification_report_gold.json",
            "confusion_matrix_gold.json",
            "predictions_gold.parquet",
        ):
            candidate = directory / artifact
            if candidate.is_file():
                mlflow.log_artifact(str(candidate))
        for artifact_dir in ("best_model",):
            candidate_dir = directory / artifact_dir
            if candidate_dir.is_dir():
                mlflow.log_artifacts(str(candidate_dir), artifact_path=artifact_dir)
        run_id = str(run.info.run_id)
    LOGGER.info("Imported run %s into %s", run_id, uri)
    return run_id


def _flatten_numeric(payload: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Flatten nested metric groups into MLflow-compatible numeric metric names."""
    values: dict[str, float] = {}
    for key, value in payload.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, dict):
            values.update(_flatten_numeric(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            values[name] = float(value)
    return values


def main() -> None:
    """Import a completed run directory into local MLflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_id = import_run(args.run_dir, tracking_uri=args.tracking_uri)
    LOGGER.info("MLflow run ID: %s", run_id)


if __name__ == "__main__":
    main()
