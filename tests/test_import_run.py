"""Local integration check for importing a finished notebook run."""

import json
from pathlib import Path

from mlflow import MlflowClient

from cfip.models.import_run import import_run


def test_import_run_logs_artifacts_metrics_and_phase_tags(tmp_path: Path) -> None:
    run_dir = tmp_path / "finished-run"
    run_dir.mkdir()
    summary = {
        "model_name": "tiny-local",
        "config": {"mlflow": {"experiment": "import-run-test"}},
        "seed": 3,
        "git_sha": "abc123",
        "split_manifest_hash": "d" * 64,
        "data_file_hashes": {},
        "library_versions": {},
        "per_epoch_val_metrics": [],
        "gpu_name": None,
        "train_time_seconds": 0.0,
        "token_length_stats": {"p50": 2.0, "p95": 3.0, "p99": 4.0},
        "class_weights": None,
        "best_epoch": 1,
        "best_val_macro_f1": 0.7,
        "output_dir": str(run_dir),
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "metrics_test.json").write_text(
        json.dumps({"accuracy": 0.8, "macro_f1": 0.7, "per_class": {"pos": {"f1-score": 0.7}}}),
        encoding="utf-8",
    )
    tracking_uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"

    run_id = import_run(run_dir, tracking_uri=tracking_uri)

    logged = MlflowClient(tracking_uri).get_run(run_id)
    assert logged.data.tags["phase"] == "2A"
    assert logged.data.tags["git_sha"] == "abc123"
    assert logged.data.tags["split_hash"] == "d" * 64
    assert logged.data.metrics["macro_f1"] == 0.7
