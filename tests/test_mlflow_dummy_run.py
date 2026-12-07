"""Phase 0 check: a dummy MLflow run is logged to a local SQLite store."""

from pathlib import Path

import mlflow


def test_dummy_run_is_logged_to_local_store(tmp_path: Path) -> None:
    """The SQLite tracking store records the dummy parameter and metric."""
    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = "phase-0-dummy"
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="dummy") as run:
        mlflow.log_param("seed", 42)
        mlflow.log_metric("dummy_metric", 1.0)
        run_id = run.info.run_id

    client = mlflow.MlflowClient(tracking_uri)
    logged = client.get_run(run_id)

    assert db_path.exists()
    assert logged.data.params["seed"] == "42"
    assert logged.data.metrics["dummy_metric"] == 1.0
