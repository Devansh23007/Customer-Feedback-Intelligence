"""Offline validation tests for Dockerfiles, compose, .dockerignore, and serving_docker.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_docker_compose_structure_and_security() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"api", "dashboard", "mlflow"} <= set(services)

    api = services["api"]
    assert "8000:8000" in api["ports"]
    assert api["environment"]["HF_HUB_OFFLINE"] == "1"
    assert "./models:/app/models:ro" in api["volumes"]
    assert api["healthcheck"]["start_period"] == "90s"

    dashboard = services["dashboard"]
    assert "8501:8501" in dashboard["ports"]
    assert "./data/insights/dashboard:/app/data/insights/dashboard:ro" in dashboard["volumes"]
    assert dashboard["depends_on"]["api"]["condition"] == "service_healthy"

    mlflow = services["mlflow"]
    assert "tracking" in mlflow["profiles"]
    assert "mlflow-data:/mlflow" in mlflow["volumes"]

    for svc in services.values():
        for vol in svc.get("volumes", []):
            host_part = str(vol).split(":", 1)[0]
            assert not host_part.startswith(("C:", "/", "\\"))


def test_dockerignore_excludes_data_and_models() -> None:
    lines = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert {"data/", "models/", "mlruns/", "mlflow.db", ".venv/", ".git/"} <= lines


def test_serving_docker_yaml_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from cfip.serving import app as serving_app

    docker_cfg = yaml.safe_load(
        (ROOT / "configs" / "serving_docker.yaml").read_text(encoding="utf-8")
    )
    local_cfg = yaml.safe_load((ROOT / "configs" / "serving.yaml").read_text(encoding="utf-8"))
    assert set(docker_cfg) == set(local_cfg)
    assert docker_cfg["device"] == "cpu"
    assert docker_cfg["offline"] is True
    assert docker_cfg["models"]["ner"]["enabled"] is False
    assert str(docker_cfg["models"]["sentiment"]["dir"]).startswith("/app/models/")

    monkeypatch.setenv("CFIP_SERVING_CONFIG", str(ROOT / "configs" / "serving_docker.yaml"))
    loaded = serving_app._load_serving_config()
    assert loaded["device"] == "cpu"
