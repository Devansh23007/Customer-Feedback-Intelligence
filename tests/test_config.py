"""Tests for YAML configuration loading."""

from pathlib import Path

import pytest
from pydantic import BaseModel

from cfip.utils.config import Settings, load_config, load_yaml


class ExampleConfig(BaseModel):
    """Small schema used by config loader tests."""

    seed: int


def test_load_config_validates_yaml(tmp_path: Path) -> None:
    """YAML values are validated into the requested model."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 42\n", encoding="utf-8")
    assert load_config(config_path, ExampleConfig).seed == 42


def test_load_yaml_rejects_non_mapping_root(tmp_path: Path) -> None:
    """Non-mapping YAML roots are rejected clearly."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_yaml(config_path)


def test_settings_default_to_sqlite_tracking_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    """MLflow tracking defaults to the local SQLite backend."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert Settings().mlflow_tracking_uri == "sqlite:///mlflow.db"


def test_settings_read_tracking_uri_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """MLFLOW_TRACKING_URI overrides the default setting."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///custom.db")
    assert Settings().mlflow_tracking_uri == "sqlite:///custom.db"
