"""YAML configuration loading and validation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict
from pydantic_settings import BaseSettings

ModelT = TypeVar("ModelT", bound=BaseModel)


def add_config_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_config: str | None = None,
) -> None:
    """Add the shared config path and repeatable dotted-key overrides to a CLI parser."""
    if default_config is None:
        parser.add_argument("--config", required=True)
    else:
        parser.add_argument("--config", default=default_config)
    parser.add_argument("--override", action="append", default=[])


class Settings(BaseSettings):
    """Environment-backed application settings."""

    mlflow_tracking_uri: str = "sqlite:///mlflow.db"


class ConfigModel(BaseModel):
    """Base for validated project configuration models."""

    model_config = ConfigDict(extra="forbid")


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from a caller-supplied path."""
    with Path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    return value


def load_config(path: str | Path, model: type[ModelT]) -> ModelT:
    """Load YAML and validate it against the supplied Pydantic model."""
    return model.model_validate(load_yaml(path))


def get_config_value(config: dict[str, Any], key: str, *, context: str) -> Any:
    """Read a required dotted-key value or raise an actionable configuration error."""
    value: Any = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"{context} is missing required configuration key '{key}'")
        value = value[part]
    return value
