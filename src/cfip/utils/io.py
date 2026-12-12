"""Atomic file-writing helpers for result artifacts."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd


def atomic_write(path: str | Path, writer: Callable[[Path], None]) -> None:
    """Write to a same-folder temporary file and replace the destination on success."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=destination.suffix,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        writer(temporary_path)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_parquet_atomic(frame: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    """Write a dataframe to Parquet and atomically replace the destination."""
    atomic_write(path, lambda temporary: frame.to_parquet(temporary, **kwargs))


def write_csv_atomic(frame: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    """Write a dataframe to CSV and atomically replace the destination."""
    atomic_write(path, lambda temporary: frame.to_csv(temporary, **kwargs))
