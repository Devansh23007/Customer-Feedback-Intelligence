"""Atomic result-writer failure behavior."""

from pathlib import Path

import pandas as pd
import pytest

from cfip.utils.io import write_parquet_atomic


def test_failed_mid_write_preserves_previous_result(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "predictions.parquet"
    previous = b"previous complete result"
    destination.write_bytes(previous)

    def fail_after_partial_write(_frame: pd.DataFrame, path: str | Path, **_kwargs: object) -> None:
        temporary = Path(path)
        assert temporary.parent == destination.parent
        temporary.write_bytes(b"partial result")
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_after_partial_write)

    with pytest.raises(OSError, match="simulated interrupted write"):
        write_parquet_atomic(pd.DataFrame({"value": [1]}), destination, index=False)

    assert destination.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [destination]
