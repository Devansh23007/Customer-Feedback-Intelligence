"""CPU-only transformer helper tests that do not require NLP extras."""

import argparse

import numpy as np
import pandas as pd
import pytest

from cfip.evaluation.compare import paired_bootstrap_macro_f1_difference
from cfip.models.transformer import (
    apply_overrides,
    compute_class_weights,
    expected_calibration_error,
    load_training_frames,
    stratified_subsample,
    validate_run_summary,
)
from cfip.utils.config import add_config_arguments


def test_class_weights_are_inverse_frequency_and_mean_one() -> None:
    weights = compute_class_weights(["pos"] * 6 + ["neg"] * 3 + ["neu"], ["neg", "neu", "pos"])
    assert weights["neg"] == pytest.approx(1.1111111)
    assert weights["neu"] == pytest.approx(3.3333333)
    assert weights["pos"] == pytest.approx(0.5555555)


def test_stratified_subsample_is_reproducible() -> None:
    frame = pd.DataFrame({"label": ["neg", "neu", "pos"] * 20, "value": range(60)})
    first = stratified_subsample(frame, sample_size=15, seed=17)
    second = stratified_subsample(frame, sample_size=15, seed=17)
    pd.testing.assert_frame_equal(first, second)
    assert first["label"].value_counts().to_dict() == {"neg": 5, "neu": 5, "pos": 5}


def test_ece_known_input() -> None:
    probabilities = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
    assert expected_calibration_error([0, 1], probabilities, bins=10) == pytest.approx(0.25)


def test_paired_bootstrap_is_reproducible() -> None:
    first = pd.DataFrame(
        {
            "review_id": ["a", "b", "c"],
            "y_true": ["neg", "neu", "pos"],
            "y_pred": ["neg", "pos", "pos"],
        }
    )
    second = first.assign(y_pred=["neg", "neu", "pos"])
    left = paired_bootstrap_macro_f1_difference(first, second, resamples=100, seed=8)
    right = paired_bootstrap_macro_f1_difference(first, second, resamples=100, seed=8)
    assert left == right
    assert left["second_macro_f1"] > left["first_macro_f1"]


def test_override_and_run_summary_schema() -> None:
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    args = parser.parse_args(
        ["--config", "config.yaml", "--override", "training.epochs=1", "--override", "seed=7"]
    )
    changed = apply_overrides(
        {"training": {"epochs": 3}, "seed": 42},
        args.override,
    )
    assert changed["training"]["epochs"] == 1
    assert changed["seed"] == 7
    summary = {
        "model_name": "tiny",
        "config": {},
        "seed": 1,
        "git_sha": "unknown",
        "split_manifest_hash": "abc",
        "data_file_hashes": {},
        "library_versions": {},
        "per_epoch_val_metrics": [],
        "gpu_name": None,
        "train_time_seconds": 0.0,
        "token_length_stats": {"p50": 1.0, "p95": 1.0, "p99": 1.0},
        "class_weights": None,
        "best_epoch": 1,
        "best_val_macro_f1": 0.5,
        "output_dir": "run",
    }
    assert validate_run_summary(summary).best_epoch == 1


def test_training_loader_does_not_read_test(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = {
        "train": pd.DataFrame(
            {
                "review_id": ["t1"],
                "category": ["x"],
                "text": ["a"],
                "label": ["neg"],
                "split": ["train"],
            }
        ),
        "val": pd.DataFrame(
            {
                "review_id": ["v1"],
                "category": ["x"],
                "text": ["b"],
                "label": ["pos"],
                "split": ["val"],
            }
        ),
    }
    paths = {"train": "train.parquet", "val": "val.parquet", "test": "test.parquet"}
    called: list[str] = []

    def fake_read(path: str) -> pd.DataFrame:
        called.append(path)
        return frames[path.split(".")[0]]

    monkeypatch.setattr(pd, "read_parquet", fake_read)
    train, validation = load_training_frames(
        {"data": {f"{name}_path": path for name, path in paths.items()}}
    )
    assert len(train) == len(validation) == 1
    assert called == ["train.parquet", "val.parquet"]
