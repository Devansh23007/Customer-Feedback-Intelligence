"""Tests for persisted end-to-end ABSA evaluation metrics."""

import json
import logging

import pandas as pd
import pytest

from cfip.models.absa_pipeline import evaluate_end_to_end


class StubPipeline:
    """Return controlled aspect tuples without loading model weights."""

    polarity_labels = ["neg", "neu", "pos"]

    def predict_batch(self, texts: list[str]) -> list[list[dict[str, object]]]:
        return [
            [
                {
                    "term": "battery",
                    "start": 0,
                    "end": 7,
                    "polarity": "pos" if index == 0 else "neg",
                    "confidence": 0.9,
                }
            ]
            for index, _text in enumerate(texts)
        ]


class CollisionStubPipeline:
    """Predict the same tuple in each domain to exercise sentence-level matching."""

    polarity_labels = ["neg", "neu", "pos"]

    def predict_batch(self, texts: list[str]) -> list[list[dict[str, object]]]:
        return [
            [
                {
                    "term": "battery",
                    "start": 0,
                    "end": 7,
                    "polarity": "pos",
                    "confidence": 0.9,
                }
            ]
            for _text in texts
        ]


def test_end_to_end_metrics_are_logged_and_persisted_with_sentence_bootstrap(tmp_path, caplog):
    test_path = tmp_path / "test.parquet"
    pd.DataFrame(
        {
            "sentence_id": ["laptops:1", "laptops:2"],
            "domain": ["laptops", "laptops"],
            "text": ["battery lasts", "battery lasts"],
            "aspect_terms": [
                json.dumps([{"start": 0, "end": 7, "term": "battery", "polarity": "pos"}]),
                json.dumps([{"start": 0, "end": 7, "term": "battery", "polarity": "pos"}]),
            ],
        }
    ).to_parquet(test_path, index=False)
    output_dir = tmp_path / "models" / "absa" / "evaluation"

    with caplog.at_level(logging.INFO, logger="cfip.models.absa_pipeline"):
        metrics = evaluate_end_to_end(
            StubPipeline(),
            test_path,
            output_dir=output_dir,
            bootstrap_resamples=100,
            seed=23,
            confidence_level=0.95,
        )

    combined = metrics["combined"]
    assert combined["true_positive"] == 1
    assert combined["predicted"] == 2
    assert combined["gold"] == 2
    assert combined["precision"] == pytest.approx(0.5)
    assert combined["recall"] == pytest.approx(0.5)
    assert combined["f1"] == pytest.approx(0.5)
    assert set(combined["bootstrap_ci"]) == {"precision", "recall", "f1"}
    assert metrics["bootstrap"]["confidence_level"] == 0.95
    assert json.loads((output_dir / "metrics_test.json").read_text(encoding="utf-8")) == metrics
    assert "P=0.5000" in caplog.text


def test_colliding_sentence_ids_keep_domain_gold_counts_and_log_each_domain(tmp_path, caplog):
    test_path = tmp_path / "test.parquet"
    pd.DataFrame(
        {
            "sentence_id": ["1", "1"],
            "domain": ["laptops", "restaurants"],
            "text": ["battery display", "battery display"],
            "aspect_terms": [
                json.dumps(
                    [
                        {"start": 0, "end": 7, "term": "battery", "polarity": "pos"},
                        {"start": 8, "end": 15, "term": "display", "polarity": "neg"},
                        {"start": 8, "end": 15, "term": "display", "polarity": "conflict"},
                    ]
                ),
                json.dumps([{"start": 0, "end": 7, "term": "battery", "polarity": "pos"}]),
            ],
        }
    ).to_parquet(test_path, index=False)
    output_dir = tmp_path / "run"

    with caplog.at_level(logging.INFO, logger="cfip.models.absa_pipeline"):
        metrics = evaluate_end_to_end(
            CollisionStubPipeline(),
            test_path,
            output_dir=output_dir,
            bootstrap_resamples=100,
            seed=17,
            confidence_level=0.95,
        )

    combined = metrics["combined"]
    assert combined["sentences_evaluated"] == 2
    assert combined["gold"] == 3
    assert combined["predicted"] == 2
    assert combined["true_positive"] == 2
    assert metrics["per_domain"]["laptops"]["sentences_evaluated"] == 1
    assert metrics["per_domain"]["laptops"]["gold"] == 2
    assert metrics["per_domain"]["restaurants"]["sentences_evaluated"] == 1
    assert metrics["per_domain"]["restaurants"]["gold"] == 1
    assert "laptops exact span and polarity: sentences=1 gold=2 predicted=1 TP=1" in caplog.text
    assert "restaurants exact span and polarity: sentences=1 gold=1 predicted=1 TP=1" in caplog.text
    assert json.loads((output_dir / "metrics_test.json").read_text(encoding="utf-8")) == metrics
