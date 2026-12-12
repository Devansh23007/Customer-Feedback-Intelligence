"""Synthetic checks for reviewer sampling without model downloads."""

from pathlib import Path

import pandas as pd

from scripts.spotcheck_aspects import (
    hardcases_output_path,
    prepare_random_review,
    random_aspect_sample,
)


def _aspects() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review_id": ["a1", "a1", "a2", "b1", "b2", "c1", "c2"],
            "category": ["A", "A", "A", "B", "B", "C", "C"],
            "term": ["battery", "battery", "screen", "button", "display", "lens", "zoom"],
            "polarity": ["neg", "pos", "pos", "neu", "pos", "neg", "pos"],
            "confidence": [0.4, 0.9, 0.8, 0.6, 0.7, 0.5, 0.9],
        }
    )


def test_random_sample_is_seeded_balanced_and_deduplicated() -> None:
    first = random_aspect_sample(_aspects(), sample_size=6, seed=7)
    second = random_aspect_sample(_aspects(), sample_size=6, seed=7)

    assert first.equals(second)
    assert first.groupby("category").size().to_dict() == {"A": 2, "B": 2, "C": 2}
    assert not first.duplicated(["review_id", "term"]).any()
    assert first.loc[first["term"].eq("battery"), "confidence"].item() == 0.9


def test_random_review_has_text_and_no_confidence_column() -> None:
    texts = pd.DataFrame(
        {
            "review_id": ["a1", "a2", "b1", "b2", "c1", "c2"],
            "text": ["text " + review_id for review_id in ["a1", "a2", "b1", "b2", "c1", "c2"]],
        }
    )
    result = prepare_random_review(_aspects(), texts, sample_size=6, seed=7)

    assert result.columns.tolist() == [
        "review_id",
        "category",
        "text",
        "term",
        "polarity",
        "human_ok",
    ]
    assert result["human_ok"].eq("").all()
    assert result["text"].str.startswith("text ").all()


def test_hardcase_output_path_has_required_suffix() -> None:
    assert hardcases_output_path(Path("sample.csv")).name == "sample_hardcases.csv"
