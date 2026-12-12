"""Offline aspect normalization and embedding-cluster checks."""

import numpy as np
import pandas as pd
import pytest

from cfip.features.aspect_normalize import apply_overrides, normalize_frame, normalize_term


class StubEmbedder:
    """Deterministic vectors with two intentionally close observed forms."""

    def encode(self, sentences):
        vectors = {"battery": [1.0, 0.0], "power cell": [0.99, 0.01], "screen": [0.0, 1.0]}
        return np.asarray([vectors[item] for item in sentences])


def test_normalize_terms_and_cluster_without_model_download():
    assert normalize_term("The Battery") == "battery"
    frame = pd.DataFrame(
        {
            "review_id": ["1", "2", "3"],
            "category": ["Electronics"] * 3,
            "term": ["The battery", "power cell", "screen"],
            "polarity": ["pos", "pos", "neg"],
            "confidence": [0.9, 0.8, 0.7],
        }
    )
    normalized, clusters = normalize_frame(frame, embedder=StubEmbedder(), distance_threshold=0.1)
    assert normalized["canonical_aspect"].tolist() == ["battery", "battery", "screen"]
    assert clusters.set_index("canonical_aspect").loc["battery", "counts"] == 2


def test_normalize_frame_deduplicates_review_term_and_keeps_highest_confidence():
    frame = pd.DataFrame(
        {
            "review_id": ["1", "1", "2"],
            "category": ["Electronics"] * 3,
            "term": ["battery", "battery", "screen"],
            "polarity": ["neg", "pos", "pos"],
            "confidence": [0.4, 0.9, 0.8],
        }
    )

    normalized, _ = normalize_frame(frame, embedder=StubEmbedder(), distance_threshold=0.1)

    assert len(normalized) == 2
    kept_battery = normalized.loc[normalized["review_id"].eq("1")].iloc[0]
    assert kept_battery["confidence"] == 0.9
    assert kept_battery["polarity"] == "pos"


def test_manual_overrides_apply_all_actions_and_are_idempotent():
    frame = pd.DataFrame(
        {
            "review_id": ["1", "2", "3"],
            "category": ["Electronics"] * 3,
            "term": ["battery", "power cell", "screen"],
            "polarity": ["pos", "neg", "pos"],
            "confidence": [0.9, 0.8, 0.7],
        }
    )
    normalized, _ = normalize_frame(frame, embedder=StubEmbedder(), distance_threshold=0.1)
    overrides = pd.DataFrame(
        [
            {"term_or_cluster": "battery", "action": "drop", "target": ""},
            {"term_or_cluster": "power cell", "action": "split_off", "target": ""},
            {"term_or_cluster": "screen", "action": "merge_into", "target": "display"},
        ]
    )

    updated, report = apply_overrides(normalized, overrides)
    repeated, repeated_report = apply_overrides(updated, overrides)

    assert updated["canonical_aspect"].tolist() == ["battery", "battery", "screen"]
    assert pd.isna(updated.loc[0, "canonical_aspect_final"])
    assert updated["canonical_aspect_final"].iloc[1:].tolist() == ["power cell", "display"]
    assert updated["is_dropped"].tolist() == [True, False, False]
    assert repeated["canonical_aspect_final"].equals(updated["canonical_aspect_final"])
    assert report.equals(repeated_report)
    assert report.set_index("term_or_cluster")["mentions_changed"].to_dict() == {
        "battery": 1,
        "power cell": 1,
        "screen": 1,
    }


def test_conflicting_manual_overrides_raise_clear_error():
    frame = pd.DataFrame(
        {
            "normalized_term": ["screen"],
            "canonical_aspect": ["screen"],
        }
    )
    overrides = pd.DataFrame(
        [
            {"term_or_cluster": "screen", "action": "drop", "target": ""},
            {"term_or_cluster": "screen", "action": "merge_into", "target": "display"},
        ]
    )

    with pytest.raises(ValueError, match="Conflicting aspect overrides for 'screen'"):
        apply_overrides(frame, overrides)
