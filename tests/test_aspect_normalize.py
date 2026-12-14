"""Offline aspect normalization and embedding-cluster checks."""

import numpy as np
import pandas as pd
import pytest

from cfip.features.aspect_normalize import (
    apply_overrides,
    cluster_embeddings,
    normalize_frame,
    normalize_term,
)


class StubEmbedder:
    """Deterministic vectors with two intentionally close observed forms."""

    def encode(self, sentences):
        vectors = {
            "battery": [1.0, 0.0],
            "power cell": [0.99, 0.01],
            "screen": [0.0, 1.0],
            "calm": [0.0, 1.0],
            "cord": [1.0, 0.0],
            "scent": [0.309, 0.951],
            "lid": [-0.809, 0.588],
            "shampoo": [-0.809, -0.588],
            "brush": [0.309, -0.951],
            "display": [0.0, 1.0],
            "works": [0.0, -1.0],
        }
        return np.asarray([vectors[item] for item in sentences])


def normalize_synthetic(
    frame: pd.DataFrame,
    *,
    generic_terms: set[str] | None = None,
    function_words: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run normalization with deterministic synthetic clustering settings."""
    return normalize_frame(
        frame,
        embedder=StubEmbedder(),
        distance_threshold=0.18,
        member_distance_threshold=0.18,
        max_cluster_size=50,
        min_cluster_count=5,
        diagnostic_thresholds=[0.2, 0.3, 0.4],
        generic_terms=generic_terms or set(),
        function_words=function_words or set(),
    )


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
    normalized, clusters, _, _ = normalize_synthetic(frame)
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

    normalized, _, _, _ = normalize_synthetic(frame)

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
    normalized, _, _, _ = normalize_synthetic(frame)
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
    assert repeated["is_dropped"].equals(updated["is_dropped"])
    assert repeated_report.set_index("term_or_cluster").loc["battery", "mentions_changed"] == 0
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


def test_term_cleaning_flags_rows_reports_reasons_and_excludes_generic_terms():
    frame = pd.DataFrame(
        {
            "review_id": [str(index) for index in range(7)],
            "category": ["Electronics"] * 7,
            "term": ['"battery!"', "/ c", "1", "the", "!!!", "- calm", "works"],
            "polarity": ["pos"] * 7,
            "confidence": [0.9] * 7,
        }
    )

    normalized, clusters, cleaning_report, diagnostics = normalize_synthetic(
        frame, generic_terms={"works"}
    )

    assert normalized["normalized_term"].iloc[0] == "battery"
    assert normalized["canonical_aspect"].iloc[0] == "battery"
    assert normalized["is_dropped"].tolist() == [False, True, True, True, True, False, False]
    assert normalized["drop_reason"].fillna("").tolist() == [
        "",
        "fewer_than_two_letters",
        "pure_number",
        "stopwords_only",
        "no_alphabetic_character",
        "",
        "",
    ]
    assert normalized["is_generic"].tolist() == [False, False, False, False, False, False, True]
    assert normalized["normalized_term"].iloc[5] == "calm"
    assert pd.isna(normalized.loc[6, "canonical_aspect"])
    assert cleaning_report.set_index("drop_reason")["mentions_dropped"].loc[
        ["pure_number", "no_alphabetic_character", "fewer_than_two_letters", "stopwords_only"]
    ].to_dict() == {
        "pure_number": 1,
        "no_alphabetic_character": 1,
        "fewer_than_two_letters": 1,
        "stopwords_only": 1,
    }
    assert clusters["canonical_aspect"].tolist() == ["battery", "calm"]
    assert set(diagnostics["distance_threshold"]) == {0.2, 0.3, 0.4}


def test_average_linkage_and_cluster_guards_prevent_chained_large_clusters():
    terms = ["alpha", "bravo", "charlie"]
    embeddings = np.asarray([[1.0, 0.0], [np.cos(0.3), np.sin(0.3)], [np.cos(0.6), np.sin(0.6)]])
    mapping = cluster_embeddings(
        terms,
        embeddings,
        term_counts={"alpha": 3, "bravo": 2, "charlie": 1},
        distance_threshold=0.1,
        member_distance_threshold=0.12,
        max_cluster_size=10,
    )

    assert mapping == {"alpha": "alpha", "bravo": "alpha", "charlie": "charlie"}


def test_cluster_size_cap_splits_a_cluster_after_limit():
    terms = ["alpha", "bravo", "charlie"]
    embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    mapping = cluster_embeddings(
        terms,
        embeddings,
        term_counts={"alpha": 3, "bravo": 2, "charlie": 1},
        distance_threshold=0.1,
        member_distance_threshold=0.1,
        max_cluster_size=2,
    )

    assert mapping == {"alpha": "alpha", "bravo": "alpha", "charlie": "charlie"}


def test_rare_cluster_has_flag_and_sorted_member_summary():
    frame = pd.DataFrame(
        {
            "review_id": ["1", "2", "3"],
            "category": ["Electronics"] * 3,
            "term": ["battery", "battery", "screen"],
            "polarity": ["pos"] * 3,
            "confidence": [0.9, 0.8, 0.7],
        }
    )

    normalized, clusters, _, _ = normalize_synthetic(frame)

    assert normalized["is_rare"].tolist() == [True, True, True]
    assert clusters.iloc[0]["counts"] == 2
    assert clusters.iloc[0]["n_members"] == 1
    assert clusters.iloc[0]["top_members"] == "battery"


def test_all_generic_terms_stay_in_output_without_empty_cluster_failure():
    frame = pd.DataFrame(
        {
            "review_id": ["1"],
            "category": ["Electronics"],
            "term": ["works"],
            "polarity": ["pos"],
            "confidence": [0.9],
        }
    )

    normalized, clusters, _, diagnostics = normalize_synthetic(frame, generic_terms={"works"})

    assert normalized.loc[0, "is_generic"]
    assert pd.isna(normalized.loc[0, "canonical_aspect"])
    assert clusters.empty
    assert diagnostics.empty


def test_configured_function_words_are_removed_from_both_term_edges():
    frame = pd.DataFrame(
        {
            "review_id": [str(index) for index in range(5)],
            "category": ["Electronics"] * 5,
            "term": ["cord lol", "scent of", "lid for the", "shampoo and", "it brush"],
            "polarity": ["pos"] * 5,
            "confidence": [0.9] * 5,
        }
    )
    function_words = {
        "of",
        "for",
        "the",
        "a",
        "an",
        "and",
        "or",
        "with",
        "on",
        "in",
        "to",
        "it",
        "its",
        "lol",
    }

    normalized, _, cleaning_report, _ = normalize_synthetic(frame, function_words=function_words)

    assert normalized["normalized_term"].tolist() == [
        "cord",
        "scent",
        "lid",
        "shampoo",
        "brush",
    ]
    report = cleaning_report.set_index("drop_reason").loc["function_words_trimmed"]
    assert report["mentions_changed"] == 5
    assert report["function_words_removed"] == 6
