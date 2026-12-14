"""Synthetic-only coverage for NER sampling, weak labels, and conversion."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from cfip.data.ner_prep import (
    build_label_studio_tasks,
    convert_label_studio_export,
    entity_level_agreement,
    sample_ner_reviews,
    split_annotation_tasks,
    weak_annotate_review,
)

CATEGORIES = ["Electronics", "Home_and_Kitchen", "Beauty_and_Personal_Care"]


def _review_frame(split: str) -> pd.DataFrame:
    rows = []
    for category in CATEGORIES:
        for index in range(4):
            rows.append(
                {
                    "review_id": f"{split}-{category}-{index}",
                    "category": category,
                    "text": "A useful product with good quality and reliable everyday performance.",
                    "label": "pos",
                    "split": split,
                }
            )
    return pd.DataFrame(rows)


def test_sample_is_balanced_seeded_and_excludes_sentiment_gold_ids() -> None:
    train, val = _review_frame("train"), _review_frame("val")
    gold_ids = {"train-Electronics-0"}
    kwargs = {
        "gold_review_ids": gold_ids,
        "categories": CATEGORIES,
        "sample_size": 6,
        "min_tokens": 5,
        "max_tokens": 20,
        "seed": 17,
    }

    sampled = sample_ner_reviews(train, val, **kwargs)
    repeated = sample_ner_reviews(train, val, **kwargs)

    assert sampled["review_id"].tolist() == repeated["review_id"].tolist()
    assert sampled["category"].value_counts().to_dict() == {category: 2 for category in CATEGORIES}
    assert gold_ids.isdisjoint(set(sampled["review_id"]))
    assert set(sampled["split"]).issubset({"train", "val"})


def test_sampler_rejects_test_partition_rows() -> None:
    train, val = _review_frame("train"), _review_frame("val")
    train.loc[0, "split"] = "test"

    with pytest.raises(ValueError, match="must contain only split='train'"):
        sample_ner_reviews(
            train,
            val,
            gold_review_ids=set(),
            categories=CATEGORIES,
            sample_size=6,
            min_tokens=5,
            max_tokens=20,
            seed=17,
        )


def test_feature_spans_are_exact_and_overlaps_are_skipped() -> None:
    text = "Battery life is excellent; battery is poor."
    spans = weak_annotate_review(text, ["battery life", "battery"])

    feature_spans = [span for span in spans if span["label"] == "FEATURE"]
    assert [text[span["start"] : span["end"]] for span in feature_spans] == [
        "Battery life",
        "battery",
    ]
    assert feature_spans[0]["start"] == 0
    assert feature_spans[0]["end"] == len("Battery life")
    assert all(
        left["end"] <= right["start"]
        for left, right in zip(feature_spans, feature_spans[1:], strict=False)
    )


def test_weak_label_json_uses_exact_spans_weak_source_and_no_overlaps() -> None:
    text = "I bought Sony and Play Station. The battery life is good."
    spans = weak_annotate_review(text, ["battery life"])

    assert [(span["text"], span["label"]) for span in spans] == [
        ("Sony", "BRAND"),
        ("Play Station", "PRODUCT"),
        ("battery life", "FEATURE"),
    ]
    assert all(text[span["start"] : span["end"]] == span["text"] for span in spans)
    assert all(span["source"] == "weak" for span in spans)
    assert all(spans[index]["end"] <= spans[index + 1]["start"] for index in range(len(spans) - 1))

    tasks = build_label_studio_tasks(
        pd.DataFrame([{"review_id": "r1", "category": CATEGORIES[0], "text": text}]),
        pd.DataFrame([{"review_id": "r1", "term": "battery life"}]),
    )
    results = tasks[0]["predictions"][0]["result"]
    assert all(result["meta"]["source"] == "weak" for result in results)


def test_empty_stopword_override_is_respected() -> None:
    spans = weak_annotate_review("I like This Brand", [], stopwords=set())

    assert [(span["text"], span["label"]) for span in spans] == [("This Brand", "PRODUCT")]


def _annotated_tasks(count: int) -> list[dict[str, Any]]:
    return [
        {
            "data": {"review_id": f"r{index}", "text": "Sony camera", "category": "Electronics"},
            "annotations": [
                {
                    "result": [
                        {
                            "from_name": "label",
                            "type": "labels",
                            "value": {
                                "start": 0,
                                "end": 4,
                                "text": "Sony",
                                "labels": ["BRAND"],
                            },
                        }
                    ]
                }
            ],
        }
        for index in range(count)
    ]


def test_split_is_seeded_disjoint_and_respects_review_id() -> None:
    tasks = _annotated_tasks(6)
    kwargs = {"split_sizes": {"train": 3, "dev": 1, "test": 2}, "seed": 31}
    splits = split_annotation_tasks(tasks, **kwargs)
    repeated = split_annotation_tasks(tasks, **kwargs)
    split_ids = {
        key: {task["data"]["review_id"] for task in value} for key, value in splits.items()
    }

    assert {key: len(value) for key, value in splits.items()} == {"train": 3, "dev": 1, "test": 2}
    assert split_ids == {
        key: {task["data"]["review_id"] for task in value} for key, value in repeated.items()
    }
    assert not (split_ids["train"] & split_ids["dev"])
    assert not (split_ids["train"] & split_ids["test"])
    assert not (split_ids["dev"] & split_ids["test"])


def test_converter_round_trip_writes_docbin_and_entity_counts() -> None:
    spacy = pytest.importorskip("spacy")
    tasks = _annotated_tasks(6)

    docbins, card, manifest = convert_label_studio_export(
        tasks,
        split_sizes={"train": 3, "dev": 1, "test": 2},
        seed=31,
        nlp=spacy.blank("en"),
    )
    nlp = spacy.blank("en")
    for split, payload in docbins.items():
        docs = spacy.tokens.DocBin().from_bytes(payload).get_docs(nlp.vocab)
        docs = list(docs)
        assert len(docs) == card["splits"][split]["review_count"]
        assert all(doc.ents[0].text == "Sony" and doc.ents[0].label_ == "BRAND" for doc in docs)
        assert all(doc.user_data["review_id"].startswith("r") for doc in docs)
    for split, count in [("train", 3), ("dev", 1), ("test", 2)]:
        assert card["splits"][split]["entity_counts"]["BRAND"] == count
    assert manifest["review_id"].is_unique
    assert len(manifest) == 6


def test_entity_agreement_is_exact_and_label_sensitive() -> None:
    first, second = _annotated_tasks(1), _annotated_tasks(1)
    second[0]["annotations"][0]["result"][0]["value"]["labels"] = ["PRODUCT"]

    scores = entity_level_agreement(first, second)

    assert scores["review_count"] == 1
    assert scores["exact_true_positives"] == 0
    assert scores["f1"] == 0.0
