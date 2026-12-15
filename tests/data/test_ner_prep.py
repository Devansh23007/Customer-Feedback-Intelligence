"""Synthetic-only coverage for NER sampling, weak labels, and conversion."""

from __future__ import annotations

import copy
import json
import logging
import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from cfip.data.ner_prep import (
    _run_agreement,
    _run_convert,
    _run_reannotate,
    agreement_diagnostics,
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
                            "meta": {"source": "weak"},
                        }
                    ],
                    "was_cancelled": False,
                }
            ],
            "predictions": [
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
                            "meta": {"source": "weak"},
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
    expected_test_ids = sorted(task["data"]["review_id"] for task in tasks)
    random.Random(31).shuffle(expected_test_ids)
    assert split_ids["test"] == set(expected_test_ids[:2])


def test_small_finished_set_reduces_test_before_three_to_one_train_dev() -> None:
    tasks = [{"data": {"review_id": f"review-{index}"}} for index in range(120)]

    splits = split_annotation_tasks(
        tasks,
        split_sizes={"train": 150, "dev": 50, "test": 100},
        seed=31,
    )

    assert {key: len(value) for key, value in splits.items()} == {
        "test": 80,
        "train": 30,
        "dev": 10,
    }
    split_ids = [{task["data"]["review_id"] for task in group} for group in splits.values()]
    assert all(
        not (left & right)
        for index, left in enumerate(split_ids)
        for right in split_ids[index + 1 :]
    )


def test_converter_uses_import_weak_labels_and_latest_human_annotations(
    caplog, tmp_path: Path
) -> None:
    spacy = pytest.importorskip("spacy")
    weak_import_tasks = _annotated_tasks(6)
    tasks = copy.deepcopy(weak_import_tasks)
    for task in tasks:
        task["predictions"] = [1, 2]
    tasks[0]["predictions"] = {"unexpected": "dictionary"}
    tasks[1].pop("predictions")

    tasks[2]["annotations"][0]["updated_at"] = "2026-01-01T00:00:00Z"
    latest_annotation = copy.deepcopy(tasks[2]["annotations"][0])
    latest_annotation["updated_at"] = "2026-01-02T00:00:00Z"
    latest_annotation["result"][0]["value"].update(
        {"start": 5, "end": 11, "text": "camera", "labels": ["PRODUCT"]}
    )
    latest_annotation["result"][0]["meta"] = {}
    tasks[2]["annotations"].append(latest_annotation)
    cancelled_newer_annotation = copy.deepcopy(latest_annotation)
    cancelled_newer_annotation["was_cancelled"] = True
    cancelled_newer_annotation["updated_at"] = "2026-01-03T00:00:00Z"
    cancelled_newer_annotation["result"][0]["value"]["labels"] = ["FEATURE"]
    tasks[2]["annotations"].append(cancelled_newer_annotation)

    tasks[3]["id"] = "ls-fallback-3"
    weak_import_tasks[3]["id"] = "ls-fallback-3"
    weak_import_tasks[3]["data"]["review_id"] = "old-review-3"
    tasks[4].pop("id", None)
    weak_import_tasks[4]["data"]["review_id"] = "old-review-4"
    weak_import_tasks[4]["id"] = "old-id"

    tasks.append(
        {
            "data": {"review_id": "cancelled", "text": "Skipped text"},
            "annotations": [{"was_cancelled": True, "result": []}],
            "predictions": [1],
        }
    )
    tasks.append({"data": {"review_id": "skip-task", "text": "Skipped"}, "was_cancelled": True})
    tasks.append(
        {"data": {"review_id": "unannotated", "text": "Prediction only"}, "predictions": [1, 2]}
    )

    docbins, card, manifest, task_counts, alignment_report = convert_label_studio_export(
        tasks,
        split_sizes={"train": 3, "dev": 1, "test": 2},
        minimum_test_entities_per_label=30,
        seed=31,
        nlp=spacy.blank("en"),
        weak_preannotation_tasks=weak_import_tasks,
    )
    nlp = spacy.blank("en")
    label_by_review: dict[str, str] = {}
    for split, payload in docbins.items():
        docs = spacy.tokens.DocBin().from_bytes(payload).get_docs(nlp.vocab)
        docs = list(docs)
        assert len(docs) == card["splits"][split]["review_count"]
        for doc in docs:
            label_by_review[doc.user_data["review_id"]] = doc.ents[0].label_
            assert doc.ents[0].text in {"Sony", "camera"}
    assert label_by_review["r2"] == "PRODUCT"
    assert all(
        label == "BRAND" for review_id, label in label_by_review.items() if review_id != "r2"
    )
    assert task_counts == {"completed": 6, "skipped": 2, "ignored": 1}
    assert card["task_counts"] == {"converted": 6, "skipped": 2, "ignored": 1}
    assert card["split_strategy"].startswith("Seeded 100-review NER test set selected first")
    assert card["weak_preannotation_match_keys"] == {
        "data.review_id": 4,
        "task.id": 1,
        "unmatched": 1,
    }
    assert (
        sum(split["weak_unchanged_entity_counts"]["BRAND"] for split in card["splits"].values())
        == 4
    )
    assert (
        sum(split["weak_unknown_entity_counts"]["BRAND"] for split in card["splits"].values()) == 1
    )
    assert sum(split["entity_counts"]["BRAND"] for split in card["splits"].values()) == 5
    assert sum(split["entity_counts"]["PRODUCT"] for split in card["splits"].values()) == 1
    assert all(
        0.0 <= split["weak_unchanged_entity_share"]["BRAND"] <= 1.0
        for split in card["splits"].values()
    )
    assert any("fewer than 30 test entities" in warning for warning in card["warnings"])
    assert any("test split reduced to 2" in warning for warning in card["warnings"])
    assert "using the most recent" in caplog.text
    assert manifest["review_id"].is_unique
    assert len(manifest) == 6
    assert alignment_report.empty
    assert card["tokenizer"] == "spaCy blank(en) tokenizer"

    export_path = tmp_path / "export.json"
    import_path = tmp_path / "label_studio_import.json"
    export_path.write_text(json.dumps(tasks), encoding="utf-8")
    import_path.write_text(json.dumps(weak_import_tasks), encoding="utf-8")
    output_dir = tmp_path / "converted"
    config = {
        "seed": 31,
        "splits": {"train": 3, "dev": 1, "test": 2},
        "quality": {
            "minimum_test_entities_per_label": 30,
            "minimum_reviews_for_full_test": 150,
            "alignment_context_chars": 30,
            "alignment_max_contract_trim_chars": 2,
        },
        "data": {
            "label_studio_export_path": str(export_path),
            "label_studio_import_path": str(import_path),
            "docbin_paths": {
                split: str(output_dir / f"{split}.spacy") for split in ("train", "dev", "test")
            },
            "data_card_path": str(output_dir / "data_card.json"),
            "split_manifest_path": str(output_dir / "split_manifest.csv"),
            "alignment_report_path": str(output_dir / "alignment_report.csv"),
        },
    }
    caplog.set_level(logging.INFO, logger="cfip.data.ner_prep")
    _run_convert(config, None)
    assert "NER tasks: converted=6 skipped=2 ignored=1" in caplog.text
    assert "data.review_id=4 task.id=1 unmatched=1" in caplog.text
    assert (output_dir / "alignment_report.csv").is_file()

    _, _, _, completed_only_counts, _ = convert_label_studio_export(
        _annotated_tasks(4),
        split_sizes={"train": 3, "dev": 1, "test": 0},
        minimum_test_entities_per_label=30,
        seed=31,
        nlp=spacy.blank("en"),
    )
    assert completed_only_counts == {"completed": 4, "skipped": 0, "ignored": 0}


def test_converter_repairs_or_reports_every_misaligned_span(tmp_path: Path) -> None:
    spacy = pytest.importorskip("spacy")
    text = "to Sony  camera, 😊\nSony useful! unfinished broken"
    sony_start = text.index("Sony")
    camera_start = text.index("camera")
    emoji_start = text.index("😊")
    newline_sony_start = text.index("Sony", sony_start + 1)
    unfinished_start = text.index("unfinished")
    broken_start = text.index("broken")
    entities = [
        ("BRAND", sony_start - 2, sony_start + len("Sony")),
        ("FEATURE", camera_start, emoji_start),
        ("FEATURE", text.index("!"), text.index("!") + 1),
        ("PRODUCT", newline_sony_start, newline_sony_start + len("Sony")),
        ("BRAND", unfinished_start + 1, unfinished_start + len("unfinished") - 1),
        ("BRAND", broken_start + 1, broken_start + len("broken") - 1),
    ]
    results = [
        {
            "from_name": "label",
            "type": "labels",
            "value": {
                "start": start,
                "end": end,
                "text": text[start:end],
                "labels": [label],
            },
        }
        for label, start, end in entities
    ]
    task = {
        "id": 1,
        "data": {"review_id": "alignment-review", "text": text},
        "annotations": [{"result": results, "was_cancelled": False}],
    }
    export_path = tmp_path / "export.json"
    import_path = tmp_path / "import.json"
    export_path.write_text(json.dumps([task], ensure_ascii=False), encoding="utf-8")
    import_path.write_text("[]", encoding="utf-8")
    output_dir = tmp_path / "outputs"
    config = {
        "seed": 31,
        "splits": {"train": 3, "dev": 1, "test": 0},
        "quality": {
            "minimum_test_entities_per_label": 30,
            "minimum_reviews_for_full_test": 150,
            "alignment_context_chars": 30,
            "alignment_max_contract_trim_chars": 2,
        },
        "data": {
            "label_studio_export_path": str(export_path),
            "label_studio_import_path": str(import_path),
            "docbin_paths": {
                split: str(output_dir / f"{split}.spacy") for split in ("train", "dev", "test")
            },
            "data_card_path": str(output_dir / "data_card.json"),
            "split_manifest_path": str(output_dir / "split_manifest.csv"),
            "alignment_report_path": str(output_dir / "alignment_report.csv"),
        },
    }

    with pytest.raises(SystemExit, match="dropped 2 unresolved entities"):
        _run_convert(config, None)

    report = pd.read_csv(output_dir / "alignment_report.csv")
    actions = report["action"].value_counts().to_dict()
    assert actions == {
        "dropped_unresolved": 2,
        "snapped_contract": 1,
        "trimmed_whitespace": 1,
    }
    snap = report.loc[report["action"] == "snapped_contract"].iloc[0]
    assert snap["before_text"] == "o Sony"
    assert snap["after_text"] == "Sony"
    trim = report.loc[report["action"] == "trimmed_whitespace"].iloc[0]
    assert trim["before_text"] == "camera, "
    assert trim["after_text"] == "camera,"
    assert "😊" in report.iloc[0]["nearby_context"]
    card = json.loads((output_dir / "data_card.json").read_text())
    assert card["splits"]["dev"]["review_count"] == 1
    docbin = spacy.tokens.DocBin().from_bytes((output_dir / "dev.spacy").read_bytes())
    converted_doc = next(docbin.get_docs(spacy.blank("en").vocab))
    assert converted_doc.text == text
    assert "no whitespace, newline, or Unicode normalization" in card["offset_text_source"]
    assert card["alignment_counts"]["dev"]["BRAND"] == {
        "trimmed": 0,
        "snapped": 1,
        "dropped": 2,
    }
    assert card["alignment_counts"]["dev"]["FEATURE"] == {
        "trimmed": 1,
        "snapped": 0,
        "dropped": 0,
    }


def test_reannotate_writes_unlabelled_import_and_matching_first_pass(tmp_path) -> None:
    input_path = tmp_path / "export.json"
    reannotate_path = tmp_path / "reannotate_import.json"
    first_pass_path = tmp_path / "first_pass.json"
    source_tasks = _annotated_tasks(6)
    source_tasks.extend(
        [
            {
                "data": {"review_id": "cancelled", "text": "Skipped"},
                "annotations": [{"was_cancelled": True, "result": []}],
            },
            {"data": {"review_id": "unannotated", "text": "No annotation"}, "predictions": []},
        ]
    )
    input_path.write_text(json.dumps(source_tasks), encoding="utf-8")
    config = {
        "seed": 13,
        "sampling": {"reannotate_sample_size": 3},
        "data": {
            "label_studio_export_path": str(input_path),
            "reannotate_import_path": str(reannotate_path),
            "first_pass_path": str(first_pass_path),
        },
    }

    _run_reannotate(config, None)
    first_import = json.loads(reannotate_path.read_text(encoding="utf-8"))
    first_annotations = json.loads(first_pass_path.read_text(encoding="utf-8"))
    _run_reannotate(config, None)
    second_import = json.loads(reannotate_path.read_text(encoding="utf-8"))

    assert first_import == second_import
    assert len(first_import) == len(first_annotations) == 3
    assert all("annotations" not in task and "predictions" not in task for task in first_import)
    assert all(task["annotations"][0]["result"] for task in first_annotations)
    assert [task["data"] for task in first_import] == [task["data"] for task in first_annotations]


def test_entity_agreement_is_exact_and_label_sensitive() -> None:
    first, second = _annotated_tasks(1), _annotated_tasks(1)
    second[0]["annotations"][0]["result"][0]["value"]["labels"] = ["PRODUCT"]

    scores = entity_level_agreement(first, second)

    assert scores["review_count"] == 1
    assert scores["exact_true_positives"] == 0
    assert scores["f1"] == 0.0


def test_agreement_diagnostics_trim_and_classify_disagreements(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.INFO, logger="cfip.data.ner_prep")
    text = "alpha beta gamma delta epsilon zeta"
    alpha_start = text.index("alpha")
    beta_start = text.index("beta")
    beta_end = beta_start + len("beta")
    gamma_start = text.index("gamma")
    gamma_end = gamma_start + len("gamma")
    delta_start = text.index("delta")
    delta_end = delta_start + len("delta")
    epsilon_start = text.index("epsilon")
    epsilon_end = epsilon_start + len("epsilon")
    zeta_start = text.index("zeta")
    zeta_end = zeta_start + len("zeta")

    def task(entities: list[tuple[int, int, str]]) -> dict[str, Any]:
        return {
            "data": {"review_id": "review-1", "text": text},
            "annotations": [
                {
                    "result": [
                        {
                            "from_name": "label",
                            "type": "labels",
                            "value": {
                                "start": start,
                                "end": end,
                                "text": text[start:end],
                                "labels": [label],
                            },
                        }
                        for start, end, label in entities
                    ]
                }
            ],
        }

    first_entities = [
        (alpha_start, beta_start, "FEATURE"),
        (beta_start, beta_end, "BRAND"),
        (gamma_start, gamma_end, "PRODUCT"),
        (delta_start, delta_end, "BRAND"),
        (zeta_start, zeta_end, "FEATURE"),
    ]
    second_entities = [
        (alpha_start, alpha_start + len("alpha"), "FEATURE"),
        (beta_start, beta_end, "PRODUCT"),
        (gamma_start, delta_start + 1, "PRODUCT"),
        (epsilon_start, epsilon_end, "PRODUCT"),
        (zeta_start, zeta_end, "FEATURE"),
    ]
    first_pass, second_pass = [task(first_entities)], [task(second_entities)]
    weak_import = [
        {
            "data": {"review_id": "review-1", "text": text},
            "predictions": [
                {
                    "result": [
                        {
                            "from_name": "label",
                            "type": "labels",
                            "value": {
                                "start": start,
                                "end": end,
                                "text": text[start:end],
                                "labels": [label],
                            },
                            "meta": {"source": "weak"},
                        }
                        for start, end, label in first_entities[:2]
                    ]
                }
            ],
        }
    ]

    metrics, diagnostic_rows = agreement_diagnostics(
        first_pass,
        second_pass,
        weak_preannotation_tasks=weak_import,
    )
    assert metrics["raw_offsets"]["label_aware_exact"]["f1"] == pytest.approx(0.2)
    assert metrics["trimmed_offsets"]["label_aware_exact"]["f1"] == pytest.approx(0.4)
    assert metrics["trimmed_offsets"]["span_only_exact"]["f1"] == pytest.approx(0.6)
    assert metrics["trimmed_offsets"]["overlap"]["true_positives"] == 3
    assert metrics["trimmed_offsets"]["per_label"]["FEATURE"]["f1"] == pytest.approx(1.0)
    assert metrics["label_confusion_matrix"]["BRAND"]["PRODUCT"] == 1
    assert metrics["pass1_unchanged_weak_labels"]["counts_by_label"] == {
        "PRODUCT": 0,
        "BRAND": 1,
        "FEATURE": 1,
    }
    assert set(diagnostic_rows["type"]) == {
        "label_mismatch",
        "boundary_mismatch",
        "only_in_pass1",
        "only_in_pass2",
    }

    first_path, second_path = tmp_path / "first.json", tmp_path / "second.json"
    weak_path = tmp_path / "weak.json"
    first_path.write_text(json.dumps(first_pass), encoding="utf-8")
    second_path.write_text(json.dumps(second_pass), encoding="utf-8")
    weak_path.write_text(json.dumps(weak_import), encoding="utf-8")
    metrics_path, csv_path = tmp_path / "agreement.json", tmp_path / "agreement_diagnostics.csv"
    config = {
        "data": {
            "label_studio_import_path": str(weak_path),
            "agreement_output_path": str(metrics_path),
            "agreement_diagnostics_path": str(csv_path),
        }
    }
    _run_agreement(config, str(first_path), str(second_path))
    stored_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    stored_rows = pd.read_csv(csv_path)
    assert stored_metrics["trimmed_offsets"]["label_aware_exact"]["f1"] == pytest.approx(0.4)
    assert stored_metrics["input_formats"] == {
        "pass1": "JSON (.json)",
        "pass2": "JSON (.json)",
    }
    assert len(stored_rows) == 4
    assert "pass1=JSON (.json), pass2=JSON (.json)" in caplog.text
