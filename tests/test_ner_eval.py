"""Synthetic tests for NER evaluation, weak baseline, BIO tags, and split isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cfip.models import ner_eval


def _row(review_id: str, text: str, entities: list[tuple[int, int, str]]) -> dict[str, Any]:
    return {"review_id": review_id, "text": text, "entities": entities}


def _docbin(path: Path, rows: list[dict[str, Any]]) -> None:
    spacy = pytest.importorskip("spacy")
    nlp = spacy.blank("en")
    docs = []
    for row in rows:
        doc = nlp.make_doc(row["text"])
        doc.user_data["review_id"] = row["review_id"]
        doc.ents = [doc.char_span(start, end, label=label) for start, end, label in row["entities"]]
        docs.append(doc)
    spacy.tokens.DocBin(store_user_data=True, docs=docs).to_disk(path)


def test_entity_metrics_bootstrap_and_error_types_are_deterministic(tmp_path: Path) -> None:
    gold = [
        _row("r1", "battery cover case", [(0, 7, "PRODUCT"), (8, 13, "BRAND")]),
        _row("r2", "scent smells", [(0, 5, "FEATURE")]),
    ]
    predicted = [
        _row("r1", "battery cover case", [(0, 7, "PRODUCT"), (8, 18, "BRAND")]),
        _row("r2", "scent smells", [(0, 5, "BRAND")]),
    ]
    gold_path, predicted_path = tmp_path / "gold.spacy", tmp_path / "predicted.spacy"
    _docbin(gold_path, gold)
    _docbin(predicted_path, predicted)
    gold = ner_eval._load_docbin(gold_path)
    predicted = ner_eval._load_docbin(predicted_path)
    first = ner_eval.evaluate_entities(gold, predicted, bootstrap_resamples=200, seed=9)
    second = ner_eval.evaluate_entities(gold, predicted, bootstrap_resamples=200, seed=9)
    assert first == second
    assert first["micro"]["true_positives"] == 1
    assert first["micro"]["support"] == 3
    assert first["per_label"]["PRODUCT"]["support"] == 1
    assert first["macro_f1"] == pytest.approx(1 / 3)
    assert first["relaxed_overlap"]["f1"] == pytest.approx(2 / 3)
    errors = ner_eval.error_analysis(gold, predicted)
    assert set(errors["error_type"]) == {"boundary_error", "label_confusion"}


def test_error_analysis_emits_false_positive_and_false_negative() -> None:
    gold = [_row("fn", "battery", [(0, 7, "FEATURE")]), _row("fp", "Sony", [])]
    predicted = [_row("fn", "battery", []), _row("fp", "Sony", [(0, 4, "BRAND")])]
    errors = ner_eval.error_analysis(gold, predicted)
    assert set(errors["error_type"]) == {"false_negative", "false_positive"}


def test_rules_baseline_matches_weak_import_by_review_id(tmp_path: Path) -> None:
    text = "Sony camera"
    test_rows = [_row("wanted", text, [(0, 4, "BRAND")])]
    weak_path = tmp_path / "weak.json"
    weak_path.write_text(
        json.dumps(
            [
                {
                    "data": {"review_id": "wanted"},
                    "predictions": [
                        {
                            "result": [
                                {
                                    "value": {
                                        "start": 0,
                                        "end": 4,
                                        "labels": ["BRAND"],
                                    }
                                }
                            ]
                        }
                    ],
                },
                {
                    "data": {"review_id": "other"},
                    "predictions": [
                        {
                            "result": [
                                {
                                    "value": {
                                        "start": 5,
                                        "end": 11,
                                        "labels": ["PRODUCT"],
                                    }
                                }
                            ]
                        }
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    assert ner_eval._weak_predictions(test_rows, weak_path)[0]["entities"] == [(0, 4, "BRAND")]


def test_class_bio_conversion_round_trip_uses_ate_offsets(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nbattery\nlife\nis\ngreat\n",
        encoding="utf-8",
    )
    tokenizer = transformers.BertTokenizerFast(vocab=str(vocab), do_lower_case=True)
    text = "battery life is great"
    row = _row("r1", text, [(0, 12, "PRODUCT"), (16, 21, "FEATURE")])
    encoded = ner_eval._docs_to_examples([row], tokenizer, 32)[0]
    tags = [encoded["labels"][index] for index in encoded["first_token_indices"]]
    assert ner_eval._decode_tags(tags, encoded["word_spans"]) == row["entities"]


def test_training_path_never_loads_test_without_eval_flag(tmp_path: Path, monkeypatch) -> None:
    train_rows = [_row("train", "Sony", [(0, 4, "BRAND")])]
    dev_rows = [_row("dev", "camera", [(0, 6, "PRODUCT")])]
    test_path = tmp_path / "test.spacy"
    _docbin(test_path, [_row("test", "testdata", [])])
    train_path, dev_path = tmp_path / "train.spacy", tmp_path / "dev.spacy"
    _docbin(train_path, train_rows)
    _docbin(dev_path, dev_rows)
    loaded: list[str] = []
    original_loader = ner_eval._load_docbin

    def recording_loader(path: str | Path) -> list[dict[str, Any]]:
        loaded.append(str(path))
        return original_loader(path)

    monkeypatch.setattr(ner_eval, "_load_docbin", recording_loader)
    fake_metrics = {
        "micro": {"f1": 0.0, "precision": 0.0, "recall": 0.0},
        "macro_f1": 0.0,
        "relaxed_overlap": {"f1": 0.0, "precision": 0.0, "recall": 0.0},
        "per_label": {
            label: {"f1": 0.0, "precision": 0.0, "recall": 0.0} for label in ner_eval.ENTITY_LABELS
        },
    }
    model_path = tmp_path / "fake-model"
    monkeypatch.setattr(
        ner_eval,
        "_train_spacy_seed",
        lambda *_args: (model_path, {"dev": fake_metrics}, 0.01),
    )
    monkeypatch.setattr(
        ner_eval,
        "_evaluate_saved_model",
        lambda _variant, _model, rows, _config: [{**row, "entities": []} for row in rows],
    )
    monkeypatch.setattr(ner_eval, "_log_run", lambda *_args, **_kwargs: None)
    config = {
        "seed": 7,
        "seeds": [7],
        "data": {
            "docbin_paths": {
                "train": str(train_path),
                "dev": str(dev_path),
                "test": str(test_path),
            }
        },
        "training": {"smoke_review_count": None},
        "evaluation": {
            "bootstrap_resamples": 10,
            "confidence_level": 0.95,
            "minimum_iou": 0.5,
        },
        "output_dir": str(tmp_path / "out"),
    }
    ner_eval.run(config, eval_test=False, variant="spacy")
    assert loaded == [str(train_path), str(dev_path)]
    assert Path(config["output_dir"], "metrics_val.json").is_file()
    assert not Path(config["output_dir"], "metrics_test.json").exists()


def test_bootstrap_empty_or_mismatched_review_ids_are_handled() -> None:
    row = _row("r1", "Sony", [(0, 4, "BRAND")])
    metrics = ner_eval.evaluate_entities([row], [row], bootstrap_resamples=20, seed=1)
    assert metrics["micro"]["f1"] == 1.0
    assert metrics["micro"]["bootstrap_ci"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="review_id sets differ"):
        ner_eval.evaluate_entities([row], [], bootstrap_resamples=0, seed=1)
