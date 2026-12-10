"""Offline tests for the ABSA token and pair helpers."""

import pytest

from cfip.evaluation.metrics import classification_metrics
from cfip.models.absa_apc import (
    build_apc_examples,
    build_sentence_pair,
    compute_apc_class_weights,
    match_aspect_predictions,
)
from cfip.models.absa_ate import (
    align_aspects_to_bio,
    bootstrap_exact_f1_ci,
    decode_bio_spans,
    span_metrics,
)


def test_sentence_pair_and_apc_weights_and_conflict_filter():
    assert build_sentence_pair("works well", "battery") == ("works well", "battery")
    weights = compute_apc_class_weights(["pos", "pos", "neu", "neg"], ["pos", "neu", "neg"])
    assert weights["neu"] > weights["pos"]
    rows = [
        {
            "sentence_id": "x",
            "domain": "laptops",
            "text": "battery",
            "aspect_terms": [
                {"term": "battery", "start": 0, "end": 7, "polarity": "conflict"},
                {"term": "battery", "start": 0, "end": 7, "polarity": "pos"},
            ],
        }
    ]
    kept, dropped = build_apc_examples(rows, include_conflict=False, labels=["pos", "neu", "neg"])
    assert dropped == 1 and len(kept) == 1


def test_exact_end_to_end_requires_span_and_polarity():
    gold = [{"start": 0, "end": 7, "polarity": "pos"}]
    assert match_aspect_predictions(gold, [{"start": 0, "end": 7, "polarity": "pos"}])["f1"] == 1.0
    assert (
        match_aspect_predictions(gold, [{"start": 0, "end": 7, "polarity": "neg"}])["true_positive"]
        == 0
    )
    assert (
        match_aspect_predictions(gold, [{"start": 1, "end": 7, "polarity": "pos"}])["true_positive"]
        == 0
    )


def test_span_metrics_and_bootstrap_known_case():
    gold = [{(0, 4), (6, 10)}]
    pred = [{(0, 4), (7, 10)}]
    metrics = span_metrics(gold, pred)
    assert metrics["exact_true_positive"] == 1
    assert metrics["overlap_true_positive"] == 2
    assert bootstrap_exact_f1_ci(
        [{(0, 4)}], [{(0, 4)}], resamples=50, seed=1, confidence_level=0.95
    ) == (1.0, 1.0)


def test_apc_confusion_metrics_known_values():
    metrics = classification_metrics(
        ["pos", "neg"],
        ["pos", "neg"],
        labels=["pos", "neg", "neu"],
        resamples=50,
        seed=2,
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == pytest.approx(2 / 3)
    assert metrics["confusion_matrix"].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]


def test_ate_bio_char_offset_round_trip_tiny_random_bert(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nbattery\nlife\nis\ngreat\n;\nmicro\n##phone\n",
        encoding="utf-8",
    )
    tokenizer = transformers.BertTokenizerFast(vocab=str(vocab), do_lower_case=True)
    config = transformers.BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=24,
        num_labels=3,
    )
    model = transformers.BertForTokenClassification(config)
    assert model.classifier.out_features == 3
    text = "battery life is great; microphone"
    terms = [
        {"term": "battery life", "start": 0, "end": 12, "polarity": "pos"},
        {
            "term": "microphone",
            "start": text.index("microphone"),
            "end": len(text),
            "polarity": "neu",
        },
    ]
    encoded = align_aspects_to_bio(tokenizer, text, terms, max_length=32)
    tags = [encoded["labels"][index] for index in encoded["first_token_indices"]]
    assert decode_bio_spans(tags, encoded["word_spans"]) == [
        (0, 12),
        (text.index("microphone"), len(text)),
    ]
    assert encoded["labels"].count(-100) >= 2
    del torch


def test_training_split_loaders_do_not_open_test(monkeypatch):
    from cfip.models import absa_apc, absa_ate

    calls = []
    rows = {
        "train.parquet": [
            {"sentence_id": "l:1", "domain": "laptops", "text": "x", "aspect_terms": "[]"}
        ],
        "val.parquet": [
            {"sentence_id": "l:2", "domain": "laptops", "text": "y", "aspect_terms": "[]"}
        ],
    }

    def read(path):
        calls.append(str(path))
        return __import__("pandas").DataFrame(rows[str(path)])

    monkeypatch.setattr(absa_ate.pd, "read_parquet", read)
    config = {
        "data": {
            "train_path": "train.parquet",
            "val_path": "val.parquet",
            "test_path": "test.parquet",
        }
    }
    absa_ate.load_training_splits(config)
    assert calls == ["train.parquet", "val.parquet"]
    calls.clear()
    monkeypatch.setattr(absa_apc.pd, "read_parquet", read)
    absa_apc.load_training_splits(config)
    assert calls == ["train.parquet", "val.parquet"]
