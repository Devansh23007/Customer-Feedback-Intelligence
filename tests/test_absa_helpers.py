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
from cfip.models.absa_pipeline import ABSAPipeline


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


def test_pipeline_microbatch_outputs_match_for_batch_sizes_one_and_seven(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(19)
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nbattery\nlife\nscreen\nworks\nwell\n"
        "very\nlong\nlasting\nand\nbright\nclear\ntoday\n",
        encoding="utf-8",
    )
    tokenizer = transformers.BertTokenizerFast(vocab=str(vocab), do_lower_case=True)
    ate_config = transformers.BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=24,
        num_labels=3,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    ate_model = transformers.BertForTokenClassification(ate_config).eval()
    with torch.no_grad():
        ate_model.classifier.weight.zero_()
        ate_model.classifier.bias.fill_(-100.0)
        ate_model.classifier.bias[1] = 100.0
    apc_config = transformers.BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=24,
        num_labels=3,
        id2label={0: "neg", 1: "neu", 2: "pos"},
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    apc_model = transformers.BertForSequenceClassification(apc_config).eval()

    def make_pipeline(batch_size: int) -> ABSAPipeline:
        pipeline = ABSAPipeline.__new__(ABSAPipeline)
        pipeline.torch = torch
        pipeline.device = torch.device("cpu")
        pipeline.ate_tokenizer = tokenizer
        pipeline.apc_tokenizer = tokenizer
        pipeline.ate_model = ate_model
        pipeline.apc_model = apc_model
        pipeline.max_length = 64
        pipeline.apc_max_length = 64
        pipeline.ate_batch_size = batch_size
        pipeline.apc_batch_size = batch_size
        pipeline.polarity_labels = ["neg", "neu", "pos"]
        return pipeline

    forward_calls = {"ate": 0, "apc": 0}

    def require_inference_mode(module, _inputs):
        assert torch.is_inference_mode_enabled()
        if module is ate_model:
            forward_calls["ate"] += 1
        elif module is apc_model:
            forward_calls["apc"] += 1

    ate_hook = ate_model.register_forward_pre_hook(require_inference_mode)
    apc_hook = apc_model.register_forward_pre_hook(require_inference_mode)
    texts = [
        "battery works",
        "screen works very well today",
        "battery life lasts long",
        "screen is bright and clear",
        "battery works well",
        "screen bright",
        "battery life works very well",
    ]
    try:
        single = make_pipeline(1).predict_batch(texts)
        seven = make_pipeline(7).predict_batch(texts)
    finally:
        ate_hook.remove()
        apc_hook.remove()

    assert len(single) == len(seven) == len(texts)
    assert forward_calls["ate"] > 0 and forward_calls["apc"] > 0
    assert any(single)
    for single_row, seven_row in zip(single, seven, strict=True):
        assert len(single_row) == len(seven_row)
        for one, batched in zip(single_row, seven_row, strict=True):
            assert (one["term"], one["start"], one["end"], one["polarity"]) == (
                batched["term"],
                batched["start"],
                batched["end"],
                batched["polarity"],
            )
            assert one["confidence"] == pytest.approx(batched["confidence"], abs=1e-6)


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
