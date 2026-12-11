"""Optional tiny-model integration tests; no pretrained weights or network."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from cfip.models.transformer import train_transformer  # noqa: E402
from cfip.utils.seed import set_seed  # noqa: E402


def _tiny_components(tmp_path):
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nbad\ngood\nproduct\nworks\nnot\naverage\n",
        encoding="utf-8",
    )
    tokenizer = transformers.BertTokenizerFast(vocab=str(vocab_path), do_lower_case=True)
    model_config = transformers.BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        num_labels=3,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = transformers.BertForSequenceClassification(model_config)
    return model, tokenizer


def _config(tmp_path, epochs):
    return {
        "seed": 13,
        "labels": ["neg", "neu", "pos"],
        "data": {
            "label_col": "label",
            "split_hash_path": str(tmp_path / "missing.sha256"),
            "split_manifest_hash": "a" * 64,
        },
        "model": {"name": "tiny-local", "max_length": 12, "class_weighted_loss": False},
        "training": {
            "learning_rate": 0.01,
            "batch_size": 8,
            "gradient_accumulation_steps": 1,
            "epochs": epochs,
            "warmup_ratio": 0.0,
            "weight_decay": 0.0,
            "fp16": False,
            "early_stopping_patience": 100,
            "stratified_subsample_size": None,
            "token_stats_sample_size": 32,
            "num_workers": 0,
        },
        "evaluation": {"bootstrap_resamples": 20, "confidence_level": 0.95, "ece_bins": 10},
        "mlflow": {
            "tracking_uri": str(tmp_path / "mlflow.db"),
            "experiment": "tiny-test",
            "run_name": "tiny",
        },
        "output_dir": str(tmp_path / "run"),
    }


def _frame(split):
    texts = ["bad"] * 10 + ["average"] * 10 + ["good"] * 12
    labels = ["neg"] * 10 + ["neu"] * 10 + ["pos"] * 12
    import pandas as pd

    return pd.DataFrame(
        {
            "review_id": [f"{split}-{index}" for index in range(32)],
            "category": ["test"] * 32,
            "text": texts,
            "label": labels,
            "split": [split] * 32,
        }
    )


def test_tiny_bert_overfits_and_resume_restores_checkpoint(tmp_path, monkeypatch) -> None:
    torch.set_num_threads(1)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    frame = _frame("train")
    validation = _frame("val")
    # The model is built before train_transformer calls set_seed, so seed here.
    # Without this, the random init depends on ambient RNG state left by earlier
    # tests, and some inits never overfit 32 rows.
    set_seed(13)
    model, tokenizer = _tiny_components(tmp_path)
    result = train_transformer(
        _config(tmp_path, 100),
        train_frame=frame,
        validation_frame=validation,
        model=model,
        tokenizer=tokenizer,
        log_to_mlflow=False,
    )
    assert result.best_val_macro_f1 >= 0.95, result.per_epoch_val_metrics
    set_seed(13)
    resumed_model, resumed_tokenizer = _tiny_components(tmp_path)
    resumed = train_transformer(
        _config(tmp_path, 101),
        resume=True,
        train_frame=frame,
        validation_frame=validation,
        model=resumed_model,
        tokenizer=resumed_tokenizer,
        log_to_mlflow=False,
    )
    assert len(resumed.per_epoch_val_metrics) >= len(result.per_epoch_val_metrics)
