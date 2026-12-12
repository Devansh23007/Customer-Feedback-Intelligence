"""Train and evaluate SemEval aspect-term extraction with character spans."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import write_parquet_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
BIO_LABELS = ["O", "B-ASP", "I-ASP"]
BIO_TO_ID = {label: index for index, label in enumerate(BIO_LABELS)}
ID_TO_BIO = {index: label for label, index in BIO_TO_ID.items()}


def decode_aspect_terms(value: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the serialized aspect annotations as a list of span dictionaries."""
    decoded = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, list):
        raise ValueError("aspect_terms must be a JSON list")
    return [dict(term) for term in decoded]


def resolve_overlapping_spans(aspects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose non-overlapping ATE spans: earlier start wins, then longer at a tie."""
    ordered = sorted(
        aspects,
        key=lambda item: (
            int(item["start"]),
            -int(item["end"]) + int(item["start"]),
            str(item["term"]),
        ),
    )
    kept: list[dict[str, Any]] = []
    last_end = -1
    seen: set[tuple[int, int, str]] = set()
    for aspect in ordered:
        start, end = int(aspect["start"]), int(aspect["end"])
        key = (start, end, str(aspect["term"]))
        if key in seen or start < last_end:
            continue
        kept.append(aspect)
        seen.add(key)
        last_end = end
    return kept


def align_aspects_to_bio(
    tokenizer: Any,
    text: str,
    aspects: list[dict[str, Any]],
    *,
    max_length: int,
) -> dict[str, Any]:
    """Encode text and assign BIO only to each word's first sub-token."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("ATE requires a fast tokenizer with offset mappings")
    encoded = tokenizer(text, truncation=True, max_length=max_length, return_offsets_mapping=True)
    word_ids = encoded.word_ids()
    groups: dict[int, list[int]] = {}
    for token_index, word_id in enumerate(word_ids):
        if word_id is not None:
            groups.setdefault(int(word_id), []).append(token_index)
    word_spans: list[tuple[int, int]] = []
    first_indices: list[int] = []
    for token_indices in groups.values():
        spans = [encoded["offset_mapping"][index] for index in token_indices]
        valid_spans = [(int(start), int(end)) for start, end in spans if int(end) > int(start)]
        if not valid_spans:
            continue
        word_spans.append(
            (min(start for start, _end in valid_spans), max(end for _start, end in valid_spans))
        )
        first_indices.append(token_indices[0])
    labels = [-100] * len(encoded["input_ids"])
    resolved = resolve_overlapping_spans(aspects)
    for aspect in resolved:
        start, end = int(aspect["start"]), int(aspect["end"])
        matching_words = [
            word_index
            for word_index, (word_start, word_end) in enumerate(word_spans)
            if word_start < end and word_end > start
        ]
        for position, word_index in enumerate(matching_words):
            label = "B-ASP" if position == 0 else "I-ASP"
            labels[first_indices[word_index]] = BIO_TO_ID[label]
    for word_index, token_indices in enumerate(groups.values()):
        first_index = first_indices[word_index]
        if labels[first_index] == -100:
            labels[first_index] = BIO_TO_ID["O"]
        for token_index in token_indices[1:]:
            labels[token_index] = -100
    return {
        "input_ids": [int(value) for value in encoded["input_ids"]],
        "attention_mask": [int(value) for value in encoded["attention_mask"]],
        "labels": labels,
        "first_token_indices": first_indices,
        "word_spans": word_spans,
    }


def decode_bio_spans(
    token_tags: list[int] | list[str], word_spans: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Decode first-subtoken BIO predictions into character spans."""
    spans: list[tuple[int, int]] = []
    active_start: int | None = None
    active_end = 0
    for tag_value, (start, end) in zip(token_tags, word_spans, strict=False):
        tag = (
            ID_TO_BIO.get(int(tag_value), "O")
            if isinstance(tag_value, (int, np.integer))
            else tag_value
        )
        if tag == "B-ASP":
            if active_start is not None:
                spans.append((active_start, active_end))
            active_start, active_end = start, end
        elif tag == "I-ASP" and active_start is not None:
            active_end = end
        else:
            if active_start is not None:
                spans.append((active_start, active_end))
                active_start = None
    if active_start is not None:
        spans.append((active_start, active_end))
    return spans


def _span_counts(
    gold: list[set[tuple[int, int]]], pred: list[set[tuple[int, int]]], *, relaxed: bool
) -> tuple[int, int, int]:
    """Count entity matches, using exact boundaries or greedy positive overlap."""
    true_positive = predicted_count = gold_count = 0
    for gold_spans, predicted_spans in zip(gold, pred, strict=True):
        gold_count += len(gold_spans)
        predicted_count += len(predicted_spans)
        unmatched = set(gold_spans)
        for predicted in sorted(predicted_spans):
            if not relaxed:
                match = predicted if predicted in unmatched else None
            else:
                match = next(
                    (
                        truth
                        for truth in sorted(unmatched)
                        if max(predicted[0], truth[0]) < min(predicted[1], truth[1])
                    ),
                    None,
                )
            if match is not None:
                true_positive += 1
                unmatched.remove(match)
    return true_positive, predicted_count, gold_count


def span_metrics(
    gold: list[set[tuple[int, int]]], pred: list[set[tuple[int, int]]]
) -> dict[str, float | int]:
    """Report exact and relaxed entity-level span precision, recall, and F1."""
    result: dict[str, float | int] = {}
    for name, relaxed in (("exact", False), ("overlap", True)):
        true_positive, predicted_count, gold_count = _span_counts(gold, pred, relaxed=relaxed)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / gold_count if gold_count else 0.0
        result.update(
            {
                f"{name}_precision": precision,
                f"{name}_recall": recall,
                f"{name}_f1": 2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0,
                f"{name}_true_positive": true_positive,
                f"{name}_predicted": predicted_count,
                f"{name}_gold": gold_count,
            }
        )
    return result


def bootstrap_exact_f1_ci(
    gold: list[set[tuple[int, int]]],
    pred: list[set[tuple[int, int]]],
    *,
    resamples: int,
    seed: int,
    confidence_level: float,
) -> tuple[float, float]:
    """Bootstrap sentence rows for the exact entity-span F1 confidence interval."""
    if len(gold) != len(pred) or not gold or resamples < 1:
        raise ValueError("gold/pred must be aligned and non-empty; resamples must be positive")
    rng = np.random.default_rng(seed)
    scores = []
    for indices in rng.integers(0, len(gold), size=(resamples, len(gold))):
        metrics = span_metrics([gold[int(i)] for i in indices], [pred[int(i)] for i in indices])
        scores.append(float(metrics["exact_f1"]))
    alpha = (1 - confidence_level) / 2
    bounds = np.quantile(np.asarray(scores), [alpha, 1 - alpha])
    return float(bounds[0]), float(bounds[1])


def _rows(path: str | Path) -> list[dict[str, Any]]:
    """Load a prepared split and decode serialized annotation fields."""
    frame = pd.read_parquet(path)
    rows: list[dict[str, Any]] = frame.to_dict(orient="records")
    for row in rows:
        row["aspect_terms"] = decode_aspect_terms(row["aspect_terms"])
    return rows


def load_training_splits(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load only prepared TRAIN and VAL paths; TEST is accessed by the eval CLI only."""
    return _rows(config["data"]["train_path"]), _rows(config["data"]["val_path"])


def _pad_batch(examples: list[dict[str, Any]], tokenizer: Any, torch: Any) -> dict[str, Any]:
    """Dynamically pad token-classification examples and ignore padded labels."""
    model_inputs = [
        {key: item[key] for key in ("input_ids", "attention_mask") if key in item}
        for item in examples
    ]
    padded: dict[str, Any] = tokenizer.pad(model_inputs, padding=True, return_tensors="pt")
    width = int(padded["input_ids"].shape[1])
    labels = [item["labels"] + [-100] * (width - len(item["labels"])) for item in examples]
    padded["labels"] = torch.tensor(labels, dtype=torch.long)
    return padded


def _example_records(
    rows: list[dict[str, Any]], tokenizer: Any, max_length: int
) -> list[dict[str, Any]]:
    """Prepare input ids and offset-backed labels for all rows of a split."""
    examples = []
    for row in rows:
        aligned = align_aspects_to_bio(
            tokenizer, row["text"], row["aspect_terms"], max_length=max_length
        )
        examples.append({**row, **aligned})
    return examples


def _evaluate(
    model: Any,
    examples: list[dict[str, Any]],
    *,
    tokenizer: Any,
    torch: Any,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Predict spans and compute exact/overlap metrics by domain and combined."""
    model.eval()
    device = next(model.parameters()).device
    outputs: list[dict[str, Any]] = []
    gold_by_row: list[set[tuple[int, int]]] = []
    pred_by_row: list[set[tuple[int, int]]] = []
    gold_tags_by_row: list[list[str]] = []
    pred_tags_by_row: list[list[str]] = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch_rows = examples[start : start + batch_size]
            batch = _pad_batch(batch_rows, tokenizer, torch)
            inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            logits = model(**inputs).logits.cpu().numpy()
            for row, row_logits in zip(batch_rows, logits, strict=True):
                predicted_tags = row_logits.argmax(axis=-1).tolist()
                selected_tags = [predicted_tags[index] for index in row["first_token_indices"]]
                gold_tags_by_row.append(
                    [ID_TO_BIO[int(row["labels"][index])] for index in row["first_token_indices"]]
                )
                pred_tags_by_row.append([ID_TO_BIO[int(tag)] for tag in selected_tags])
                predicted_spans = set(decode_bio_spans(selected_tags, row["word_spans"]))
                true_spans = {
                    (int(term["start"]), int(term["end"]))
                    for term in resolve_overlapping_spans(row["aspect_terms"])
                }
                gold_by_row.append(true_spans)
                pred_by_row.append(predicted_spans)
                outputs.append(
                    {
                        "sentence_id": row["sentence_id"],
                        "domain": row["domain"],
                        "gold_spans": sorted(true_spans),
                        "predicted_spans": sorted(predicted_spans),
                        "text": row["text"],
                    }
                )
    metrics: dict[str, Any] = {"combined": span_metrics(gold_by_row, pred_by_row)}
    metrics["combined"].update(_seqeval_metrics(gold_tags_by_row, pred_tags_by_row))
    for domain in sorted({str(row["domain"]) for row in examples}):
        indices = [index for index, row in enumerate(examples) if row["domain"] == domain]
        metrics[domain] = span_metrics(
            [gold_by_row[index] for index in indices], [pred_by_row[index] for index in indices]
        )
        metrics[domain].update(
            _seqeval_metrics(
                [gold_tags_by_row[index] for index in indices],
                [pred_tags_by_row[index] for index in indices],
            )
        )
    return outputs, metrics


def _seqeval_metrics(gold: list[list[str]], predicted: list[list[str]]) -> dict[str, float]:
    """Compute sequence-tag entity precision/recall/F1 with the existing seqeval extra."""
    try:
        seqeval = importlib.import_module("seqeval.metrics")
    except ImportError:
        raise RuntimeError("ATE evaluation requires the existing [nlp] seqeval extra") from None
    return {
        "seqeval_entity_precision": float(
            seqeval.precision_score(gold, predicted, zero_division=0)
        ),
        "seqeval_entity_recall": float(seqeval.recall_score(gold, predicted, zero_division=0)),
        "seqeval_entity_f1": float(seqeval.f1_score(gold, predicted, zero_division=0)),
    }


def train(config: dict[str, Any], *, resume: bool = False) -> dict[str, Any]:
    """Train ATE on TRAIN, select on VAL entity F1, and never load TEST."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    set_seed(int(config["seed"]))
    train_rows, val_rows = load_training_splits(config)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best_model"
    tokenizer_source = best_dir if resume else config["model"]["name"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tokenizer_source, use_fast=True, local_files_only=resume
    )
    if not tokenizer.is_fast:
        raise ValueError("ATE requires a fast tokenizer")
    train_examples = _example_records(train_rows, tokenizer, int(config["model"]["max_length"]))
    val_examples = _example_records(val_rows, tokenizer, int(config["model"]["max_length"]))
    sample_size = config["training"].get("stratified_subsample_size")
    if sample_size is not None and int(sample_size) < len(train_examples):
        rng = np.random.default_rng(int(config["seed"]))
        train_examples = [
            train_examples[int(i)]
            for i in rng.choice(len(train_examples), int(sample_size), replace=False)
        ]
    token_lengths = np.asarray(
        [sum(example["attention_mask"]) for example in train_examples], dtype=float
    )
    token_length_stats = {
        "p50": float(np.percentile(token_lengths, 50)),
        "p95": float(np.percentile(token_lengths, 95)),
        "p99": float(np.percentile(token_lengths, 99)),
    }
    model = (
        transformers.AutoModelForTokenClassification.from_pretrained(
            best_dir, local_files_only=True
        )
        if resume
        else transformers.AutoModelForTokenClassification.from_pretrained(
            config["model"]["name"],
            num_labels=len(BIO_LABELS),
            id2label=ID_TO_BIO,
            label2id=BIO_TO_ID,
        )
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    batch_size = int(config["training"]["batch_size"])
    steps_per_epoch = math.ceil(len(train_examples) / batch_size)
    total_steps = max(1, steps_per_epoch * int(config["training"]["epochs"]))
    warmup = int(total_steps * float(config["training"]["warmup_ratio"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            float(step + 1) / max(1, warmup)
            if step < warmup
            else max(0.0, float(total_steps - step) / max(1, total_steps - warmup))
        ),
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=torch.cuda.is_available() and bool(config["training"]["fp16"])
    )
    checkpoint_dir = output_dir / "checkpoints"
    latest_pointer = checkpoint_dir / "latest_checkpoint.json"
    start_epoch, best_f1, patience, history = 0, -1.0, 0, []
    if resume:
        checkpoint_name = json.loads(latest_pointer.read_text(encoding="utf-8"))["checkpoint"]
        state = torch.load(
            checkpoint_dir / checkpoint_name, map_location=device, weights_only=False
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_f1, patience, history = (
            int(state["epoch"]) + 1,
            float(state["best_f1"]),
            int(state["patience"]),
            list(state["history"]),
        )
        torch.set_rng_state(state["torch_rng"].cpu())
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        if torch.cuda.is_available() and "cuda_rng" in state:
            torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["cuda_rng"]])
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    session_start = time.perf_counter()
    with mlflow.start_run(run_name=config["mlflow"]["run_name"]) as run:
        mlflow.log_dict(config, "config.yaml")
        mlflow.set_tags({"phase": "2B", "git_sha": _git_sha(), "split_hash": _data_hash(config)})
        for epoch in range(start_epoch, int(config["training"]["epochs"])):
            model.train()
            order = np.random.default_rng(int(config["seed"]) + epoch).permutation(
                len(train_examples)
            )
            loss_total = 0.0
            for offset in range(0, len(order), batch_size):
                batch_rows = [
                    train_examples[int(index)] for index in order[offset : offset + batch_size]
                ]
                batch = _pad_batch(batch_rows, tokenizer, torch)
                labels = batch.pop("labels").to(device)
                inputs = {key: value.to(device) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", enabled=scaler.is_enabled()):
                    loss = model(**inputs, labels=labels).loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                loss_total += float(loss.detach().cpu().item())
            _predictions, val_metrics = _evaluate(
                model, val_examples, tokenizer=tokenizer, torch=torch, batch_size=batch_size
            )
            score = float(val_metrics["combined"]["exact_f1"])
            entry = {
                "epoch": epoch + 1,
                "train_loss": loss_total / max(1, steps_per_epoch),
                **val_metrics,
            }
            history.append(entry)
            if score > best_f1:
                best_f1, patience = score, 0
                best_dir = output_dir / "best_model"
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                (output_dir / "metrics_val.json").write_text(
                    json.dumps(val_metrics, indent=2), encoding="utf-8"
                )
            else:
                patience += 1
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            state_path = checkpoint_dir / f"epoch-{epoch + 1:04d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_f1": best_f1,
                    "patience": patience,
                    "history": history,
                    "torch_rng": torch.get_rng_state(),
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    **(
                        {"cuda_rng": torch.cuda.get_rng_state_all()}
                        if torch.cuda.is_available()
                        else {}
                    ),
                },
                state_path,
            )
            latest_pointer.write_text(json.dumps({"checkpoint": state_path.name}), encoding="utf-8")
            mlflow.log_metric("val_exact_entity_f1", score, step=epoch + 1)
            mlflow.log_metric("train_loss", entry["train_loss"], step=epoch + 1)
            for domain, domain_metrics in val_metrics.items():
                if isinstance(domain_metrics, dict):
                    mlflow.log_metric(
                        f"val_{domain}_exact_entity_f1",
                        float(domain_metrics["exact_f1"]),
                        step=epoch + 1,
                    )
            if patience >= int(config["training"]["early_stopping_patience"]):
                break
        gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else None
        summary = _run_summary(
            config,
            history,
            best_f1,
            time.perf_counter() - session_start,
            token_length_stats=token_length_stats,
            gpu_name=gpu_name,
        )
        summary["mlflow_run_id"] = run.info.run_id
        (output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        mlflow.log_artifact(str(output_dir / "run_summary.json"))
        mlflow.log_artifacts(str(output_dir / "best_model"), artifact_path="best_model")
    return summary


def _git_sha() -> str:
    """Return local git SHA when available, without network access."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


def _sha(path: str | Path) -> str:
    """Hash a local input file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _data_hash(config: dict[str, Any]) -> str:
    """Hash the configured train and validation file digests."""
    raw = "".join(_sha(config["data"][f"{split}_path"]) for split in ("train", "val"))
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def _run_summary(
    config: dict[str, Any],
    history: list[dict[str, Any]],
    best_f1: float,
    duration: float,
    *,
    token_length_stats: dict[str, float],
    gpu_name: str | None,
) -> dict[str, Any]:
    """Create the shared run-summary fields needed for MLflow import."""
    return {
        "model_name": str(config["model"]["name"]),
        "config": config,
        "seed": int(config["seed"]),
        "git_sha": _git_sha(),
        "split_manifest_hash": _data_hash(config),
        "data_file_hashes": {
            split: _sha(config["data"][f"{split}_path"]) for split in ("train", "val")
        },
        "library_versions": _versions(),
        "per_epoch_val_metrics": history,
        "gpu_name": gpu_name,
        "train_time_seconds": float(duration),
        "token_length_stats": token_length_stats,
        "class_weights": None,
        "best_epoch": max(
            (int(row["epoch"]) for row in history if row["combined"]["exact_f1"] == best_f1),
            default=0,
        ),
        "best_val_macro_f1": float(best_f1),
        "output_dir": str(config["output_dir"]),
        "mlflow_run_id": None,
        "phase": "2B",
    }


def _versions() -> dict[str, str]:
    """Collect installed model-library versions without optional imports."""
    metadata = importlib.import_module("importlib.metadata")
    versions = {}
    for name in ("torch", "transformers", "seqeval", "numpy", "pandas"):
        try:
            versions[name] = str(metadata.version(name))
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _evaluate_test(config: dict[str, Any]) -> dict[str, Any]:
    """Read official SemEval TEST only after explicit --eval-test."""
    import torch
    import transformers

    rows = _rows(config["data"]["test_path"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config["output_dir"] + "/best_model", local_files_only=True
    )
    model = transformers.AutoModelForTokenClassification.from_pretrained(
        config["output_dir"] + "/best_model", local_files_only=True
    )
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    examples = _example_records(rows, tokenizer, int(config["model"]["max_length"]))
    predictions, metrics = _evaluate(
        model,
        examples,
        tokenizer=tokenizer,
        torch=torch,
        batch_size=int(config["training"]["batch_size"]),
    )
    metrics["combined"]["exact_f1_ci"] = bootstrap_exact_f1_ci(
        [set(row["gold_spans"]) for row in predictions],
        [set(row["predicted_spans"]) for row in predictions],
        resamples=int(config["training"]["bootstrap_resamples"]),
        seed=int(config["seed"]),
        confidence_level=float(config["training"]["confidence_level"]),
    )
    for domain in sorted({str(row["domain"]) for row in predictions}):
        domain_rows = [row for row in predictions if row["domain"] == domain]
        metrics[domain]["exact_f1_ci"] = bootstrap_exact_f1_ci(
            [set(row["gold_spans"]) for row in domain_rows],
            [set(row["predicted_spans"]) for row in domain_rows],
            resamples=int(config["training"]["bootstrap_resamples"]),
            seed=int(config["seed"]),
            confidence_level=float(config["training"]["confidence_level"]),
        )
    output_dir = Path(config["output_dir"])
    (output_dir / "metrics_test.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_parquet_atomic(
        pd.DataFrame(predictions), output_dir / "predictions_test.parquet", index=False
    )
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"{config['mlflow']['run_name']}-test"):
        mlflow.log_dict(config, "config.yaml")
        mlflow.log_metrics(
            {
                f"{group}_{metric}": float(value)
                for group, group_metrics in metrics.items()
                if isinstance(group_metrics, dict)
                for metric, value in group_metrics.items()
                if isinstance(value, (int, float))
            }
        )
        mlflow.log_artifact(str(output_dir / "metrics_test.json"))
        mlflow.log_artifact(str(output_dir / "predictions_test.parquet"))
        mlflow.set_tags(
            {
                "phase": "2B",
                "evaluation": "test",
                "git_sha": _git_sha(),
                "split_hash": _data_hash(config),
            }
        )
    return metrics


def main() -> None:
    """Train ATE or evaluate the saved model on TEST with an explicit flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/absa_ate.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from cfip.models.transformer import apply_overrides

    config = apply_overrides(load_yaml(args.config), args.override)
    if args.eval_test:
        _evaluate_test(config)
    else:
        train(config, resume=args.resume)


if __name__ == "__main__":
    main()
