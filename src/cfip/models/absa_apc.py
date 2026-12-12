"""Train and evaluate SemEval aspect-polarity classification."""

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
from sklearn.model_selection import train_test_split

from cfip.evaluation.metrics import classification_metrics
from cfip.models.absa_ate import decode_aspect_terms
from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import write_parquet_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


def _labels(config: dict[str, Any]) -> list[str]:
    """Resolve the configured three-class or conflict-enabled APC label set."""
    names = list(config["model"]["labels"])
    return (
        names
        if bool(config["data"]["include_conflict"])
        else [name for name in names if name != "conflict"]
    )


def build_sentence_pair(sentence: str, aspect_term: str) -> tuple[str, str]:
    """Return sequence pair inputs; BERT formats them as CLS sentence SEP aspect SEP."""
    return sentence, aspect_term


def compute_apc_class_weights(labels: list[str], class_names: list[str]) -> dict[str, float]:
    """Calculate standard inverse-frequency weights, balanced over training rows."""
    if not labels or not class_names:
        raise ValueError("labels and class_names must be non-empty")
    counts = {label: labels.count(label) for label in class_names}
    missing = [label for label, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Training data is missing classes: {', '.join(missing)}")
    total = len(labels)
    return {label: total / (len(class_names) * counts[label]) for label in class_names}


def build_apc_examples(
    rows: list[dict[str, Any]], *, include_conflict: bool, labels: list[str]
) -> tuple[list[dict[str, Any]], int]:
    """Expand each sentence into (sentence, aspect term, polarity) records."""
    examples: list[dict[str, Any]] = []
    dropped_conflicts = 0
    seen: set[tuple[str, int, int, str, str]] = set()
    for row in rows:
        terms = decode_aspect_terms(row.get("aspect_terms", []))
        for term in terms:
            polarity = str(term["polarity"])
            if polarity == "conflict" and not include_conflict:
                dropped_conflicts += 1
                continue
            if polarity not in labels:
                raise ValueError(f"Polarity {polarity!r} is not in configured labels")
            duplicate_key = (
                str(row["sentence_id"]),
                int(term["start"]),
                int(term["end"]),
                str(term["term"]),
                polarity,
            )
            if duplicate_key in seen:
                continue
            seen.add(duplicate_key)
            examples.append(
                {
                    "sentence_id": row["sentence_id"],
                    "domain": row["domain"],
                    "sentence": str(row["text"]),
                    "aspect_term": str(term["term"]),
                    "start": int(term["start"]),
                    "end": int(term["end"]),
                    "label": polarity,
                }
            )
    return examples, dropped_conflicts


def match_aspect_predictions(
    gold: list[dict[str, Any]], predicted: list[dict[str, Any]]
) -> dict[str, int | float]:
    """Match predicted (term, polarity) only when both character boundaries and label match."""
    remaining = {(int(item["start"]), int(item["end"]), str(item["polarity"])) for item in gold}
    true_positive = 0
    for item in predicted:
        key = (int(item["start"]), int(item["end"]), str(item["polarity"]))
        if key in remaining:
            remaining.remove(key)
            true_positive += 1
    predicted_count = len(predicted)
    gold_count = len(remaining) + true_positive
    precision = true_positive / predicted_count if predicted_count else 0.0
    recall = true_positive / gold_count if gold_count else 0.0
    return {
        "true_positive": true_positive,
        "predicted": predicted_count,
        "gold": gold_count,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def _rows(path: str | Path) -> list[dict[str, Any]]:
    """Read one explicit prepared split and decode its annotation column."""
    frame = pd.read_parquet(path)
    rows: list[dict[str, Any]] = frame.to_dict(orient="records")
    for row in rows:
        row["aspect_terms"] = decode_aspect_terms(row["aspect_terms"])
        row["apc_terms"] = decode_aspect_terms(row.get("apc_terms", row["aspect_terms"]))
    return rows


def load_training_splits(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load only prepared TRAIN and VAL paths; TEST is accessed by the eval CLI only."""
    return _rows(config["data"]["train_path"]), _rows(config["data"]["val_path"])


def _tokenize_examples(
    examples: list[dict[str, Any]], tokenizer: Any, max_length: int
) -> list[dict[str, Any]]:
    """Tokenize paired sentences and aspects without padding for dynamic batches."""
    result = []
    for example in examples:
        sentence, aspect = build_sentence_pair(example["sentence"], example["aspect_term"])
        encoded = tokenizer(sentence, aspect, truncation=True, max_length=max_length)
        result.append(
            {
                **example,
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
    return result


def _batch(examples: list[dict[str, Any]], tokenizer: Any, torch: Any) -> dict[str, Any]:
    """Dynamically pad APC pair batches and attach numeric labels."""
    inputs = [{key: row[key] for key in ("input_ids", "attention_mask")} for row in examples]
    padded: dict[str, Any] = tokenizer.pad(inputs, padding=True, return_tensors="pt")
    return padded


def _metric_bundle(
    examples: list[dict[str, Any]], y_pred: list[str], config: dict[str, Any]
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, class report, confusion matrix and CI by domain."""
    labels = _labels(config)
    truth = [str(row["label"]) for row in examples]

    def score(indices: list[int]) -> dict[str, Any]:
        return classification_metrics(
            [truth[i] for i in indices],
            [y_pred[i] for i in indices],
            labels=labels,
            resamples=int(config["training"]["bootstrap_resamples"]),
            seed=int(config["seed"]),
            confidence_level=float(config["training"]["confidence_level"]),
        )

    result: dict[str, Any] = {"combined": _json_metrics(score(list(range(len(examples)))))}
    for domain in sorted({str(row["domain"]) for row in examples}):
        indices = [i for i, row in enumerate(examples) if row["domain"] == domain]
        result[domain] = _json_metrics(score(indices))
    return result


def _json_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert confusion matrices to JSON-safe lists."""
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in metrics.items()
    }


def _predict(
    model: Any, examples: list[dict[str, Any]], tokenizer: Any, torch: Any, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Predict APC labels and confidence for each aspect example."""
    model.eval()
    device = next(model.parameters()).device
    labels = _labels(config)
    predictions: list[dict[str, Any]] = []
    pred_labels: list[str] = []
    batch_size = int(config["training"]["batch_size"])
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            group = examples[start : start + batch_size]
            batch = _batch(group, tokenizer, torch)
            inputs = {key: value.to(device) for key, value in batch.items()}
            probabilities = torch.softmax(model(**inputs).logits, dim=-1).cpu().numpy()
            for row, probability in zip(group, probabilities, strict=True):
                label_id = int(probability.argmax())
                label = labels[label_id]
                pred_labels.append(label)
                predictions.append(
                    {**row, "predicted_polarity": label, "confidence": float(probability[label_id])}
                )
    return predictions, _metric_bundle(examples, pred_labels, config)


def train(config: dict[str, Any], *, resume: bool = False) -> dict[str, Any]:
    """Train APC on TRAIN aspects, select on VAL macro-F1, and never open TEST."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    set_seed(int(config["seed"]))
    train_rows, val_rows = load_training_splits(config)
    include_conflict = bool(config["data"]["include_conflict"])
    labels = _labels(config)
    train_examples, dropped_train = build_apc_examples(
        train_rows, include_conflict=include_conflict, labels=labels
    )
    val_examples, dropped_val = build_apc_examples(
        val_rows, include_conflict=include_conflict, labels=labels
    )
    sample_size = config["training"].get("stratified_subsample_size")
    if sample_size is not None and int(sample_size) < len(train_examples):
        sample, _ = train_test_split(
            train_examples,
            train_size=int(sample_size),
            random_state=int(config["seed"]),
            stratify=[row["label"] for row in train_examples],
        )
        train_examples = list(sample)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best_model"
    tokenizer_source = best_dir if resume else config["model"]["name"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tokenizer_source, use_fast=True, local_files_only=resume
    )
    train_examples = _tokenize_examples(
        train_examples, tokenizer, int(config["model"]["max_length"])
    )
    val_examples = _tokenize_examples(val_examples, tokenizer, int(config["model"]["max_length"]))
    if not train_examples or not val_examples:
        raise ValueError("APC requires at least one labeled aspect in both TRAIN and VAL")
    lengths = np.asarray([len(row["input_ids"]) for row in train_examples], dtype=float)
    token_length_stats = {
        "p50": float(np.percentile(lengths, 50)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
    }
    class_weights = (
        compute_apc_class_weights([row["label"] for row in train_examples], labels)
        if config["model"]["class_weighted_loss"]
        else None
    )
    model = (
        transformers.AutoModelForSequenceClassification.from_pretrained(
            best_dir, local_files_only=True
        )
        if resume
        else transformers.AutoModelForSequenceClassification.from_pretrained(
            config["model"]["name"],
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={label: i for i, label in enumerate(labels)},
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
    steps = max(1, math.ceil(len(train_examples) / batch_size) * int(config["training"]["epochs"]))
    warmup = int(steps * float(config["training"]["warmup_ratio"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / max(1, warmup)
            if step < warmup
            else max(0.0, (steps - step) / max(1, steps - warmup))
        ),
    )
    use_fp16 = torch.cuda.is_available() and bool(config["training"]["fp16"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    weights = (
        torch.tensor([class_weights[label] for label in labels], device=device)
        if class_weights
        else None
    )
    checkpoint_dir = output_dir / "checkpoints"
    latest_pointer = checkpoint_dir / "latest_checkpoint.json"
    start_epoch, best_score, patience, history = 0, -1.0, 0, []
    if resume:
        checkpoint_path = (
            checkpoint_dir / json.loads(latest_pointer.read_text(encoding="utf-8"))["checkpoint"]
        )
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_score, patience, history = (
            int(state["epoch"]) + 1,
            float(state["best_score"]),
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
    started = time.perf_counter()
    with mlflow.start_run(run_name=config["mlflow"]["run_name"]) as run:
        mlflow.log_dict(config, "config.yaml")
        mlflow.log_params(
            {
                "class_weighted_loss": bool(class_weights),
                "conflict_terms_dropped_train": dropped_train,
                "conflict_terms_dropped_val": dropped_val,
            }
        )
        mlflow.set_tags({"phase": "2B", "git_sha": _git_sha(), "split_hash": _data_hash(config)})
        for epoch in range(start_epoch, int(config["training"]["epochs"])):
            model.train()
            order = np.random.default_rng(int(config["seed"]) + epoch).permutation(
                len(train_examples)
            )
            loss_sum = 0.0
            for offset in range(0, len(order), batch_size):
                group = [train_examples[int(i)] for i in order[offset : offset + batch_size]]
                batch = _batch(group, tokenizer, torch)
                label_ids = torch.tensor(
                    [labels.index(row["label"]) for row in group], device=device
                )
                inputs = {key: value.to(device) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", enabled=use_fp16):
                    logits = model(**inputs).logits
                    loss = torch.nn.functional.cross_entropy(logits, label_ids, weight=weights)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                loss_sum += float(loss.detach().cpu().item())
            _predictions, val_metrics = _predict(model, val_examples, tokenizer, torch, config)
            score = float(val_metrics["combined"]["macro_f1"])
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": loss_sum / max(1, math.ceil(len(train_examples) / batch_size)),
                    "metrics": val_metrics,
                }
            )
            mlflow.log_metric("val_macro_f1", score, step=epoch + 1)
            mlflow.log_metric("train_loss", history[-1]["train_loss"], step=epoch + 1)
            for domain, domain_metrics in val_metrics.items():
                if isinstance(domain_metrics, dict):
                    mlflow.log_metric(
                        f"val_{domain}_macro_f1",
                        float(domain_metrics["macro_f1"]),
                        step=epoch + 1,
                    )
            if score > best_score:
                best_score, patience = score, 0
                best_dir = output_dir / "best_model"
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                (output_dir / "metrics_val.json").write_text(
                    json.dumps(val_metrics, indent=2), encoding="utf-8"
                )
            else:
                patience += 1
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / f"epoch-{epoch + 1:04d}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_score": best_score,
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
                checkpoint_path,
            )
            latest_pointer.write_text(
                json.dumps({"checkpoint": checkpoint_path.name}), encoding="utf-8"
            )
            if patience >= int(config["training"]["early_stopping_patience"]):
                break
        gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else None
        summary = _run_summary(
            config,
            history,
            best_score,
            time.perf_counter() - started,
            class_weights,
            token_length_stats=token_length_stats,
            gpu_name=gpu_name,
        )
        summary.update(
            {
                "phase": "2B",
                "task": "APC",
                "mlflow_run_id": run.info.run_id,
                "conflict_terms_dropped_train": dropped_train,
                "conflict_terms_dropped_val": dropped_val,
            }
        )
        (output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        mlflow.log_artifact(str(output_dir / "run_summary.json"))
        mlflow.log_artifacts(str(output_dir / "best_model"), artifact_path="best_model")
    return summary


def _git_sha() -> str:
    """Return the local git revision if available."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _sha(path: str | Path) -> str:
    """Hash a local artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _data_hash(config: dict[str, Any]) -> str:
    """Hash prepared TRAIN and VAL inputs."""
    return hashlib.sha256(
        "".join(_sha(config["data"][f"{split}_path"]) for split in ("train", "val")).encode("ascii")
    ).hexdigest()


def _versions() -> dict[str, str]:
    """Report installed runtime versions."""
    metadata = importlib.import_module("importlib.metadata")
    return {
        name: str(metadata.version(name))
        for name in ("torch", "transformers", "seqeval", "numpy", "pandas")
    }


def _run_summary(
    config: dict[str, Any],
    history: list[dict[str, Any]],
    score: float,
    duration: float,
    weights: dict[str, float] | None,
    *,
    token_length_stats: dict[str, float],
    gpu_name: str | None,
) -> dict[str, Any]:
    """Build shared run metadata for the MLflow importer."""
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
        "class_weights": weights,
        "best_epoch": max(
            (
                int(row["epoch"])
                for row in history
                if float(row["metrics"]["combined"]["macro_f1"]) == score
            ),
            default=0,
        ),
        "best_val_macro_f1": float(score),
        "output_dir": str(config["output_dir"]),
        "mlflow_run_id": None,
        "phase": "2B",
    }


def _evaluate_test(config: dict[str, Any]) -> dict[str, Any]:
    """Read SemEval GOLD test annotations only when explicitly requested."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    rows = _rows(config["data"]["test_path"])
    examples, conflicts_dropped = build_apc_examples(
        rows, include_conflict=bool(config["data"]["include_conflict"]), labels=_labels(config)
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config["output_dir"] + "/best_model", local_files_only=True
    )
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        config["output_dir"] + "/best_model", local_files_only=True
    )
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    examples = _tokenize_examples(examples, tokenizer, int(config["model"]["max_length"]))
    predictions, metrics = _predict(model, examples, tokenizer, torch, config)
    for split_name, split_rows in (
        ("combined", examples),
        *[
            (domain, [row for row in examples if row["domain"] == domain])
            for domain in sorted({row["domain"] for row in examples})
        ],
    ):
        labels = _labels(config)
        truth = [row["label"] for row in split_rows]
        predicted = [
            row["predicted_polarity"]
            for row in predictions
            if split_name == "combined" or row["domain"] == split_name
        ]
        matrix = classification_metrics(
            truth,
            predicted,
            labels=labels,
            resamples=int(config["training"]["bootstrap_resamples"]),
            seed=int(config["seed"]),
            confidence_level=float(config["training"]["confidence_level"]),
        )
        metrics[split_name] = _json_metrics(matrix)
    metrics["conflict_terms_dropped"] = conflicts_dropped
    out = Path(config["output_dir"])
    (out / "metrics_test.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_parquet_atomic(pd.DataFrame(predictions), out / "predictions_test.parquet", index=False)
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"{config['mlflow']['run_name']}-test"):
        mlflow.log_metrics(
            {
                f"{key}_{metric}": float(value)
                for key, item in metrics.items()
                if isinstance(item, dict)
                for metric, value in item.items()
                if isinstance(value, (int, float))
            }
        )
        mlflow.log_artifact(str(out / "metrics_test.json"))
        mlflow.log_artifact(str(out / "predictions_test.parquet"))
        mlflow.set_tags(
            {
                "phase": "2B",
                "evaluation": "test",
                "split_hash": _data_hash(config),
                "git_sha": _git_sha(),
            }
        )
    return metrics


def main() -> None:
    """Train APC or run explicit official test evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/absa_apc.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from cfip.models.transformer import apply_overrides

    config = apply_overrides(load_yaml(args.config), args.override)
    _evaluate_test(config) if args.eval_test else train(config, resume=args.resume)


if __name__ == "__main__":
    main()
