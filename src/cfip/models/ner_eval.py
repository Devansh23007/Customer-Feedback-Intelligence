"""Train and evaluate NER variants against the current spaCy DocBins."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import random
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cfip.models.absa_ate import _pad_batch, align_aspects_to_bio
from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import atomic_write, write_csv_atomic, write_parquet_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
ENTITY_LABELS = ("PRODUCT", "BRAND", "FEATURE")
BIO_LABELS = ("O", *(tag for label in ENTITY_LABELS for tag in (f"B-{label}", f"I-{label}")))
BIO_TO_ID = {tag: index for index, tag in enumerate(BIO_LABELS)}
ID_TO_BIO = {index: tag for tag, index in BIO_TO_ID.items()}


def _load_docbin(path: str | Path) -> list[dict[str, Any]]:
    """Load current review documents and gold entities from a configured DocBin."""
    spacy = importlib.import_module("spacy")
    doc_bin = spacy.tokens.DocBin().from_disk(path)
    vocab = spacy.blank("en").vocab
    rows = []
    for doc in doc_bin.get_docs(vocab):
        review_id = str(doc.user_data.get("review_id", ""))
        if not review_id:
            raise ValueError(f"NER DocBin document has no review_id: {path}")
        rows.append(
            {
                "review_id": review_id,
                "text": doc.text,
                "entities": [(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents],
            }
        )
    return rows


def _validate_partitions(train: list[dict[str, Any]], dev: list[dict[str, Any]]) -> None:
    """Check training and development review IDs are disjoint."""
    train_ids = {str(row["review_id"]) for row in train}
    dev_ids = {str(row["review_id"]) for row in dev}
    if train_ids & dev_ids:
        raise ValueError("NER train and dev DocBins contain overlapping review_id values")


def _counts(tp: int, predicted: int, support: int) -> dict[str, int | float]:
    """Compute entity precision, recall, and F1 with support counts."""
    precision = tp / predicted if predicted else 0.0
    recall = tp / support if support else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": tp,
        "predicted": predicted,
        "support": support,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _overlap_pairs(
    gold: list[tuple[int, int, str]],
    predicted: list[tuple[int, int, str]],
    minimum_iou: float,
) -> list[tuple[int, int]]:
    """Greedily match same-label spans one-to-one by descending IoU."""
    candidates = []
    for gold_index, truth in enumerate(gold):
        for predicted_index, guess in enumerate(predicted):
            if truth[2] != guess[2]:
                continue
            intersection = max(0, min(truth[1], guess[1]) - max(truth[0], guess[0]))
            union = max(truth[1], guess[1]) - min(truth[0], guess[0])
            iou = intersection / union if union else 0.0
            if iou >= minimum_iou:
                candidates.append((iou, gold_index, predicted_index))
    candidates.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
    used_gold: set[int] = set()
    used_predicted: set[int] = set()
    pairs = []
    for _iou, gold_index, predicted_index in candidates:
        if gold_index not in used_gold and predicted_index not in used_predicted:
            used_gold.add(gold_index)
            used_predicted.add(predicted_index)
            pairs.append((gold_index, predicted_index))
    return pairs


def evaluate_entities(
    gold_rows: list[dict[str, Any]],
    predicted_rows: list[dict[str, Any]],
    *,
    bootstrap_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
    minimum_iou: float = 0.5,
) -> dict[str, Any]:
    """Evaluate exact and relaxed entity metrics with review-level bootstrap CI."""
    gold_by_id = {str(row["review_id"]): row for row in gold_rows}
    predicted_by_id = {str(row["review_id"]): row for row in predicted_rows}
    if gold_by_id.keys() != predicted_by_id.keys():
        raise ValueError("Prediction and gold review_id sets differ")
    ordered_ids = sorted(gold_by_id)

    def score(indices: list[str]) -> dict[str, Any]:
        supports: Counter[str] = Counter()
        predictions: Counter[str] = Counter()
        true_positives: Counter[str] = Counter()
        relaxed_tp = 0
        gold_total = predicted_total = 0
        for review_id in indices:
            gold = list(gold_by_id[review_id]["entities"])
            predicted = list(predicted_by_id[review_id]["entities"])
            gold_total += len(gold)
            predicted_total += len(predicted)
            gold_set, predicted_set = set(gold), set(predicted)
            for label in ENTITY_LABELS:
                supports[label] += sum(entity[2] == label for entity in gold)
                predictions[label] += sum(entity[2] == label for entity in predicted)
                true_positives[label] += sum(
                    entity in predicted_set for entity in gold_set if entity[2] == label
                )
            relaxed_tp += len(_overlap_pairs(gold, predicted, minimum_iou))
        per_label = {
            label: _counts(true_positives[label], predictions[label], supports[label])
            for label in ENTITY_LABELS
        }
        micro = _counts(sum(true_positives.values()), predicted_total, gold_total)
        macro_f1 = sum(float(per_label[label]["f1"]) for label in ENTITY_LABELS) / len(
            ENTITY_LABELS
        )
        return {
            "per_label": per_label,
            "micro": micro,
            "macro_f1": macro_f1,
            "relaxed_overlap": {
                "minimum_iou": minimum_iou,
                **_counts(relaxed_tp, predicted_total, gold_total),
            },
        }

    metrics = score(ordered_ids)
    if ordered_ids and bootstrap_resamples > 0:
        rng = np.random.default_rng(seed)
        samples: dict[str, list[float]] = {
            "micro": [],
            "macro": [],
            "relaxed": [],
            **{label: [] for label in ENTITY_LABELS},
        }
        for _ in range(bootstrap_resamples):
            sample = rng.choice(ordered_ids, size=len(ordered_ids), replace=True).tolist()
            sample_metrics = score(sample)
            samples["micro"].append(float(sample_metrics["micro"]["f1"]))
            samples["macro"].append(float(sample_metrics["macro_f1"]))
            samples["relaxed"].append(float(sample_metrics["relaxed_overlap"]["f1"]))
            for label in ENTITY_LABELS:
                samples[label].append(float(sample_metrics["per_label"][label]["f1"]))
        alpha = (1.0 - confidence_level) / 2.0

        def interval(values: list[float]) -> list[float]:
            return [
                float(np.quantile(values, alpha)),
                float(np.quantile(values, 1.0 - alpha)),
            ]

        metrics["micro"]["bootstrap_ci"] = interval(samples["micro"])
        metrics["macro_f1_bootstrap_ci"] = interval(samples["macro"])
        metrics["relaxed_overlap"]["f1_bootstrap_ci"] = interval(samples["relaxed"])
        for label in ENTITY_LABELS:
            metrics["per_label"][label]["f1_bootstrap_ci"] = interval(samples[label])
        metrics["micro"]["bootstrap_resamples"] = bootstrap_resamples
        metrics["micro"]["bootstrap_unit"] = "review"
    return metrics


def _prediction_frame(
    gold_rows: list[dict[str, Any]], predicted_rows: list[dict[str, Any]]
) -> pd.DataFrame:
    """Create a prediction artifact with review text and serialized spans."""
    gold_by_id = {str(row["review_id"]): row for row in gold_rows}
    predicted_by_id = {str(row["review_id"]): row for row in predicted_rows}
    return pd.DataFrame(
        [
            {
                "review_id": review_id,
                "text": gold_by_id[review_id]["text"],
                "gold_entities": json.dumps(gold_by_id[review_id]["entities"]),
                "predicted_entities": json.dumps(predicted_by_id[review_id]["entities"]),
            }
            for review_id in sorted(gold_by_id)
        ]
    )


def error_analysis(
    gold_rows: list[dict[str, Any]],
    predicted_rows: list[dict[str, Any]],
    *,
    context_chars: int = 40,
) -> pd.DataFrame:
    """List false positives, false negatives, boundary errors, and label confusions."""
    predictions = {str(row["review_id"]): row for row in predicted_rows}
    errors: list[dict[str, Any]] = []
    for gold_row in gold_rows:
        review_id, text = str(gold_row["review_id"]), str(gold_row["text"])
        gold = list(gold_row["entities"])
        predicted = list(predictions[review_id]["entities"])
        exact_gold = {entity: index for index, entity in enumerate(gold)}
        exact_pred = {entity: index for index, entity in enumerate(predicted)}
        matched_gold = {exact_gold[entity] for entity in exact_gold.keys() & exact_pred.keys()}
        matched_pred = {exact_pred[entity] for entity in exact_gold.keys() & exact_pred.keys()}
        candidates = []
        for gold_index, truth in enumerate(gold):
            if gold_index in matched_gold:
                continue
            for pred_index, guess in enumerate(predicted):
                if pred_index in matched_pred:
                    continue
                intersection = max(0, min(truth[1], guess[1]) - max(truth[0], guess[0]))
                union = max(truth[1], guess[1]) - min(truth[0], guess[0])
                if intersection:
                    candidates.append((intersection / union, gold_index, pred_index))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        used_gold: set[int] = set()
        used_pred: set[int] = set()
        for _iou, gold_index, pred_index in candidates:
            if gold_index in used_gold or pred_index in used_pred:
                continue
            used_gold.add(gold_index)
            used_pred.add(pred_index)
            truth, guess = gold[gold_index], predicted[pred_index]
            kind = "label_confusion" if truth[2] != guess[2] else "boundary_error"
            start, end = min(truth[0], guess[0]), max(truth[1], guess[1])
            errors.append(
                _error_row(review_id, text, truth, guess, kind, start, end, context_chars)
            )
        for index, truth in enumerate(gold):
            if index not in matched_gold and index not in used_gold:
                errors.append(
                    _error_row(
                        review_id,
                        text,
                        truth,
                        None,
                        "false_negative",
                        truth[0],
                        truth[1],
                        context_chars,
                    )
                )
        for index, guess in enumerate(predicted):
            if index not in matched_pred and index not in used_pred:
                errors.append(
                    _error_row(
                        review_id,
                        text,
                        None,
                        guess,
                        "false_positive",
                        guess[0],
                        guess[1],
                        context_chars,
                    )
                )
    return pd.DataFrame(
        errors,
        columns=[
            "review_id",
            "error_type",
            "gold_text",
            "gold_label",
            "predicted_text",
            "predicted_label",
            "context",
        ],
    )


def _error_row(
    review_id: str,
    text: str,
    gold: tuple[int, int, str] | None,
    predicted: tuple[int, int, str] | None,
    kind: str,
    start: int,
    end: int,
    context_chars: int,
) -> dict[str, str]:
    """Build one contextual error-analysis row."""
    left = max(0, start - context_chars // 2)
    right = min(len(text), end + context_chars // 2)
    return {
        "review_id": review_id,
        "error_type": kind,
        "gold_text": text[gold[0] : gold[1]] if gold else "",
        "gold_label": gold[2] if gold else "",
        "predicted_text": text[predicted[0] : predicted[1]] if predicted else "",
        "predicted_label": predicted[2] if predicted else "",
        "context": text[left:right],
    }


def _atomic_json(path: str | Path, payload: Any) -> None:
    """Write JSON atomically."""
    data = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    def write_payload(temporary: Path) -> None:
        temporary.write_text(data, encoding="utf-8")

    atomic_write(path, write_payload)


def _sha256(path: str | Path) -> str:
    """Hash one configured input file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _versions() -> dict[str, str]:
    """Collect relevant installed library versions."""
    metadata = importlib.import_module("importlib.metadata")
    names = ("spacy", "torch", "transformers", "numpy", "pandas", "mlflow")
    result = {}
    for name in names:
        try:
            result[name] = str(metadata.version(name))
        except metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def _atomic_model_dir(target: Path, writer: Any) -> None:
    """Write a model into a sibling staging directory and replace atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    backup = target.with_name(f".{target.name}.old")
    try:
        writer(staging)
        if backup.exists():
            shutil.rmtree(backup)
        if target.exists():
            target.replace(backup)
        staging.replace(target)
        if backup.exists():
            shutil.rmtree(backup)
    except Exception:
        if not target.exists() and backup.exists():
            backup.replace(target)
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _docs_to_examples(
    rows: list[dict[str, Any]], tokenizer: Any, max_length: int
) -> list[dict[str, Any]]:
    """Convert character spans to class-specific BIO labels via ATE alignment."""
    examples = []
    for row in rows:
        entity_terms = [
            {
                "term": row["text"][start:end],
                "start": start,
                "end": end,
                "polarity": "pos",
            }
            for start, end, _label in row["entities"]
        ]
        aligned = align_aspects_to_bio(tokenizer, row["text"], entity_terms, max_length=max_length)
        labels = [-100] * len(aligned["input_ids"])
        for index in aligned["first_token_indices"]:
            labels[index] = BIO_TO_ID["O"]
        words = aligned["word_spans"]
        for start, end, label in row["entities"]:
            matched = [
                word_index
                for word_index, (word_start, word_end) in enumerate(words)
                if word_start < end and word_end > start
            ]
            for position, word_index in enumerate(matched):
                tag = f"{'B' if position == 0 else 'I'}-{label}"
                labels[aligned["first_token_indices"][word_index]] = BIO_TO_ID[tag]
        examples.append({**aligned, "labels": labels, **row})
    return examples


def _decode_tags(tags: list[int], word_spans: list[tuple[int, int]]) -> list[tuple[int, int, str]]:
    """Decode class-specific BIO word tags into source character spans."""
    entities = []
    active_start: int | None = None
    active_end = 0
    active_label = ""
    for tag_id, (start, end) in zip(tags, word_spans, strict=True):
        tag = ID_TO_BIO.get(int(tag_id), "O")
        prefix, _, label = tag.partition("-")
        if prefix == "B" or (prefix == "I" and active_label != label):
            if active_start is not None:
                entities.append((active_start, active_end, active_label))
            active_start, active_end, active_label = start, end, label
        elif prefix == "I" and active_start is not None:
            active_end = end
        elif active_start is not None:
            entities.append((active_start, active_end, active_label))
            active_start, active_end, active_label = None, 0, ""
    if active_start is not None:
        entities.append((active_start, active_end, active_label))
    return entities


def _select_device(torch: Any) -> Any:
    """Select CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _configure_hf_offline(config: dict[str, Any]) -> bool:
    """Enable HF_HUB_OFFLINE before importing transformers when model.offline is true."""
    offline = bool(config.get("model", {}).get("offline", True))
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return offline


def _torch_predict(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    torch: Any,
    batch_size: int,
    max_length: int | None = None,
) -> list[dict[str, Any]]:
    """Predict entities with a token classifier using ATE batch padding."""
    if rows and "input_ids" in rows[0]:
        examples = rows
    else:
        examples = _docs_to_examples(
            rows,
            tokenizer,
            max_length or int(model.config.max_position_embeddings),
        )
    device = next(model.parameters()).device
    predictions = []
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(examples), batch_size):
            batch_rows = examples[offset : offset + batch_size]
            batch = _pad_batch(batch_rows, tokenizer, torch)
            inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            logits = model(**inputs).logits.argmax(dim=-1).cpu().tolist()
            for row, tag_ids in zip(batch_rows, logits, strict=True):
                selected = [tag_ids[index] for index in row["first_token_indices"]]
                predictions.append(
                    {
                        "review_id": row["review_id"],
                        "text": row["text"],
                        "entities": _decode_tags(selected, row["word_spans"]),
                    }
                )
    return predictions


def _docbin_path(config: dict[str, Any], split: str) -> str:
    """Resolve configured split DocBin path."""
    return str(config["data"]["docbin_paths"][split])


def _weak_predictions(rows: list[dict[str, Any]], import_path: str | Path) -> list[dict[str, Any]]:
    """Read weak import suggestions matched only by data.review_id."""
    with Path(import_path).open(encoding="utf-8") as stream:
        tasks = json.load(stream)
    by_review_id = {
        str(task.get("data", {}).get("review_id")): task
        for task in tasks
        if isinstance(task, dict) and isinstance(task.get("data"), dict)
    }
    predictions = []
    for row in rows:
        task = by_review_id.get(str(row["review_id"]), {})
        entities = []
        for suggestion in task.get("predictions", []):
            if not isinstance(suggestion, dict):
                continue
            for result in suggestion.get("result", []):
                value = result.get("value", {}) if isinstance(result, dict) else {}
                labels = value.get("labels", [])
                if (
                    len(labels) == 1
                    and labels[0] in ENTITY_LABELS
                    and 0
                    <= int(value.get("start", -1))
                    < int(value.get("end", -1))
                    <= len(row["text"])
                ):
                    entities.append((int(value["start"]), int(value["end"]), str(labels[0])))
        predictions.append({**row, "entities": entities})
    return predictions


def _mlflow_run(config: dict[str, Any]) -> Any:
    """Create a phase-tagged MLflow run for one model seed."""
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    return mlflow


def _train_spacy_seed(
    config: dict[str, Any],
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    seed: int,
) -> tuple[Path, dict[str, Any], float]:
    """Train a spaCy NER pipeline and select the epoch by dev micro F1."""
    spacy = importlib.import_module("spacy")
    Example = importlib.import_module("spacy.training").Example
    set_seed(seed)
    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")
    for label in ENTITY_LABELS:
        ner.add_label(label)
    train_examples = [
        Example.from_dict(
            nlp.make_doc(row["text"]),
            {"entities": [(start, end, label) for start, end, label in row["entities"]]},
        )
        for row in train_rows
    ]
    optimizer = nlp.initialize(get_examples=lambda: iter(train_examples))
    output_dir = Path(config["output_dir"])
    model_dir = output_dir / f"seed_{seed}" / "best_model"
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    best_f1, best_metrics, best_epoch, wait = -1.0, {}, 0, 0
    best_bytes: bytes | None = None
    mean_train_loss_by_epoch: list[float] = []
    started = time.perf_counter()
    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        order = list(range(len(train_examples)))
        random.Random(seed + epoch).shuffle(order)
        epoch_loss = 0.0
        epoch_examples = 0
        for start in range(0, len(order), int(config["training"]["batch_size"])):
            batch = [
                train_examples[index]
                for index in order[start : start + int(config["training"]["batch_size"])]
            ]
            losses: dict[str, float] = {}
            nlp.update(
                batch,
                sgd=optimizer,
                drop=float(config["training"]["dropout"]),
                losses=losses,
            )
            epoch_loss += float(losses.get("ner", 0.0))
            epoch_examples += len(batch)
        mean_train_loss_by_epoch.append(epoch_loss / max(epoch_examples, 1))
        predicted = [
            {
                **row,
                "entities": [
                    (ent.start_char, ent.end_char, ent.label_) for ent in nlp(row["text"]).ents
                ],
            }
            for row in dev_rows
        ]
        metrics = evaluate_entities(
            dev_rows,
            predicted,
            bootstrap_resamples=0,
            seed=seed,
            minimum_iou=float(config["evaluation"]["minimum_iou"]),
        )
        score = float(metrics["micro"]["f1"])
        if score > best_f1:
            best_f1, best_metrics, best_epoch, wait = score, metrics, epoch, 0
            best_bytes = nlp.to_bytes()
        else:
            wait += 1
        if wait >= int(config["training"]["early_stopping_patience"]):
            break
    if best_bytes is None:
        raise RuntimeError(f"spaCy NER training produced no checkpoint for seed {seed}")
    nlp.from_bytes(best_bytes)
    _atomic_model_dir(model_dir, lambda staging: nlp.to_disk(staging))
    return (
        model_dir,
        {
            "best_epoch": best_epoch,
            "dev": best_metrics,
            "mean_train_loss_by_epoch": mean_train_loss_by_epoch,
        },
        time.perf_counter() - started,
    )


def _train_transformer_seed(
    config: dict[str, Any],
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    seed: int,
) -> tuple[Path, dict[str, Any], float]:
    """Fine-tune an offline cached transformer token classifier on one seed."""
    offline = _configure_hf_offline(config)
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    model_name = str(config["model"]["name"])
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name, use_fast=True, local_files_only=offline
        )
    except OSError as exc:
        raise OSError(
            f"Model '{model_name}' is not in the local cache; "
            f"run once with model.offline: false ({exc})"
        ) from exc
    if not tokenizer.is_fast:
        raise ValueError("NER transformer requires a fast tokenizer")
    training = config["training"]
    max_length = int(config["model"]["max_length"])
    train_examples = _docs_to_examples(train_rows, tokenizer, max_length)
    dev_examples = _docs_to_examples(dev_rows, tokenizer, max_length)
    device = _select_device(torch)
    try:
        model = transformers.AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=len(BIO_LABELS),
            id2label=ID_TO_BIO,
            label2id=BIO_TO_ID,
            local_files_only=offline,
        )
    except OSError as exc:
        raise OSError(
            f"Model '{model_name}' is not in the local cache; "
            f"run once with model.offline: false ({exc})"
        ) from exc
    model.to(device)
    batch_size = int(training["batch_size"])
    accumulation = int(training["gradient_accumulation_steps"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]))
    fp16 = device.type == "cuda" and bool(training["fp16"])
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    output_dir = Path(config["output_dir"])
    model_dir = output_dir / f"seed_{seed}" / "best_model"
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    best_f1, best_metrics, best_epoch, wait = -1.0, {}, 0, 0
    best_state: dict[str, Any] | None = None
    mean_train_loss_by_epoch: list[float] = []
    train_time_by_epoch: list[float] = []
    dev_time_by_epoch: list[float] = []
    started = time.perf_counter()
    total_epochs = int(training["epochs"])
    for epoch in range(1, total_epochs + 1):
        train_started = time.perf_counter()
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(train_examples))
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        epoch_examples = 0
        for batch_index, offset in enumerate(range(0, len(order), batch_size), start=1):
            batch_rows = [
                train_examples[int(index)] for index in order[offset : offset + batch_size]
            ]
            batch = _pad_batch(batch_rows, tokenizer, torch)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.amp.autocast(device_type=device.type, enabled=fp16):
                raw_loss = model(**batch).loss
                loss = raw_loss / accumulation
            batch_count = len(batch_rows)
            epoch_loss += float(raw_loss.detach().float().cpu()) * batch_count
            epoch_examples += batch_count
            scaler.scale(loss).backward()
            if batch_index % accumulation == 0 or offset + batch_size >= len(order):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        train_seconds = time.perf_counter() - train_started
        mean_loss = epoch_loss / max(epoch_examples, 1)
        mean_train_loss_by_epoch.append(mean_loss)
        train_time_by_epoch.append(train_seconds)
        dev_started = time.perf_counter()
        val_predictions = _torch_predict(
            model,
            tokenizer,
            dev_examples,
            torch=torch,
            batch_size=batch_size,
            max_length=max_length,
        )
        dev_metrics = evaluate_entities(
            dev_rows,
            val_predictions,
            bootstrap_resamples=0,
            seed=seed,
            minimum_iou=float(config["evaluation"]["minimum_iou"]),
        )
        dev_seconds = time.perf_counter() - dev_started
        dev_time_by_epoch.append(dev_seconds)
        score = float(dev_metrics["micro"]["f1"])
        LOGGER.info(
            "seed=%d epoch=%d/%d train_loss=%.4f dev_micro_f1=%.4f "
            "train_s=%.2f dev_s=%.2f total_s=%.2f",
            seed,
            epoch,
            total_epochs,
            mean_loss,
            score,
            train_seconds,
            dev_seconds,
            train_seconds + dev_seconds,
        )
        if score > best_f1:
            best_f1, best_metrics, best_epoch, wait = score, dev_metrics, epoch, 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        else:
            wait += 1
        if wait >= int(training["early_stopping_patience"]):
            break
    if best_state is None:
        raise RuntimeError(f"Transformer NER training produced no checkpoint for seed {seed}")
    model.load_state_dict(best_state)

    def save_model(staging: Path) -> None:
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)

    _atomic_model_dir(model_dir, save_model)
    return (
        model_dir,
        {
            "device_used": device.type,
            "best_epoch": best_epoch,
            "dev": best_metrics,
            "mean_train_loss_by_epoch": mean_train_loss_by_epoch,
            "train_time_by_epoch": train_time_by_epoch,
            "dev_time_by_epoch": dev_time_by_epoch,
        },
        time.perf_counter() - started,
    )


def _evaluate_saved_model(
    variant: str,
    model_dir: Path,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run saved spaCy or transformer model over a split."""
    if variant == "spacy":
        nlp = importlib.import_module("spacy").load(model_dir)
        return [
            {
                **row,
                "entities": [
                    (ent.start_char, ent.end_char, ent.label_) for ent in nlp(row["text"]).ents
                ],
            }
            for row in rows
        ]
    offline = _configure_hf_offline(config)
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_dir, use_fast=True, local_files_only=offline
        )
        model = transformers.AutoModelForTokenClassification.from_pretrained(
            model_dir, local_files_only=offline
        )
    except OSError as exc:
        raise OSError(
            f"Model '{model_dir}' is not in the local cache; "
            f"run once with model.offline: false ({exc})"
        ) from exc
    model.to(_select_device(torch))
    return _torch_predict(
        model,
        tokenizer,
        rows,
        torch=torch,
        batch_size=int(config["training"]["batch_size"]),
        max_length=int(config["model"]["max_length"]),
    )


def _mean_std(values: list[float]) -> dict[str, float | int]:
    """Return arithmetic mean and population standard deviation."""
    return {
        "mean": float(np.mean(values)) if values else 0.0,
        "std": float(np.std(values)) if values else 0.0,
        "seed_count": len(values),
    }


def _run_rules(config: dict[str, Any], *, eval_test: bool) -> None:
    """Evaluate unreviewed weak suggestions only when explicitly authorized."""
    if not eval_test:
        LOGGER.info("Rules baseline requires --eval-test because it is scored on NER test.")
        return
    started = time.perf_counter()
    test_rows = _load_docbin(_docbin_path(config, "test"))
    predicted = _weak_predictions(test_rows, config["data"]["weak_import_path"])
    seed = int(config["seed"])
    metrics = evaluate_entities(
        test_rows,
        predicted,
        bootstrap_resamples=int(config["evaluation"]["bootstrap_resamples"]),
        seed=seed,
        confidence_level=float(config["evaluation"]["confidence_level"]),
        minimum_iou=float(config["evaluation"]["minimum_iou"]),
    )
    metrics["note"] = (
        "BRAND gold labels are mostly unchanged weak suggestions, so the rules-only BRAND "
        "baseline is optimistic."
    )
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    _atomic_json(output / "metrics_test.json", metrics)
    write_parquet_atomic(
        _prediction_frame(test_rows, predicted), output / "predictions_test.parquet"
    )
    write_csv_atomic(
        error_analysis(test_rows, predicted), output / "error_analysis_test.csv", index=False
    )
    run_summary: dict[str, Any] = {
        "variant": "rules",
        "config": config,
        "seeds": [seed],
        "best_seed_on_dev": None,
        "data_file_hashes": {"test": _sha256(_docbin_path(config, "test"))},
        "library_versions": _versions(),
        "gpu_name": _gpu_name(),
        "train_time_seconds": 0.0,
        "evaluation_time_seconds": time.perf_counter() - started,
    }
    _atomic_json(output / "run_summary.json", run_summary)
    _log_run(config, "rules", seed, metrics, output, training_seconds=0.0)
    LOGGER.info("%s", json.dumps(metrics, sort_keys=True))


def _log_run(
    config: dict[str, Any],
    variant: str,
    seed: int,
    metrics: dict[str, Any],
    output: Path,
    *,
    training_seconds: float,
    model_dir: Path | None = None,
    include_test_artifacts: bool = False,
) -> None:
    """Log one NER result to the configured SQLite MLflow experiment."""
    mlflow = _mlflow_run(config)
    with mlflow.start_run(run_name=f"{config['mlflow']['run_name']}-{variant}-{seed}"):
        mlflow.log_dict(config, "config.json")
        mlflow.set_tags({"phase": "3B", "variant": variant, "seed": str(seed)})
        mlflow.log_metric("train_time_seconds", training_seconds)
        flat_metrics = {}
        if "micro" in metrics:
            flat_metrics["micro_f1"] = float(metrics["micro"]["f1"])
            flat_metrics["macro_f1"] = float(metrics["macro_f1"])
        elif "mean_std" in metrics:
            flat_metrics["micro_f1_mean"] = float(metrics["mean_std"]["micro"]["f1"]["mean"])
            flat_metrics["micro_f1_std"] = float(metrics["mean_std"]["micro"]["f1"]["std"])
        for key, value in flat_metrics.items():
            mlflow.log_metric(key, value)
        for name in ("metrics_val.json", "metrics_test.json", "run_summary.json"):
            if name == "metrics_test.json" and not include_test_artifacts:
                continue
            artifact = output / name
            if artifact.exists():
                mlflow.log_artifact(str(artifact))
        if model_dir is not None and model_dir.is_dir():
            mlflow.log_artifacts(str(model_dir), artifact_path="best_model")


def run(config: dict[str, Any], *, eval_test: bool, variant: str) -> dict[str, Any]:
    """Train configured seeds, select on dev, and optionally evaluate test once."""
    if variant == "rules":
        _run_rules(config, eval_test=eval_test)
        return {"status": "evaluated" if eval_test else "requires --eval-test"}
    train_rows = _load_docbin(_docbin_path(config, "train"))
    dev_rows = _load_docbin(_docbin_path(config, "dev"))
    _validate_partitions(train_rows, dev_rows)
    sample_size = config["training"].get("smoke_review_count")
    if sample_size is not None:
        train_rows = random.Random(int(config["seed"])).sample(
            train_rows, min(int(sample_size), len(train_rows))
        )
    seeds = [int(seed) for seed in config["seeds"]]
    results: dict[int, dict[str, Any]] = {}
    directories: dict[int, Path] = {}
    total_started = time.perf_counter()
    for seed in seeds:
        set_seed(seed)
        try:
            if variant == "spacy":
                model_dir, result, seconds = _train_spacy_seed(config, train_rows, dev_rows, seed)
            else:
                model_dir, result, seconds = _train_transformer_seed(
                    config, train_rows, dev_rows, seed
                )
        except (OSError, ImportError) as exc:
            if variant == "transformer":
                LOGGER.warning("Skipping transformer variant: local model unavailable (%s)", exc)
                skipped_summary = {
                    "variant": variant,
                    "status": "skipped",
                    "reason": str(exc),
                    "config": config,
                    "seeds": seeds,
                    "data_file_hashes": {
                        split: _sha256(_docbin_path(config, split)) for split in ("train", "dev")
                    },
                    "library_versions": _versions(),
                    "gpu_name": _gpu_name(),
                    "train_time_seconds": 0.0,
                }
                _atomic_json(Path(config["output_dir"]) / "run_summary.json", skipped_summary)
                return {"status": "skipped", "reason": str(exc)}
            raise
        result["train_time_seconds"] = seconds
        results[seed] = result
        directories[seed] = model_dir
    for seed in seeds:
        dev_predictions = _evaluate_saved_model(variant, directories[seed], dev_rows, config)
        results[seed]["dev"] = evaluate_entities(
            dev_rows,
            dev_predictions,
            bootstrap_resamples=int(config["evaluation"]["bootstrap_resamples"]),
            seed=seed,
            confidence_level=float(config["evaluation"]["confidence_level"]),
            minimum_iou=float(config["evaluation"]["minimum_iou"]),
        )
    best_seed = max(seeds, key=lambda seed: float(results[seed]["dev"]["micro"]["f1"]))
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    dev_metrics = {
        "variant": variant,
        "seed_results": {str(seed): results[seed]["dev"] for seed in seeds},
        "mean_std": _aggregate_metrics([results[seed]["dev"] for seed in seeds]),
        "best_seed_on_dev": best_seed,
    }
    _atomic_json(output / "metrics_val.json", dev_metrics)
    best_dev_predictions = _evaluate_saved_model(variant, directories[best_seed], dev_rows, config)
    write_parquet_atomic(
        _prediction_frame(dev_rows, best_dev_predictions), output / "predictions_val.parquet"
    )
    write_csv_atomic(
        error_analysis(dev_rows, best_dev_predictions),
        output / "error_analysis_val.csv",
        index=False,
    )
    for seed in seeds:
        _log_run(
            config,
            variant,
            seed,
            results[seed]["dev"],
            output,
            training_seconds=float(results[seed]["train_time_seconds"]),
            model_dir=directories[seed],
        )
    data_file_hashes = {split: _sha256(_docbin_path(config, split)) for split in ("train", "dev")}
    run_summary = {
        "variant": variant,
        "config": config,
        "seeds": seeds,
        "best_seed_on_dev": best_seed,
        "data_file_hashes": data_file_hashes,
        "library_versions": _versions(),
        "gpu_name": _gpu_name(),
        "train_time_seconds": time.perf_counter() - total_started,
        "seed_results": results,
    }
    _atomic_json(output / "run_summary.json", run_summary)
    if eval_test:
        test_path = _docbin_path(config, "test")
        test_rows = _load_docbin(test_path)
        test_seed_metrics = []
        best_predictions = []
        for seed in seeds:
            predictions = _evaluate_saved_model(variant, directories[seed], test_rows, config)
            metrics = evaluate_entities(
                test_rows,
                predictions,
                bootstrap_resamples=int(config["evaluation"]["bootstrap_resamples"]),
                seed=seed,
                confidence_level=float(config["evaluation"]["confidence_level"]),
                minimum_iou=float(config["evaluation"]["minimum_iou"]),
            )
            test_seed_metrics.append(metrics)
            write_parquet_atomic(
                _prediction_frame(test_rows, predictions),
                output / f"predictions_test_seed_{seed}.parquet",
            )
            if seed == best_seed:
                best_predictions = predictions
        test_summary = {
            "variant": variant,
            "seed_results": {
                str(seed): metric for seed, metric in zip(seeds, test_seed_metrics, strict=True)
            },
            "mean_std": _aggregate_metrics(test_seed_metrics),
            "best_seed_on_dev": best_seed,
            "data_file_hash": _sha256(test_path),
        }
        _atomic_json(output / "metrics_test.json", test_summary)
        write_parquet_atomic(
            _prediction_frame(test_rows, best_predictions), output / "predictions_test.parquet"
        )
        write_csv_atomic(
            error_analysis(test_rows, best_predictions),
            output / "error_analysis_test.csv",
            index=False,
        )
        data_file_hashes["test"] = _sha256(test_path)
        _atomic_json(output / "run_summary.json", run_summary)
        _log_run(
            config,
            variant,
            best_seed,
            test_summary,
            output,
            training_seconds=0.0,
            model_dir=directories[best_seed],
            include_test_artifacts=True,
        )
    return run_summary


def _aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate precision, recall, and F1 across seeds."""
    aggregate: dict[str, Any] = {
        "micro": {
            metric: _mean_std([float(result["micro"][metric]) for result in results])
            for metric in ("precision", "recall", "f1")
        },
        "macro_f1": _mean_std([float(result["macro_f1"]) for result in results]),
        "relaxed_overlap": {
            metric: _mean_std([float(result["relaxed_overlap"][metric]) for result in results])
            for metric in ("precision", "recall", "f1")
        },
        "per_label": {},
    }
    aggregate["per_label"] = {
        label: {
            metric: _mean_std([float(result["per_label"][label][metric]) for result in results])
            for metric in ("precision", "recall", "f1")
        }
        for label in ENTITY_LABELS
    }
    return aggregate


def _gpu_name() -> str | None:
    """Return the active CUDA device name without initializing CUDA if unavailable."""
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def main() -> None:
    """Train or evaluate a configured NER variant without reading test by default."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/ner_spacy.yaml")
    parser.add_argument("--variant", choices=("rules", "spacy", "transformer"))
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_yaml(args.config)
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(config, args.override)
    variant = args.variant or str(config["variant"])
    run(config, eval_test=args.eval_test, variant=variant)


if __name__ == "__main__":
    main()
