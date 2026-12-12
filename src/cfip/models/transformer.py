"""Fine-tune transformer sentiment models with explicit checkpoint and test gates.

The module keeps Torch and Transformers imports inside runtime functions. This
allows the base/dev environment to import its configuration, sampling, ECE, and
run-summary utilities without the optional NLP extra.
"""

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
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict
from sklearn.model_selection import train_test_split

from cfip.evaluation.metrics import classification_metrics
from cfip.models.baseline import LABELS
from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import write_parquet_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


class RunSummary(BaseModel):
    """Validated metadata saved with every completed training run."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    config: dict[str, Any]
    seed: int
    git_sha: str
    split_manifest_hash: str
    data_file_hashes: dict[str, str]
    library_versions: dict[str, str]
    per_epoch_val_metrics: list[dict[str, Any]]
    gpu_name: str | None
    train_time_seconds: float
    token_length_stats: dict[str, float]
    class_weights: dict[str, float] | None
    best_epoch: int
    best_val_macro_f1: float
    output_dir: str
    mlflow_run_id: str | None = None
    gold_metrics: dict[str, Any] | None = None
    phase: str = "2A"
    task: str | None = None
    conflict_terms_dropped_train: int | None = None
    conflict_terms_dropped_val: int | None = None


class TextDataset:
    """Lazily tokenize review text so full corpora are not held as Python token lists."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        tokenizer: Any,
        max_length: int,
        label_to_id: dict[str, int] | None,
    ) -> None:
        self.texts = frame["text"].astype(str).tolist()
        self.labels = (
            frame["label"].map(label_to_id).astype(int).tolist()
            if label_to_id is not None
            else None
        )
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        """Return the number of records."""
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Tokenize one review without fixed padding."""
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
        )
        item = dict(encoded)
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply YAML-typed dotted-key overrides to existing config keys."""
    result: dict[str, Any] = json.loads(json.dumps(config))
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must use key=value syntax: {override}")
        key_path, raw_value = override.split("=", maxsplit=1)
        keys = key_path.split(".")
        node: dict[str, Any] = result
        for key in keys[:-1]:
            child = node.get(key)
            if not isinstance(child, dict):
                raise KeyError(f"Unknown config path: {key_path}")
            node = child
        if keys[-1] not in node:
            raise KeyError(f"Unknown config path: {key_path}")
        node[keys[-1]] = yaml.safe_load(raw_value)
    return result


def compute_class_weights(labels: list[str], label_names: list[str]) -> dict[str, float]:
    """Return inverse-frequency class weights normalized to mean one."""
    if not labels or not label_names:
        raise ValueError("Training labels and label_names must be non-empty")
    counts = {label: labels.count(label) for label in label_names}
    missing = [label for label, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Training data is missing classes: {', '.join(missing)}")
    total = len(labels)
    class_count = len(label_names)
    return {label: total / (class_count * counts[label]) for label in label_names}


def stratified_subsample(
    frame: pd.DataFrame,
    *,
    sample_size: int | None,
    seed: int,
) -> pd.DataFrame:
    """Return a deterministic stratified subset, or a copy of the full frame."""
    if sample_size is None or sample_size >= len(frame):
        return frame.copy().reset_index(drop=True)
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if frame["label"].nunique() < 2:
        raise ValueError("Stratified sampling needs at least two classes")
    sample, _remainder = train_test_split(
        frame,
        train_size=sample_size,
        stratify=frame["label"],
        random_state=seed,
    )
    return sample.reset_index(drop=True)


def expected_calibration_error(
    y_true: list[int] | np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int = 10,
) -> float:
    """Compute top-label expected calibration error using equal-width bins."""
    if bins < 1:
        raise ValueError("bins must be positive")
    if probabilities.ndim != 2 or probabilities.shape[0] != len(y_true):
        raise ValueError("probabilities must be a 2D array aligned with y_true")
    if probabilities.shape[0] == 0 or probabilities.shape[1] < 2:
        raise ValueError("ECE requires non-empty predictions for at least two classes")
    truth = np.asarray(y_true, dtype=int)
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = predictions == truth
    error = 0.0
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        in_bin = (confidences >= lower) & (
            (confidences < upper) if bin_index < bins - 1 else (confidences <= upper)
        )
        if in_bin.any():
            error += float(in_bin.mean()) * abs(
                float(correct[in_bin].mean()) - float(confidences[in_bin].mean())
            )
    return error


def validate_run_summary(payload: dict[str, Any]) -> RunSummary:
    """Validate a run-summary mapping against the persisted schema."""
    return RunSummary.model_validate(payload)


def validate_export_frame(frame: pd.DataFrame, *, expected_split: str) -> pd.DataFrame:
    """Validate the slim exported schema before any model code consumes it."""
    required = {"review_id", "category", "text", "label", "split"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Export is missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError(f"Export contains no rows for {expected_split}")
    if frame["split"].ne(expected_split).any():
        raise ValueError(f"Export contains rows outside the {expected_split} split")
    if frame["review_id"].isna().any() or frame["review_id"].duplicated().any():
        raise ValueError("Export review_id values must be non-null and unique")
    if frame["text"].isna().any() or frame["label"].isna().any():
        raise ValueError("Export text and labels must be non-null")
    unknown = set(frame["label"].unique()).difference(LABELS)
    if unknown:
        raise ValueError(f"Export contains unknown labels: {', '.join(sorted(unknown))}")
    return frame


def load_training_frames(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load only configured TRAIN and VAL files; this function never opens TEST."""
    data = config["data"]
    train = pd.read_parquet(data["train_path"])
    validation = pd.read_parquet(data["val_path"])
    return (
        validate_export_frame(train, expected_split="train"),
        validate_export_frame(validation, expected_split="val"),
    )


def compute_token_length_stats(
    tokenizer: Any,
    texts: list[str],
    *,
    sample_size: int,
    seed: int,
) -> dict[str, float]:
    """Measure tokenizer lengths on a seeded sample before truncation is applied."""
    if not texts:
        raise ValueError("Cannot measure token lengths for an empty training sample")
    sample_count = min(sample_size, len(texts))
    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(len(texts), size=sample_count, replace=False)
    sample = [texts[int(index)] for index in selected_indices]
    encoded = tokenizer(sample, add_special_tokens=True, truncation=False, padding=False)
    lengths = np.asarray([len(input_ids) for input_ids in encoded["input_ids"]], dtype=float)
    percentiles = np.percentile(lengths, [50, 95, 99])
    return {
        "sample_size": float(sample_count),
        "p50": float(percentiles[0]),
        "p95": float(percentiles[1]),
        "p99": float(percentiles[2]),
    }


def _sha256_file(path: str | Path) -> str:
    """Hash a file in bounded-size reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_sha() -> str:
    """Read the local revision without contacting a remote."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


def _split_manifest_hash(config: dict[str, Any]) -> str:
    """Read the split hash sidecar copied into the export directory."""
    hash_path = Path(config["data"]["split_hash_path"])
    if not hash_path.exists():
        configured_hash = config["data"].get("split_manifest_hash")
        if configured_hash:
            return str(configured_hash)
        raise FileNotFoundError(f"Split hash sidecar is missing: {hash_path}")
    return hash_path.read_text(encoding="utf-8").split()[0]


def _library_versions() -> dict[str, str]:
    """Collect versions for the training runtime without importing optional stacks."""
    metadata = importlib.import_module("importlib.metadata")
    versions = {}
    for package in ("torch", "transformers", "numpy", "pandas", "scikit-learn", "mlflow"):
        try:
            versions[package] = str(metadata.version(package))
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with standard JSON scalar types."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _serializable_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert NumPy confusion matrices into JSON-compatible scalar lists."""
    result = dict(metrics)
    matrix = result.get("confusion_matrix")
    if isinstance(matrix, np.ndarray):
        result["confusion_matrix"] = matrix.tolist()
    return result


def _classification_metrics(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compute the shared classification report and bootstrap interval."""
    label_names = config["labels"]
    y_true_text = frame[config["data"]["label_col"]].astype(str).tolist()
    label_to_id = {label: index for index, label in enumerate(label_names)}
    y_true = [label_to_id[label] for label in y_true_text]
    y_pred_ids = probabilities.argmax(axis=1).tolist()
    y_pred = [label_names[index] for index in y_pred_ids]
    metrics = classification_metrics(
        y_true_text,
        y_pred,
        labels=label_names,
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
        seed=int(config["seed"]),
        confidence_level=float(config["evaluation"]["confidence_level"]),
    )
    metrics["ece"] = expected_calibration_error(
        y_true,
        probabilities,
        bins=int(config["evaluation"]["ece_bins"]),
    )
    return metrics


def _prediction_frame(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    labels: list[str],
    *,
    true_label_column: str,
) -> pd.DataFrame:
    """Build the shared prediction parquet schema."""
    predictions = probabilities.argmax(axis=1)
    output = pd.DataFrame(
        {
            "review_id": frame["review_id"].astype(str).to_numpy(),
            "y_true": frame[true_label_column].astype(str).to_numpy(),
            "y_pred": [labels[int(index)] for index in predictions],
        }
    )
    for class_index, label in enumerate(labels):
        output[f"prob_{label}"] = probabilities[:, class_index]
    return output


def _load_runtime() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Import optional training dependencies only when a model operation starts."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    return (
        torch,
        transformers.AutoModelForSequenceClassification,
        transformers.AutoTokenizer,
        transformers.DataCollatorWithPadding,
        torch.utils.data.DataLoader,
        torch.optim.AdamW,
    )


def _make_scheduler(
    torch: Any,
    optimizer: Any,
    *,
    total_steps: int,
    warmup_steps: int,
) -> Any:
    """Create the configured linear warmup/decay schedule."""

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        return max(0.0, float(total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _evaluate_model(
    model: Any,
    frame: pd.DataFrame,
    *,
    tokenizer: Any,
    config: dict[str, Any],
    torch: Any,
    collator: Any,
    data_loader_type: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run one validation pass with dynamic padding."""
    label_to_id = {label: index for index, label in enumerate(config["labels"])}
    dataset = TextDataset(
        frame,
        tokenizer=tokenizer,
        max_length=int(config["model"]["max_length"]),
        label_to_id=None,
    )
    loader = data_loader_type(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
        collate_fn=collator,
    )
    device = next(model.parameters()).device
    probability_batches = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs = {name: value.to(device) for name, value in batch.items()}
            logits = model(**inputs).logits
            probability_batches.append(torch.softmax(logits, dim=-1).cpu().numpy())
    probabilities = np.concatenate(probability_batches, axis=0)
    metrics = _classification_metrics(frame, probabilities, config)
    metrics["class_to_id"] = label_to_id
    return probabilities, metrics


def _save_checkpoint(
    torch: Any,
    *,
    output_dir: Path,
    epoch: int,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    best_macro_f1: float,
    best_epoch: int,
    patience_used: int,
    history: list[dict[str, Any]],
    elapsed_seconds: float,
    loader_generator: Any,
) -> Path:
    """Save a resumable epoch checkpoint and atomically update its pointer."""
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"epoch-{epoch + 1:04d}.pt"
    state: dict[str, Any] = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_macro_f1": best_macro_f1,
        "best_epoch": best_epoch,
        "patience_used": patience_used,
        "history": history,
        "elapsed_seconds": elapsed_seconds,
        "loader_generator_state": loader_generator.get_state(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    temporary_path = checkpoint_path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(checkpoint_path)
    pointer_path = checkpoint_dir / "latest_checkpoint.json"
    pointer_tmp = pointer_path.with_suffix(".tmp")
    pointer_tmp.write_text(json.dumps({"checkpoint": checkpoint_path.name}), encoding="utf-8")
    pointer_tmp.replace(pointer_path)
    return checkpoint_path


def _load_checkpoint(
    torch: Any,
    *,
    output_dir: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    loader_generator: Any,
    device: Any,
) -> dict[str, Any]:
    """Restore the latest completed epoch state."""
    pointer = output_dir / "checkpoints" / "latest_checkpoint.json"
    if not pointer.exists():
        raise FileNotFoundError(f"No resumable checkpoint found under {output_dir / 'checkpoints'}")
    checkpoint_name = json.loads(pointer.read_text(encoding="utf-8"))["checkpoint"]
    checkpoint_path = pointer.parent / checkpoint_name
    state: dict[str, Any] = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["optimizer_state"])
    scheduler.load_state_dict(state["scheduler_state"])
    loader_generator.set_state(state["loader_generator_state"].cpu())
    random.setstate(state["python_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state_all" in state:
        torch.cuda.set_rng_state_all([rng_state.cpu() for rng_state in state["cuda_rng_state_all"]])
    return state


def train_transformer(
    config: dict[str, Any],
    *,
    resume: bool = False,
    train_frame: pd.DataFrame | None = None,
    validation_frame: pd.DataFrame | None = None,
    model: Any = None,
    tokenizer: Any = None,
    log_to_mlflow: bool = True,
) -> RunSummary:
    """Train on TRAIN, select checkpoints on VAL, and never read TEST."""
    torch, auto_model, auto_tokenizer, collator_type, data_loader_type, adamw_type = _load_runtime()
    set_seed(int(config["seed"]))
    if train_frame is None or validation_frame is None:
        train_frame, validation_frame = load_training_frames(config)
    train_frame = validate_export_frame(
        train_frame,
        expected_split="train",
    )
    validation_frame = validate_export_frame(
        validation_frame,
        expected_split="val",
    )
    sample_size = config["training"].get("stratified_subsample_size")
    selected_train = stratified_subsample(
        train_frame,
        sample_size=None if sample_size is None else int(sample_size),
        seed=int(config["seed"]),
    )
    model_name = str(config["model"]["name"])
    if tokenizer is None:
        tokenizer = auto_tokenizer.from_pretrained(model_name, use_fast=True)
    if model is None:
        model = auto_model.from_pretrained(
            model_name,
            num_labels=len(config["labels"]),
            id2label={index: label for index, label in enumerate(config["labels"])},
            label2id={label: index for index, label in enumerate(config["labels"])},
        )
    model.config.id2label = {index: label for index, label in enumerate(config["labels"])}
    model.config.label2id = {label: index for index, label in enumerate(config["labels"])}
    max_length = int(config["model"]["max_length"])
    token_length_stats = compute_token_length_stats(
        tokenizer,
        selected_train["text"].astype(str).tolist(),
        sample_size=int(config["training"]["token_stats_sample_size"]),
        seed=int(config["seed"]),
    )
    LOGGER.info("Token length stats before truncation: %s", token_length_stats)

    label_names = list(config["labels"])
    label_to_id = {label: index for index, label in enumerate(label_names)}
    class_weights = None
    if bool(config["model"]["class_weighted_loss"]):
        class_weights = compute_class_weights(
            selected_train["label"].astype(str).tolist(),
            label_names,
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    use_fp16 = bool(config["training"]["fp16"]) and torch.cuda.is_available()
    train_dataset = TextDataset(
        selected_train,
        tokenizer=tokenizer,
        max_length=max_length,
        label_to_id=label_to_id,
    )
    collator = collator_type(tokenizer=tokenizer)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(int(config["seed"]))
    train_loader = data_loader_type(
        train_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        collate_fn=collator,
        generator=loader_generator,
        pin_memory=torch.cuda.is_available(),
    )
    gradient_accumulation = int(config["training"]["gradient_accumulation_steps"])
    steps_per_epoch = math.ceil(len(train_loader) / gradient_accumulation)
    total_steps = max(1, steps_per_epoch * int(config["training"]["epochs"]))
    warmup_steps = int(total_steps * float(config["training"]["warmup_ratio"]))
    optimizer = adamw_type(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = _make_scheduler(
        torch,
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    class_weight_tensor = (
        torch.tensor(
            [class_weights[label] for label in label_names],
            dtype=torch.float32,
            device=device,
        )
        if class_weights is not None
        else None
    )
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    start_epoch = 0
    best_macro_f1 = -1.0
    best_epoch = 0
    patience_used = 0
    elapsed_before = 0.0
    if resume:
        state = _load_checkpoint(
            torch,
            output_dir=output_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            loader_generator=loader_generator,
            device=device,
        )
        start_epoch = int(state["epoch"]) + 1
        best_macro_f1 = float(state["best_macro_f1"])
        best_epoch = int(state["best_epoch"])
        patience_used = int(state["patience_used"])
        history = list(state["history"])
        elapsed_before = float(state["elapsed_seconds"])

    mlflow_module = importlib.import_module("mlflow") if log_to_mlflow else None
    if mlflow_module is not None:
        mlflow_module.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow_module.set_experiment(config["mlflow"]["experiment"])
        run_context = mlflow_module.start_run(run_name=config["mlflow"]["run_name"])
    else:
        run_context = nullcontext(None)
    session_start = time.perf_counter()
    with run_context as active_run:
        run_id = active_run.info.run_id if active_run is not None else None
        if mlflow_module is not None:
            mlflow_module.log_dict(config, "config.yaml")
            mlflow_module.log_params(
                {
                    "model_name": model_name,
                    "seed": int(config["seed"]),
                    "class_weighted_loss": bool(config["model"]["class_weighted_loss"]),
                    "max_length": max_length,
                    "resume": resume,
                }
            )
            mlflow_module.set_tags(
                {
                    "git_sha": _git_sha(),
                    "split_hash": _split_manifest_hash(config),
                    "phase": "2A",
                }
            )
        for epoch in range(start_epoch, int(config["training"]["epochs"])):
            model.train()
            total_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            for batch_index, batch in enumerate(train_loader):
                labels_tensor = batch.pop("labels").to(device)
                inputs = {name: value.to(device) for name, value in batch.items()}
                remainder = len(train_loader) % gradient_accumulation
                final_group_size = remainder if remainder else gradient_accumulation
                divisor = (
                    final_group_size
                    if batch_index >= len(train_loader) - final_group_size
                    else gradient_accumulation
                )
                with torch.amp.autocast(device_type="cuda", enabled=use_fp16):
                    logits = model(**inputs).logits
                    loss = torch.nn.functional.cross_entropy(
                        logits,
                        labels_tensor,
                        weight=class_weight_tensor,
                    )
                    scaled_loss = loss / divisor
                scaler.scale(scaled_loss).backward()
                total_loss += float(loss.detach().cpu().item())
                should_step = (
                    batch_index + 1
                ) % gradient_accumulation == 0 or batch_index + 1 == len(train_loader)
                if should_step:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
            val_probabilities, val_metrics = _evaluate_model(
                model,
                validation_frame,
                tokenizer=tokenizer,
                config=config,
                torch=torch,
                collator=collator,
                data_loader_type=data_loader_type,
            )
            epoch_result = {
                "epoch": epoch + 1,
                "train_loss": total_loss / max(1, len(train_loader)),
                "accuracy": float(val_metrics["accuracy"]),
                "macro_f1": float(val_metrics["macro_f1"]),
                "macro_f1_ci_lower": float(val_metrics["macro_f1_ci_lower"]),
                "macro_f1_ci_upper": float(val_metrics["macro_f1_ci_upper"]),
                "per_class": val_metrics["per_class"],
                "confusion_matrix": val_metrics["confusion_matrix"].tolist(),
            }
            history.append(epoch_result)
            score = float(val_metrics["macro_f1"])
            improved = score > best_macro_f1
            if improved:
                best_macro_f1 = score
                best_epoch = epoch + 1
                patience_used = 0
                best_dir = output_dir / "best_model"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                _write_json(
                    best_dir / "label_mapping.json",
                    {
                        "labels": label_names,
                        "label_to_id": label_to_id,
                        "id_to_label": {
                            str(index): label for index, label in enumerate(label_names)
                        },
                    },
                )
                _write_json(
                    output_dir / "classification_report_val.json",
                    val_metrics["classification_report"],
                )
                _write_json(
                    output_dir / "confusion_matrix_val.json",
                    {
                        "labels": label_names,
                        "matrix": val_metrics["confusion_matrix"].tolist(),
                    },
                )
            else:
                patience_used += 1
            if mlflow_module is not None:
                mlflow_module.log_metric("val_accuracy", epoch_result["accuracy"], step=epoch + 1)
                mlflow_module.log_metric("val_macro_f1", score, step=epoch + 1)
                mlflow_module.log_metric("train_loss", epoch_result["train_loss"], step=epoch + 1)
            _save_checkpoint(
                torch,
                output_dir=output_dir,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_macro_f1=best_macro_f1,
                best_epoch=best_epoch,
                patience_used=patience_used,
                history=history,
                elapsed_seconds=elapsed_before + (time.perf_counter() - session_start),
                loader_generator=loader_generator,
            )
            _write_json(
                output_dir / "run_summary.json",
                validate_run_summary(
                    _build_run_summary(
                        config=config,
                        train_frame=selected_train,
                        history=history,
                        best_epoch=best_epoch,
                        best_macro_f1=best_macro_f1,
                        token_length_stats=token_length_stats,
                        class_weights=class_weights,
                        gpu_name=(
                            torch.cuda.get_device_name(device)
                            if torch.cuda.is_available()
                            else None
                        ),
                        train_time_seconds=elapsed_before + time.perf_counter() - session_start,
                        run_id=run_id,
                    )
                ).model_dump(mode="json"),
            )
            LOGGER.info(
                "Epoch %d: train_loss=%.4f val_macro_f1=%.4f best=%.4f",
                epoch + 1,
                epoch_result["train_loss"],
                score,
                best_macro_f1,
            )
            if patience_used >= int(config["training"]["early_stopping_patience"]):
                LOGGER.info("Early stopping after epoch %d", epoch + 1)
                break
        if best_epoch == 0:
            raise RuntimeError("Training completed without selecting a validation checkpoint")
        elapsed_total = elapsed_before + (time.perf_counter() - session_start)
        summary = validate_run_summary(
            _build_run_summary(
                config=config,
                train_frame=selected_train,
                history=history,
                best_epoch=best_epoch,
                best_macro_f1=best_macro_f1,
                token_length_stats=token_length_stats,
                class_weights=class_weights,
                gpu_name=(
                    torch.cuda.get_device_name(device) if torch.cuda.is_available() else None
                ),
                train_time_seconds=elapsed_total,
                run_id=run_id,
            )
        )
        summary_path = output_dir / "run_summary.json"
        summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        if mlflow_module is not None:
            mlflow_module.log_metric("best_val_macro_f1", best_macro_f1)
            mlflow_module.log_metric("best_epoch", float(best_epoch))
            mlflow_module.log_artifact(str(output_dir / "classification_report_val.json"))
            mlflow_module.log_artifact(str(output_dir / "confusion_matrix_val.json"))
            mlflow_module.log_artifacts(str(output_dir / "best_model"), artifact_path="best_model")
            mlflow_module.log_artifacts(
                str(output_dir / "checkpoints"), artifact_path="checkpoints"
            )
            summary = summary.model_copy(update={"mlflow_run_id": run_id})
            summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
            mlflow_module.log_artifact(str(summary_path))
    return summary


def _build_run_summary(
    *,
    config: dict[str, Any],
    train_frame: pd.DataFrame,
    history: list[dict[str, Any]],
    best_epoch: int,
    best_macro_f1: float,
    token_length_stats: dict[str, float],
    class_weights: dict[str, float] | None,
    gpu_name: str | None,
    train_time_seconds: float,
    run_id: str | None,
) -> dict[str, Any]:
    """Build schema fields from the train/validation-only training artifacts."""
    data_hashes = {}
    for split in ("train", "val"):
        path_value = config["data"].get(f"{split}_path")
        if path_value and Path(path_value).exists():
            data_hashes[split] = _sha256_file(path_value)
    if "train" not in data_hashes and "review_id" in train_frame.columns:
        data_hashes["train_rows"] = hashlib.sha256(
            "\n".join(train_frame["review_id"].astype(str)).encode("utf-8")
        ).hexdigest()
    return {
        "model_name": str(config["model"]["name"]),
        "config": config,
        "seed": int(config["seed"]),
        "git_sha": _git_sha(),
        "split_manifest_hash": _split_manifest_hash(config),
        "data_file_hashes": data_hashes,
        "library_versions": _library_versions(),
        "per_epoch_val_metrics": history,
        "gpu_name": gpu_name,
        "train_time_seconds": float(train_time_seconds),
        "token_length_stats": token_length_stats,
        "class_weights": class_weights,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_macro_f1),
        "output_dir": str(config["output_dir"]),
        "mlflow_run_id": run_id,
        "phase": "2A",
    }


def _load_best_model(config: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    """Load the saved best checkpoint and optional inference dependencies."""
    torch, auto_model, auto_tokenizer, collator_type, data_loader_type, _adamw = _load_runtime()
    best_dir = Path(config["output_dir"]) / "best_model"
    if not best_dir.exists():
        raise FileNotFoundError(f"Saved best model directory is missing: {best_dir}")
    tokenizer = auto_tokenizer.from_pretrained(best_dir, local_files_only=True)
    model = auto_model.from_pretrained(best_dir, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return torch, tokenizer, model, collator_type(tokenizer=tokenizer), data_loader_type


def _predict_frame(
    frame: pd.DataFrame,
    *,
    true_label_column: str,
    config: dict[str, Any],
    torch: Any,
    tokenizer: Any,
    model: Any,
    collator: Any,
    data_loader_type: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Produce class probabilities and shared-schema predictions for one evaluation set."""
    dataset = TextDataset(
        frame,
        tokenizer=tokenizer,
        max_length=int(config["model"]["max_length"]),
        label_to_id=None,
    )
    loader = data_loader_type(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
        collate_fn=collator,
    )
    device = next(model.parameters()).device
    probability_batches = []
    with torch.no_grad():
        for batch in loader:
            inputs = {name: value.to(device) for name, value in batch.items()}
            probability_batches.append(torch.softmax(model(**inputs).logits, dim=-1).cpu().numpy())
    probabilities = np.concatenate(probability_batches, axis=0)
    prediction = _prediction_frame(
        frame,
        probabilities,
        list(config["labels"]),
        true_label_column=true_label_column,
    )
    metric_frame = frame.copy()
    metric_frame[config["data"]["label_col"]] = frame[true_label_column].astype(str)
    metrics = _classification_metrics(metric_frame, probabilities, config)
    return prediction, metrics


def _log_evaluation(
    *,
    config: dict[str, Any],
    output_dir: Path,
    eval_name: str,
    metrics: dict[str, Any],
    prediction_path: Path,
    report_path: Path,
    confusion_path: Path,
) -> None:
    """Log an explicitly requested evaluation as its own MLflow run."""
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    summary_path = output_dir / "run_summary.json"
    summary = validate_run_summary(json.loads(summary_path.read_text(encoding="utf-8")))
    with mlflow.start_run(run_name=f"{config['mlflow']['run_name']}-{eval_name}"):
        mlflow.log_dict(config, "config.yaml")
        mlflow.log_params({"model_name": summary.model_name, "seed": summary.seed})
        metric_values = {
            key: float(value) for key, value in metrics.items() if isinstance(value, (float, int))
        }
        mlflow.log_metrics(metric_values)
        mlflow.log_artifact(str(prediction_path))
        mlflow.log_artifact(str(report_path))
        mlflow.log_artifact(str(confusion_path))
        mlflow.log_artifact(str(summary_path))
        mlflow.set_tags(
            {
                "git_sha": summary.git_sha,
                "split_hash": summary.split_manifest_hash,
                "phase": "2A",
                "evaluation": eval_name,
            }
        )


def evaluate_test(config: dict[str, Any]) -> dict[str, Any]:
    """Read TEST only for this explicitly requested final-model evaluation."""
    output_dir = Path(config["output_dir"])
    test_path = Path(config["data"]["test_path"])
    test = validate_export_frame(
        pd.read_parquet(test_path),
        expected_split="test",
    )
    torch, tokenizer, model, collator, data_loader_type = _load_best_model(config)
    prediction, metrics = _predict_frame(
        test,
        true_label_column=config["data"]["label_col"],
        config=config,
        torch=torch,
        tokenizer=tokenizer,
        model=model,
        collator=collator,
        data_loader_type=data_loader_type,
    )
    metrics["test_file_sha256"] = _sha256_file(test_path)
    prediction_path = output_dir / "predictions_test.parquet"
    write_parquet_atomic(prediction, prediction_path, index=False)
    report_path = output_dir / "classification_report_test.json"
    confusion_path = output_dir / "confusion_matrix_test.json"
    _write_json(report_path, metrics["classification_report"])
    _write_json(
        confusion_path,
        {"labels": config["labels"], "matrix": metrics["confusion_matrix"].tolist()},
    )
    metrics_path = output_dir / "metrics_test.json"
    _write_json(metrics_path, _serializable_metrics(metrics))
    summary_path = output_dir / "run_summary.json"
    summary = validate_run_summary(json.loads(summary_path.read_text(encoding="utf-8")))
    hashes = dict(summary.data_file_hashes)
    hashes["test"] = str(metrics["test_file_sha256"])
    updated = summary.model_copy(update={"data_file_hashes": hashes})
    summary_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    _log_evaluation(
        config=config,
        output_dir=output_dir,
        eval_name="test",
        metrics=metrics,
        prediction_path=prediction_path,
        report_path=report_path,
        confusion_path=confusion_path,
    )
    return metrics


def evaluate_gold(config: dict[str, Any]) -> dict[str, Any]:
    """Score the saved model against completed human labels, separately from TEST."""
    output_dir = Path(config["output_dir"])
    gold_path = Path(config["data"]["gold_path"])
    gold = pd.read_csv(gold_path, keep_default_na=False)
    required = {"review_id", "text", "derived_label", "human_label"}
    missing = required.difference(gold.columns)
    if missing:
        raise ValueError(f"Gold file missing columns: {', '.join(sorted(missing))}")
    if gold.empty or gold["human_label"].astype(str).str.strip().eq("").any():
        raise ValueError("Gold annotations are incomplete; fill every human_label cell first")
    invalid = set(gold["human_label"].unique()).difference(config["labels"])
    if invalid:
        raise ValueError(f"Gold file has invalid human labels: {', '.join(sorted(invalid))}")
    torch, tokenizer, model, collator, data_loader_type = _load_best_model(config)
    prediction, metrics = _predict_frame(
        gold,
        true_label_column="human_label",
        config=config,
        torch=torch,
        tokenizer=tokenizer,
        model=model,
        collator=collator,
        data_loader_type=data_loader_type,
    )
    metrics["model_human_agreement"] = float(prediction["y_pred"].eq(prediction["y_true"]).mean())
    metrics["rating_human_agreement"] = float(
        gold["derived_label"].astype(str).eq(gold["human_label"].astype(str)).mean()
    )
    metrics["gold_file_sha256"] = _sha256_file(gold_path)
    prediction_path = output_dir / "predictions_gold.parquet"
    write_parquet_atomic(prediction, prediction_path, index=False)
    report_path = output_dir / "classification_report_gold.json"
    confusion_path = output_dir / "confusion_matrix_gold.json"
    _write_json(report_path, metrics["classification_report"])
    _write_json(
        confusion_path,
        {"labels": config["labels"], "matrix": metrics["confusion_matrix"].tolist()},
    )
    _write_json(output_dir / "metrics_gold.json", _serializable_metrics(metrics))
    _log_evaluation(
        config=config,
        output_dir=output_dir,
        eval_name="gold",
        metrics=metrics,
        prediction_path=prediction_path,
        report_path=report_path,
        confusion_path=confusion_path,
    )
    LOGGER.info(
        "Gold macro-F1=%.4f (95%% CI %.4f-%.4f), model/human agreement=%.4f, "
        "rating/human agreement=%.4f",
        metrics["macro_f1"],
        metrics["macro_f1_ci_lower"],
        metrics["macro_f1_ci_upper"],
        metrics["model_human_agreement"],
        metrics["rating_human_agreement"],
    )
    return metrics


def _load_config(config_path: str, overrides: list[str]) -> dict[str, Any]:
    """Load YAML and apply CLI dotted-key overrides."""
    return apply_overrides(load_yaml(config_path), overrides)


def main() -> None:
    """Run training, or separately evaluate a saved best model."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--eval-gold", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and (args.eval_test or args.eval_gold):
        parser.error("--resume cannot be combined with evaluation flags")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = _load_config(args.config, args.override)
    if args.eval_test:
        evaluate_test(config)
    elif args.eval_gold:
        evaluate_gold(config)
    else:
        train_transformer(config, resume=args.resume)


if __name__ == "__main__":
    main()
