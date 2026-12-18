"""Startup model loader for sentiment, ABSA, and optional NER models."""

from __future__ import annotations

import importlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


@dataclass
class LoadedModels:
    """In-memory model handles and metadata loaded once at API startup."""

    config: dict[str, Any]
    device: Any
    torch: Any
    sentiment_tokenizer: Any
    sentiment_model: Any
    absa_pipeline: Any
    ner_tokenizer: Any | None = None
    ner_model: Any | None = None
    model_versions: dict[str, str] = field(default_factory=dict)
    model_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)


def select_device(torch: Any, configured_device: str = "auto") -> Any:
    """Resolve serving device from configuration or CUDA availability."""
    if configured_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(configured_device)


def _read_run_summary(model_dir: Path) -> dict[str, Any]:
    """Read run_summary.json from a model dir or its parent run folder."""
    for candidate in (model_dir / "run_summary.json", model_dir.parent / "run_summary.json"):
        if candidate.is_file():
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
    return {}


def _extract_metadata(name: str, model_dir: Path, loaded: bool) -> dict[str, Any]:
    """Extract version, dataset hash, and headline metrics from run_summary.json."""
    summary = _read_run_summary(model_dir)
    cfg = summary.get("config", {}) if isinstance(summary.get("config"), dict) else {}
    mlflow_cfg = cfg.get("mlflow", {}) if isinstance(cfg.get("mlflow"), dict) else {}
    version = str(
        mlflow_cfg.get("run_name")
        or summary.get("model_name")
        or summary.get("mlflow_run_id")
        or model_dir.name
    )
    dataset_hash = summary.get("split_manifest_hash")
    if dataset_hash is None and isinstance(summary.get("data_file_hashes"), dict):
        dataset_hash = json.dumps(summary["data_file_hashes"], sort_keys=True)
    metrics_summary: dict[str, Any] = {}
    for key in ("best_val_macro_f1", "best_epoch", "best_seed_on_dev"):
        if key in summary:
            metrics_summary[key] = summary[key]
    return {
        "name": name,
        "version": version,
        "dataset_hash": str(dataset_hash) if dataset_hash is not None else None,
        "metrics_summary": metrics_summary,
        "loaded": loaded,
    }


def load_models(config: dict[str, Any]) -> LoadedModels:
    """Load configured models once for the FastAPI lifespan."""
    offline = bool(config.get("offline", True))
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    from cfip.models.absa_pipeline import ABSAPipeline

    device = select_device(torch, str(config.get("device", "auto")))
    models_cfg = config["models"]

    sentiment_dir = Path(models_cfg["sentiment"]["dir"])
    if not sentiment_dir.is_dir():
        raise FileNotFoundError(f"Sentiment model directory not found: {sentiment_dir}")
    sentiment_tokenizer = transformers.AutoTokenizer.from_pretrained(
        sentiment_dir, use_fast=True, local_files_only=offline
    )
    sentiment_model = (
        transformers.AutoModelForSequenceClassification.from_pretrained(
            sentiment_dir, local_files_only=offline
        )
        .to(device)
        .eval()
    )

    absa_cfg = models_cfg["absa"]
    ate_dir = Path(absa_cfg["ate_dir"])
    apc_dir = Path(absa_cfg["apc_dir"])
    if not ate_dir.is_dir() or not apc_dir.is_dir():
        raise FileNotFoundError(f"ABSA model directories not found: {ate_dir}, {apc_dir}")
    absa_pipeline = ABSAPipeline(
        ate_dir,
        apc_dir,
        ate_max_length=int(absa_cfg["ate_max_length"]),
        apc_max_length=int(absa_cfg["apc_max_length"]),
        ate_batch_size=int(absa_cfg["ate_batch_size"]),
        apc_batch_size=int(absa_cfg["apc_batch_size"]),
    )
    if absa_pipeline.device != device:
        absa_pipeline.device = device
        absa_pipeline.ate_model.to(device)
        absa_pipeline.apc_model.to(device)

    ner_cfg = models_cfg.get("ner", {})
    ner_enabled = bool(ner_cfg.get("enabled", False))
    ner_dir = Path(str(ner_cfg.get("model_dir") or ner_cfg.get("dir", "")))
    ner_tokenizer = None
    ner_model = None
    if ner_enabled:
        if not ner_dir.is_dir():
            raise FileNotFoundError(f"NER model directory not found: {ner_dir}")
        ner_tokenizer = transformers.AutoTokenizer.from_pretrained(
            ner_dir, use_fast=True, local_files_only=offline
        )
        ner_model = (
            transformers.AutoModelForTokenClassification.from_pretrained(
                ner_dir, local_files_only=offline
            )
            .to(device)
            .eval()
        )

    sentiment_meta = _extract_metadata("sentiment", sentiment_dir, True)
    ate_meta = _extract_metadata("absa_ate", ate_dir, True)
    apc_meta = _extract_metadata("absa_apc", apc_dir, True)
    ner_meta = _extract_metadata("ner", ner_dir, ner_model is not None)
    model_versions = {
        "sentiment": sentiment_meta["version"],
        "absa": f"{ate_meta['version']}+{apc_meta['version']}",
        "ner": ner_meta["version"] if ner_model is not None else "disabled",
    }
    LOGGER.info("Loaded serving models on device=%s", device.type)
    return LoadedModels(
        config=config,
        device=device,
        torch=torch,
        sentiment_tokenizer=sentiment_tokenizer,
        sentiment_model=sentiment_model,
        absa_pipeline=absa_pipeline,
        ner_tokenizer=ner_tokenizer,
        ner_model=ner_model,
        model_versions=model_versions,
        model_metadata={
            "sentiment": sentiment_meta,
            "absa_ate": ate_meta,
            "absa_apc": apc_meta,
            "ner": ner_meta,
        },
    )
