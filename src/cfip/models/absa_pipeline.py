"""End-to-end ATE then APC inference for aspect-polarity tuples."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cfip.models.absa_apc import match_aspect_predictions
from cfip.models.absa_ate import decode_aspect_terms, decode_bio_spans
from cfip.utils.config import add_config_arguments, get_config_value, load_yaml

LOGGER = logging.getLogger(__name__)


class ABSAPipeline:
    """Load ATE and APC artifacts once and expose single-text and batch methods."""

    def __init__(
        self,
        ate_dir: str | Path,
        apc_dir: str | Path,
        *,
        ate_max_length: int,
        apc_max_length: int,
        ate_batch_size: int,
        apc_batch_size: int,
    ) -> None:
        import torch
        import transformers

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ate_dir = Path(ate_dir)
        self.apc_dir = Path(apc_dir)
        self.ate_tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.ate_dir, local_files_only=True
        )
        self.apc_tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.apc_dir, local_files_only=True
        )
        self.ate_model = (
            transformers.AutoModelForTokenClassification.from_pretrained(
                self.ate_dir, local_files_only=True
            )
            .to(self.device)
            .eval()
        )
        self.apc_model = (
            transformers.AutoModelForSequenceClassification.from_pretrained(
                self.apc_dir, local_files_only=True
            )
            .to(self.device)
            .eval()
        )
        self.max_length = ate_max_length
        self.apc_max_length = apc_max_length
        if ate_batch_size < 1 or apc_batch_size < 1:
            raise ValueError("Inference batch sizes must be positive")
        self.ate_batch_size = ate_batch_size
        self.apc_batch_size = apc_batch_size
        id2label = self.apc_model.config.id2label
        self.polarity_labels = [
            str(id2label[index] if index in id2label else id2label[str(index)])
            for index in range(self.apc_model.config.num_labels)
        ]

    def predict(self, text: str) -> list[dict[str, Any]]:
        """Return predicted aspects with polarity, exact character span, and confidence."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[list[dict[str, Any]]]:
        """Batch ATE over input texts, then batch APC over all extracted aspect pairs."""
        if not texts:
            return []
        features = [
            self.ate_tokenizer(
                text, truncation=True, max_length=self.max_length, return_offsets_mapping=True
            )
            for text in texts
        ]
        encoded_rows = []
        word_spans_by_text = []
        first_indices_by_text = []
        for encoded in features:
            groups: dict[int, list[int]] = {}
            for index, word_id in enumerate(encoded.word_ids()):
                if word_id is not None:
                    groups.setdefault(int(word_id), []).append(index)
            word_spans, first_indices = [], []
            for token_indices in groups.values():
                spans = [encoded["offset_mapping"][index] for index in token_indices]
                valid = [(int(a), int(b)) for a, b in spans if int(b) > int(a)]
                if valid:
                    word_spans.append((min(a for a, _ in valid), max(b for _, b in valid)))
                    first_indices.append(token_indices[0])
            encoded_rows.append(
                {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
            )
            word_spans_by_text.append(word_spans)
            first_indices_by_text.append(first_indices)
        ate_order = sorted(
            range(len(texts)), key=lambda index: len(encoded_rows[index]["input_ids"])
        )
        token_predictions: list[list[int] | None] = [None] * len(texts)
        for start in range(0, len(ate_order), self.ate_batch_size):
            indices = ate_order[start : start + self.ate_batch_size]
            ate_batch = self.ate_tokenizer.pad(
                [encoded_rows[index] for index in indices], padding=True, return_tensors="pt"
            )
            ate_inputs = {key: value.to(self.device) for key, value in ate_batch.items()}
            with self.torch.inference_mode():
                batch_tags = self.ate_model(**ate_inputs).logits.argmax(dim=-1).cpu().tolist()
            for index, tags in zip(indices, batch_tags, strict=True):
                token_predictions[index] = tags
        extracted: list[list[dict[str, Any]]] = []
        pairs: list[tuple[int, dict[str, Any]]] = []
        for row_index, tags in enumerate(token_predictions):
            if tags is None:
                raise RuntimeError(f"ATE did not return predictions for input row {row_index}")
            word_tags = [tags[index] for index in first_indices_by_text[row_index]]
            spans = decode_bio_spans(word_tags, word_spans_by_text[row_index])
            aspects = []
            for start, end in spans:
                aspect = {"term": texts[row_index][start:end], "start": start, "end": end}
                aspects.append(aspect)
                pairs.append((row_index, aspect))
            extracted.append(aspects)
        if not pairs:
            return [[] for _text in texts]
        sentences = [texts[row_index] for row_index, _aspect in pairs]
        aspects_text = [aspect["term"] for _row_index, aspect in pairs]
        apc_encoded = self.apc_tokenizer(
            sentences,
            aspects_text,
            truncation=True,
            max_length=self.apc_max_length,
        )
        apc_features = [
            {key: apc_encoded[key][index] for key in apc_encoded} for index in range(len(pairs))
        ]
        apc_order = sorted(
            range(len(pairs)), key=lambda index: len(apc_features[index]["input_ids"])
        )
        pair_probabilities: list[list[float] | None] = [None] * len(pairs)
        for start in range(0, len(apc_order), self.apc_batch_size):
            indices = apc_order[start : start + self.apc_batch_size]
            apc_batch = self.apc_tokenizer.pad(
                [apc_features[index] for index in indices], padding=True, return_tensors="pt"
            )
            apc_inputs = {key: value.to(self.device) for key, value in apc_batch.items()}
            with self.torch.inference_mode():
                batch_probabilities = (
                    self.torch.softmax(self.apc_model(**apc_inputs).logits, dim=-1).cpu().tolist()
                )
            for index, values in zip(indices, batch_probabilities, strict=True):
                pair_probabilities[index] = [float(value) for value in values]
        results: list[list[dict[str, Any]]] = [[] for _text in texts]
        for pair_index, ((row_index, aspect), values) in enumerate(
            zip(pairs, pair_probabilities, strict=True)
        ):
            if values is None:
                raise RuntimeError(f"APC did not return predictions for aspect pair {pair_index}")
            class_index = max(range(len(values)), key=values.__getitem__)
            results[row_index].append(
                {
                    **aspect,
                    "polarity": self.polarity_labels[class_index],
                    "confidence": float(values[class_index]),
                }
            )
        return results


def evaluate_end_to_end(
    pipeline: ABSAPipeline,
    test_path: str | Path,
    *,
    output_dir: str | Path,
    bootstrap_resamples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, Any]:
    """Evaluate exact aspect-polarity tuples and persist point estimates and bootstrap CIs."""
    rows = pd.read_parquet(test_path).to_dict(orient="records")
    if not rows:
        raise ValueError("Cannot evaluate end-to-end metrics on an empty test split")
    gold_by_sentence: list[list[dict[str, Any]]] = []
    predicted_by_sentence: list[list[dict[str, Any]]] = []
    domains: list[str] = []
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        predictions = pipeline.predict_batch([str(row["text"]) for row in batch])
        for row, predicted in zip(batch, predictions, strict=True):
            gold = [
                {
                    "start": int(term["start"]),
                    "end": int(term["end"]),
                    "polarity": str(term["polarity"]),
                }
                for term in decode_aspect_terms(row.get("aspect_terms", []))
            ]
            # Exclude conflict by default unless the saved APC label set includes it.
            if "conflict" not in pipeline.polarity_labels:
                gold = [term for term in gold if term["polarity"] != "conflict"]
            predicted = [
                term
                for term in predicted
                if "conflict" in pipeline.polarity_labels or term["polarity"] != "conflict"
            ]
            gold_by_sentence.append(gold)
            predicted_by_sentence.append(predicted)
            domains.append(str(row["domain"]))

    def evaluate_rows(indices: list[int]) -> dict[str, Any]:
        gold_rows = [gold_by_sentence[index] for index in indices]
        predicted_rows = [predicted_by_sentence[index] for index in indices]
        point: dict[str, Any] = _aggregate_tuple_metrics(gold_rows, predicted_rows)
        point["sentences_evaluated"] = len(indices)
        point["bootstrap_ci"] = _bootstrap_tuple_metrics_ci(
            gold_rows,
            predicted_rows,
            resamples=bootstrap_resamples,
            seed=seed,
            confidence_level=confidence_level,
        )
        return point

    all_indices = list(range(len(rows)))
    per_domain_indices = {
        domain: [index for index, row_domain in enumerate(domains) if row_domain == domain]
        for domain in sorted(set(domains))
    }
    metrics: dict[str, Any] = {
        "note": (
            "A pair is correct only when the character span and polarity both match exactly; "
            "stricter than ATE and APC evaluated separately."
        ),
        "bootstrap": {
            "resamples": bootstrap_resamples,
            "seed": seed,
            "confidence_level": confidence_level,
        },
        "combined": evaluate_rows(all_indices),
        "per_domain": {
            domain: evaluate_rows(indices) for domain, indices in per_domain_indices.items()
        },
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(metrics, indent=2)
    (destination / "metrics_test.json").write_text(serialized, encoding="utf-8")
    (destination / "end_to_end_metrics_test.json").write_text(serialized, encoding="utf-8")
    _log_tuple_metrics("combined", metrics["combined"])
    for domain, domain_metrics in metrics["per_domain"].items():
        _log_tuple_metrics(domain, domain_metrics)
    return metrics


def _log_tuple_metrics(name: str, metrics: dict[str, Any]) -> None:
    """Log counts, point metrics, and bootstrap intervals for one result group."""
    confidence = metrics["bootstrap_ci"]
    LOGGER.info(
        "%s exact span and polarity: sentences=%d gold=%d predicted=%d TP=%d | "
        "P=%.4f [%.4f, %.4f] R=%.4f [%.4f, %.4f] F1=%.4f [%.4f, %.4f]",
        name,
        metrics["sentences_evaluated"],
        metrics["gold"],
        metrics["predicted"],
        metrics["true_positive"],
        metrics["precision"],
        confidence["precision"]["lower"],
        confidence["precision"]["upper"],
        metrics["recall"],
        confidence["recall"]["lower"],
        confidence["recall"]["upper"],
        metrics["f1"],
        confidence["f1"]["lower"],
        confidence["f1"]["upper"],
    )


def _aggregate_tuple_metrics(
    gold_by_sentence: list[list[dict[str, Any]]],
    predicted_by_sentence: list[list[dict[str, Any]]],
) -> dict[str, int | float]:
    """Aggregate exact tuple counts per sentence so equal offsets do not cross-match."""
    if len(gold_by_sentence) != len(predicted_by_sentence) or not gold_by_sentence:
        raise ValueError("Gold and predicted sentence rows must be aligned and non-empty")
    true_positive = 0
    gold_count = 0
    predicted_count = 0
    for gold, predicted in zip(gold_by_sentence, predicted_by_sentence, strict=True):
        row_metrics = match_aspect_predictions(gold, predicted)
        true_positive += int(row_metrics["true_positive"])
        gold_count += len(gold)
        predicted_count += len(predicted)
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


def _bootstrap_tuple_metrics_ci(
    gold_by_sentence: list[list[dict[str, Any]]],
    predicted_by_sentence: list[list[dict[str, Any]]],
    *,
    resamples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, dict[str, float]]:
    """Bootstrap sentence rows for precision, recall, and F1 percentile intervals."""
    if (
        len(gold_by_sentence) != len(predicted_by_sentence)
        or not gold_by_sentence
        or resamples < 1
        or not 0 < confidence_level < 1
    ):
        raise ValueError("Bootstrap inputs must be aligned and confidence settings valid")
    rng = np.random.default_rng(seed)
    scores: dict[str, list[float]] = {name: [] for name in ("precision", "recall", "f1")}
    for sample in rng.integers(0, len(gold_by_sentence), size=(resamples, len(gold_by_sentence))):
        sampled_gold = [gold_by_sentence[int(index)] for index in sample]
        sampled_predicted = [predicted_by_sentence[int(index)] for index in sample]
        metrics = _aggregate_tuple_metrics(sampled_gold, sampled_predicted)
        for name in scores:
            scores[name].append(float(metrics[name]))
    alpha = (1 - confidence_level) / 2
    return {
        name: {
            "lower": float(np.quantile(values, alpha)),
            "upper": float(np.quantile(values, 1 - alpha)),
        }
        for name, values in scores.items()
    }


def main() -> None:
    """Run explicit end-to-end test evaluation using saved ATE and APC models."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/absa_pipeline.yaml")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    if not args.eval_test:
        parser.error("--eval-test is required to read the official SemEval test split")
    from cfip.models.transformer import apply_overrides

    config = apply_overrides(load_yaml(args.config), args.override)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    pipeline = ABSAPipeline(
        config["ate_model_dir"],
        config["apc_model_dir"],
        ate_max_length=int(config["ate_max_length"]),
        apc_max_length=int(config["apc_max_length"]),
        ate_batch_size=int(config["inference"]["ate_batch_size"]),
        apc_batch_size=int(config["inference"]["apc_batch_size"]),
    )
    metrics = evaluate_end_to_end(
        pipeline,
        config["data"]["test_path"],
        output_dir=config["model_run_output_dir"],
        bootstrap_resamples=int(config["evaluation"]["bootstrap_resamples"]),
        seed=int(config["seed"]),
        confidence_level=float(config["evaluation"]["confidence_level"]),
    )
    import mlflow

    mlflow.set_tracking_uri(
        get_config_value(config, "mlflow.tracking_uri", context="ABSA pipeline config")
    )
    mlflow.set_experiment(
        get_config_value(config, "mlflow.experiment", context="ABSA pipeline config")
    )
    run_name = get_config_value(config, "mlflow.run_name", context="ABSA pipeline config")
    with mlflow.start_run(run_name=f"{run_name}-end-to-end-test"):
        mlflow.log_metrics(
            {
                f"{domain}_{metric}": float(value)
                for domain, domain_metrics in metrics.items()
                if isinstance(domain_metrics, dict)
                for metric, value in domain_metrics.items()
                if isinstance(value, (int, float))
            }
        )
        mlflow.log_artifact(str(Path(config["model_run_output_dir"]) / "metrics_test.json"))
        mlflow.log_artifact(
            str(Path(config["model_run_output_dir"]) / "end_to_end_metrics_test.json")
        )
        mlflow.set_tags({"phase": "2B", "evaluation": "end-to-end-test"})


if __name__ == "__main__":
    main()
