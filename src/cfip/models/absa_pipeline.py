"""End-to-end ATE then APC inference for aspect-polarity tuples."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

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
        ate_batch = self.ate_tokenizer.pad(encoded_rows, padding=True, return_tensors="pt")
        ate_inputs = {key: value.to(self.device) for key, value in ate_batch.items()}
        with self.torch.no_grad():
            token_predictions = self.ate_model(**ate_inputs).logits.argmax(dim=-1).cpu().tolist()
        extracted: list[list[dict[str, Any]]] = []
        pairs: list[tuple[int, dict[str, Any]]] = []
        for row_index, tags in enumerate(token_predictions):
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
            padding=True,
            return_tensors="pt",
        )
        apc_inputs = {key: value.to(self.device) for key, value in apc_encoded.items()}
        with self.torch.no_grad():
            probabilities = (
                self.torch.softmax(self.apc_model(**apc_inputs).logits, dim=-1).cpu().tolist()
            )
        results: list[list[dict[str, Any]]] = [[] for _text in texts]
        for (row_index, aspect), values in zip(pairs, probabilities, strict=True):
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
    pipeline: ABSAPipeline, test_path: str | Path, *, output_dir: str | Path
) -> dict[str, Any]:
    """Evaluate exact (term span AND polarity) tuples on official SemEval TEST."""
    rows = pd.read_parquet(test_path).to_dict(orient="records")
    all_gold: list[dict[str, Any]] = []
    all_predicted: list[dict[str, Any]] = []
    per_domain: dict[str, list[dict[str, Any]]] = {}
    per_domain_pred: dict[str, list[dict[str, Any]]] = {}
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
            all_gold.extend(gold)
            all_predicted.extend(predicted)
            domain = str(row["domain"])
            per_domain.setdefault(domain, []).extend(gold)
            per_domain_pred.setdefault(domain, []).extend(predicted)
    metrics: dict[str, Any] = {
        "note": (
            "A pair is correct only when the character span and polarity both match exactly; "
            "stricter than ATE and APC evaluated separately."
        ),
        "combined": match_aspect_predictions(all_gold, all_predicted),
        "per_domain": {
            domain: match_aspect_predictions(per_domain[domain], per_domain_pred[domain])
            for domain in sorted(per_domain)
        },
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "end_to_end_metrics_test.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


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
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pipeline = ABSAPipeline(
        config["ate_model_dir"],
        config["apc_model_dir"],
        ate_max_length=int(config["ate_max_length"]),
        apc_max_length=int(config["apc_max_length"]),
    )
    metrics = evaluate_end_to_end(
        pipeline, config["data"]["test_path"], output_dir=config["output_dir"]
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
        mlflow.log_artifact(str(Path(config["output_dir"]) / "end_to_end_metrics_test.json"))
        mlflow.set_tags({"phase": "2B", "evaluation": "end-to-end-test"})


if __name__ == "__main__":
    main()
