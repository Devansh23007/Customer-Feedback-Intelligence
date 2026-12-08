"""Compare raw, stemmed, and lemmatized baseline text preprocessing."""

from __future__ import annotations

import argparse
import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from cfip.evaluation.metrics import classification_metrics
from cfip.models.baseline import LABELS, _git_sha, _split_hash, eligible_rows
from cfip.utils.config import load_yaml
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"\b\w+\b|[^\w\s]", flags=re.UNICODE)


def stem_texts(texts: Any) -> list[str]:
    """Stem whitespace-independent tokens using NLTK Snowball without corpus data."""
    try:
        from nltk.stem import SnowballStemmer
    except ImportError as error:
        raise RuntimeError("NLTK is required for the stemmed preprocessing variant") from error
    stemmer = SnowballStemmer("english")
    return [
        " ".join(stemmer.stem(token) for token in TOKEN_RE.findall(str(text))) for text in texts
    ]


@lru_cache(maxsize=1)
def _load_spacy(model_name: str) -> Any:
    """Load the configured spaCy model without downloading it."""
    import spacy

    return spacy.load(model_name, disable=["parser", "ner"])


def lemmatize_texts(texts: Any, *, model_name: str) -> list[str]:
    """Lemmatize a batch with spaCy nlp.pipe and parser/NER disabled."""
    try:
        nlp = _load_spacy(model_name)
    except (OSError, ImportError) as error:
        raise RuntimeError(
            f"spaCy model {model_name!r} is not installed; skipping lemma variant"
        ) from error
    return [" ".join(token.lemma_ for token in doc) for doc in nlp.pipe(map(str, texts))]


def _pipeline(
    config: dict[str, Any],
    *,
    preprocessing: str,
    c_value: float,
) -> Pipeline:
    """Build a preprocessing and TF-IDF classifier pipeline."""
    steps = []
    if preprocessing == "stemmed":
        steps.append(("preprocess", FunctionTransformer(stem_texts, validate=False)))
    elif preprocessing == "lemmatized":
        model_name = str(config["preprocessing_study"]["spacy_model"])
        steps.append(
            (
                "preprocess",
                FunctionTransformer(
                    lemmatize_texts,
                    validate=False,
                    kw_args={"model_name": model_name},
                ),
            )
        )
    vectorizer = config["model"]["tfidf"]
    steps.extend(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=tuple(int(value) for value in vectorizer["ngram_range"]),
                    min_df=int(vectorizer["min_df"]),
                    sublinear_tf=bool(vectorizer["sublinear_tf"]),
                    max_features=int(vectorizer["max_features"]),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    class_weight=config["model"]["class_weight"],
                    max_iter=int(config["model"]["logistic_regression"]["max_iter"]),
                    random_state=int(config["seed"]),
                ),
            ),
        ]
    )
    return Pipeline(steps)


def _markdown_table(results: list[dict[str, Any]]) -> str:
    """Format the comparison without requiring an additional table package."""
    headings = ["Variant", "Train rows", "Validation rows", "Accuracy", "Macro-F1", "95% CI"]
    lines = ["| " + " | ".join(headings) + " |", "|---|---:|---:|---:|---:|---|"]
    for row in results:
        lines.append(
            f"| {row['variant']} | {row['train_rows']} | {row['validation_rows']} | "
            f"{row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}] |"
        )
    return "\n".join(lines)


def run_study(config_path: str | Path) -> list[dict[str, Any]]:
    """Run the configured 50k-train-sample comparison against full validation."""
    config = load_yaml(config_path)
    set_seed(int(config["seed"]))
    train = eligible_rows(pd.read_parquet(config["data"]["train_path"]), expected_split="train")
    validation = eligible_rows(pd.read_parquet(config["data"]["val_path"]), expected_split="val")
    sample_size = int(config["preprocessing_study"]["sample_size"])
    if len(train) < sample_size:
        raise ValueError(f"Need {sample_size} eligible train rows; found {len(train)}")
    sample, _remainder = train_test_split(
        train,
        train_size=sample_size,
        stratify=train["label"],
        random_state=int(config["seed"]),
    )
    best_params_path = (
        Path(config["training"]["model_dir"]) / "logistic_regression_best_params.json"
    )
    if not best_params_path.exists():
        raise FileNotFoundError(
            "Run baseline tuning first; selected LogisticRegression C is recorded in "
            f"{best_params_path}"
        )
    c_value = float(json.loads(best_params_path.read_text(encoding="utf-8"))["C"])
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{config['mlflow']['experiment']}-preprocessing")
    variants = ["raw", "stemmed"]
    model_name = str(config["preprocessing_study"]["spacy_model"])
    try:
        _load_spacy(model_name)
    except (OSError, ImportError):
        LOGGER.info(
            "spaCy model %s is missing; skipping lemmatized variant without downloading", model_name
        )
    else:
        variants.append("lemmatized")

    results = []
    for variant in variants:
        pipeline = _pipeline(config, preprocessing=variant, c_value=c_value)
        pipeline.fit(sample["text"], sample["label"])
        predictions = pipeline.predict(validation["text"])
        metrics = classification_metrics(
            validation["label"],
            predictions,
            labels=LABELS,
            resamples=int(config["training"]["bootstrap_resamples"]),
            seed=int(config["seed"]),
            confidence_level=float(config["training"]["confidence_level"]),
        )
        result = {
            "variant": variant,
            "train_rows": len(sample),
            "validation_rows": len(validation),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "ci_lower": metrics["macro_f1_ci_lower"],
            "ci_upper": metrics["macro_f1_ci_upper"],
        }
        results.append(result)
        run_name = f"preprocessing-{variant}-sample{len(sample)}-C{c_value:g}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "preprocessing": variant,
                    "C": c_value,
                    "seed": int(config["seed"]),
                    "train_sample_size": len(sample),
                    "validation_size": len(validation),
                }
            )
            mlflow.log_metrics(
                {
                    "val_accuracy": metrics["accuracy"],
                    "val_macro_f1": metrics["macro_f1"],
                    "val_macro_f1_ci_lower": metrics["macro_f1_ci_lower"],
                    "val_macro_f1_ci_upper": metrics["macro_f1_ci_upper"],
                }
            )
            mlflow.log_dict(config, "config.json")
            mlflow.log_dict(metrics["classification_report"], "classification_report.json")
            mlflow.log_dict(
                {"labels": LABELS, "matrix": metrics["confusion_matrix"].tolist()},
                "confusion_matrix.json",
            )
            mlflow.set_tags(
                {
                    "git_sha": _git_sha(),
                    "split_hash": _split_hash(config["data"]["split_hash_path"]),
                    "phase": "1B",
                    "study": "preprocessing",
                }
            )
    result_path = Path(config["preprocessing_study"]["results_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        "# Preprocessing comparison\n\n"
        f"Training uses a seeded stratified sample of {len(sample):,} rows; validation uses all "
        f"{len(validation):,} eligible rows. The same LogisticRegression C={c_value:g} is used "
        "for each variant.\n\n" + _markdown_table(results) + "\n",
        encoding="utf-8",
    )
    LOGGER.info(
        "Compared variants on %s seeded stratified TRAIN rows and the full %s-row VAL set; "
        "wrote %s",
        len(sample),
        len(validation),
        result_path,
    )
    return results


def main() -> None:
    """Run the preprocessing comparison from the baseline YAML config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sentiment_baseline.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_study(args.config)


if __name__ == "__main__":
    main()
