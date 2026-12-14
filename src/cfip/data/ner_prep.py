"""Prepare review-only weak NER annotations and convert Label Studio exports."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import atomic_write, write_csv_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
ENTITY_LABELS = ("PRODUCT", "BRAND", "FEATURE")


def sample_ner_reviews(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    *,
    gold_review_ids: set[str],
    categories: list[str],
    sample_size: int,
    min_tokens: int,
    max_tokens: int,
    seed: int,
) -> pd.DataFrame:
    """Sample an exact balanced set from sentiment TRAIN and VAL exports only."""
    required = {"review_id", "category", "text"}
    for name, frame, expected_split in (
        ("train", train_frame, "train"),
        ("val", val_frame, "val"),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"NER {name} export missing columns: {', '.join(sorted(missing))}")
        if "split" in frame and not frame["split"].eq(expected_split).all():
            raise ValueError(f"NER {name} input must contain only split='{expected_split}' rows")
    if not set(train_frame["review_id"]).isdisjoint(set(val_frame["review_id"])):
        raise ValueError("NER train and val exports contain overlapping review_id values")
    if len(categories) != len(set(categories)) or not categories:
        raise ValueError("NER categories must be a non-empty list of unique values")
    if sample_size < 1 or sample_size % len(categories) != 0:
        raise ValueError("NER sample_size must be positive and evenly divisible by categories")
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError("NER token length bounds are invalid")

    candidates = pd.concat([train_frame, val_frame], ignore_index=True)
    candidates = candidates.drop_duplicates("review_id", keep="first").copy()
    candidates = candidates.loc[~candidates["review_id"].astype(str).isin(gold_review_ids)]
    lengths = candidates["text"].fillna("").astype(str).str.split().str.len()
    candidates = candidates.loc[lengths.between(min_tokens, max_tokens)].copy()
    per_category = sample_size // len(categories)
    generator = np.random.default_rng(seed)
    selected_indices: list[int] = []
    for category in categories:
        category_indices = candidates.index[candidates["category"].eq(category)].to_numpy()
        if len(category_indices) < per_category:
            raise ValueError(
                f"Cannot sample {per_category} NER reviews for {category!r}; "
                f"only {len(category_indices)} eligible TRAIN/VAL reviews remain"
            )
        selected_indices.extend(
            generator.choice(category_indices, size=per_category, replace=False).tolist()
        )
    generator.shuffle(selected_indices)
    sampled = candidates.loc[selected_indices].reset_index(drop=True).copy()
    if sampled["review_id"].duplicated().any():
        raise ValueError("NER sample contains duplicate review_id values")
    return sampled


def _feature_spans(text: str, terms: list[str]) -> list[dict[str, Any]]:
    """Find exact source-text offsets for aspect terms and discard overlapping spans."""
    candidates: dict[tuple[int, int], str] = {}
    for term in terms:
        value = term.strip()
        if not value:
            continue
        for match in re.finditer(re.escape(value), text, flags=re.IGNORECASE):
            candidates[(match.start(), match.end())] = text[match.start() : match.end()]
    ordered = sorted(candidates, key=lambda span: (span[0], -(span[1] - span[0]), span[1]))
    kept: list[dict[str, Any]] = []
    last_end = -1
    for start, end in ordered:
        if start < last_end:
            continue
        kept.append(
            {
                "start": start,
                "end": end,
                "text": text[start:end],
                "label": "FEATURE",
                "source": "weak",
            }
        )
        last_end = end
    return kept


def _is_sentence_start(text: str, start: int) -> bool:
    """Return whether a token begins a sentence based on simple punctuation boundaries."""
    prefix = text[:start]
    boundary = max(prefix.rfind(character) for character in ".!?\n")
    between = prefix[boundary + 1 :]
    return not between.strip(" \t\r\n\"'“”‘’()[]{}")


def _capitalized_heuristics(text: str, stopwords: set[str]) -> list[dict[str, Any]]:
    """Mark internal capitalized singleton tokens as BRAND and sequences as PRODUCT."""
    tokens = list(re.finditer(r"[^\W\d_]+", text, flags=re.UNICODE))
    groups: list[list[Any]] = []
    current: list[Any] = []
    for token in tokens:
        value = token.group()
        eligible = value[0].isupper() and value.lower() not in stopwords
        adjacent = bool(current) and text[current[-1].end() : token.start()].isspace()
        if not eligible or (current and not adjacent):
            if current:
                groups.append(current)
            current = []
        if eligible:
            current.append(token)
    if current:
        groups.append(current)

    spans: list[dict[str, Any]] = []
    for group in groups:
        start, end = group[0].start(), group[-1].end()
        if _is_sentence_start(text, start):
            continue
        label = "PRODUCT" if len(group) > 1 else "BRAND"
        spans.append(
            {"start": start, "end": end, "text": text[start:end], "label": label, "source": "weak"}
        )
    return spans


def weak_annotate_review(
    text: str,
    aspect_terms: list[str],
    *,
    stopwords: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Combine exact ABSA FEATURE spans and capitalized-token weak candidates."""
    features = _feature_spans(text, aspect_terms)
    feature_intervals = [(item["start"], item["end"]) for item in features]
    effective_stopwords = stopwords if stopwords is not None else set(ENGLISH_STOP_WORDS)
    candidates = [
        item
        for item in _capitalized_heuristics(text, effective_stopwords)
        if not any(item["start"] < end and start < item["end"] for start, end in feature_intervals)
    ]
    return sorted(
        features + candidates, key=lambda item: (item["start"], item["end"], item["label"])
    )


def build_label_studio_tasks(
    reviews: pd.DataFrame,
    aspects: pd.DataFrame,
    *,
    stopwords: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build Label Studio task JSON with editable weak predictions."""
    aspect_columns = {"review_id", "term"}
    missing = aspect_columns.difference(aspects.columns)
    if missing:
        raise ValueError(f"NER aspect table missing columns: {', '.join(sorted(missing))}")
    terms_by_review = aspects.groupby("review_id")["term"].apply(list).to_dict()
    tasks: list[dict[str, Any]] = []
    for review in reviews.itertuples(index=False):
        review_id = str(review.review_id)
        text = str(review.text)
        weak_spans = weak_annotate_review(
            text,
            [str(term) for term in terms_by_review.get(review.review_id, [])],
            stopwords=stopwords,
        )
        results = [
            {
                "id": f"weak-{index}",
                "from_name": "label",
                "to_name": "text",
                "type": "labels",
                "value": {
                    "start": span["start"],
                    "end": span["end"],
                    "text": span["text"],
                    "labels": [span["label"]],
                },
                "meta": {"source": "weak"},
            }
            for index, span in enumerate(weak_spans)
        ]
        tasks.append(
            {
                "data": {
                    "review_id": review_id,
                    "category": str(review.category),
                    "text": text,
                },
                "predictions": [{"model_version": "cfip-weak-rules", "result": results}],
            }
        )
    return tasks


def split_annotation_tasks(
    tasks: list[dict[str, Any]], *, split_sizes: dict[str, int], seed: int
) -> dict[str, list[dict[str, Any]]]:
    """Split annotated tasks by review_id with deterministic, disjoint partitions."""
    required_splits = {"train", "dev", "test"}
    if set(split_sizes) != required_splits or any(size < 0 for size in split_sizes.values()):
        raise ValueError("NER split_sizes must define non-negative train, dev, and test counts")
    review_ids = [str(task.get("data", {}).get("review_id", "")) for task in tasks]
    if any(not review_id for review_id in review_ids) or len(review_ids) != len(set(review_ids)):
        raise ValueError("Label Studio tasks must have unique, non-empty review_id values")
    if sum(split_sizes.values()) != len(tasks):
        raise ValueError(
            f"NER split sizes total {sum(split_sizes.values())}, "
            f"but export contains {len(tasks)} reviews"
        )
    shuffled_ids = sorted(review_ids)
    random.Random(seed).shuffle(shuffled_ids)
    assigned: dict[str, str] = {}
    offset = 0
    for split, count in split_sizes.items():
        for review_id in shuffled_ids[offset : offset + count]:
            assigned[review_id] = split
        offset += count
    splits = {
        split: [task for task in tasks if assigned[str(task["data"]["review_id"])] == split]
        for split in split_sizes
    }
    validate_split_disjointness(splits)
    return splits


def validate_split_disjointness(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Raise if a review_id appears in more than one annotation split."""
    owners: dict[str, str] = {}
    for split, tasks in splits.items():
        for task in tasks:
            review_id = str(task["data"]["review_id"])
            if review_id in owners:
                raise ValueError(
                    f"NER review_id {review_id!r} appears in both "
                    f"{owners[review_id]!r} and {split!r}"
                )
            owners[review_id] = split


def _parse_task_entities(task: dict[str, Any]) -> tuple[str, str, list[tuple[int, int, str]]]:
    """Read one completed Label Studio task and validate text/entity offsets."""
    data = task.get("data", {})
    review_id = str(data.get("review_id", ""))
    text = str(data.get("text", ""))
    if not review_id:
        raise ValueError("Label Studio task is missing data.review_id")
    annotations = [item for item in task.get("annotations", []) if not item.get("was_cancelled")]
    if len(annotations) != 1:
        raise ValueError(f"Expected one completed annotation for review_id {review_id!r}")
    entities: set[tuple[int, int, str]] = set()
    for result in annotations[0].get("result", []):
        if result.get("type") != "labels" or result.get("from_name") != "label":
            continue
        value = result.get("value", {})
        labels = value.get("labels", [])
        if len(labels) != 1 or labels[0] not in ENTITY_LABELS:
            raise ValueError(f"Invalid NER label for review_id {review_id!r}: {labels!r}")
        start, end = int(value["start"]), int(value["end"])
        if start < 0 or end <= start or end > len(text):
            raise ValueError(f"Invalid entity offsets for review_id {review_id!r}: {start}:{end}")
        if "text" in value and value["text"] != text[start:end]:
            raise ValueError(f"Entity text does not match offsets for review_id {review_id!r}")
        entities.add((start, end, str(labels[0])))
    ordered = sorted(entities)
    previous_end = -1
    for start, end, _ in ordered:
        if start < previous_end:
            raise ValueError(f"Overlapping NER entities for review_id {review_id!r}")
        previous_end = end
    return review_id, text, ordered


def convert_label_studio_export(
    tasks: list[dict[str, Any]],
    *,
    split_sizes: dict[str, int],
    seed: int,
    nlp: Any,
) -> tuple[dict[str, bytes], dict[str, Any], pd.DataFrame]:
    """Convert a Label Studio export to spaCy DocBin bytes, counts, and manifest."""
    spacy = importlib.import_module("spacy")
    splits = split_annotation_tasks(tasks, split_sizes=split_sizes, seed=seed)
    docbin_bytes: dict[str, bytes] = {}
    card: dict[str, Any] = {"splits": {}}
    manifest_rows: list[dict[str, str]] = []
    for split, split_tasks in splits.items():
        doc_bin = spacy.tokens.DocBin(store_user_data=True)
        counts: Counter[str] = Counter()
        for task in split_tasks:
            review_id, text, entities = _parse_task_entities(task)
            doc = nlp.make_doc(text)
            doc.user_data["review_id"] = review_id
            spans = []
            for start, end, label in entities:
                span = doc.char_span(start, end, label=label, alignment_mode="strict")
                if span is None:
                    raise ValueError(
                        f"Entity offsets do not align to spaCy tokens for review_id {review_id!r}: "
                        f"{start}:{end}"
                    )
                spans.append(span)
                counts[label] += 1
            doc.ents = spans
            doc_bin.add(doc)
            manifest_rows.append({"review_id": review_id, "split": split})
        docbin_bytes[split] = doc_bin.to_bytes()
        card["splits"][split] = {
            "review_count": len(split_tasks),
            "entity_counts": {label: counts[label] for label in ENTITY_LABELS},
        }
    manifest = pd.DataFrame(manifest_rows, columns=["review_id", "split"])
    return docbin_bytes, card, manifest


def entity_level_agreement(
    first_pass: list[dict[str, Any]], second_pass: list[dict[str, Any]]
) -> dict[str, int | float]:
    """Compute exact entity-level micro precision, recall, and F1 for two passes."""
    first: dict[str, tuple[str, set[tuple[int, int, str]]]] = {}
    second: dict[str, tuple[str, set[tuple[int, int, str]]]] = {}
    for destination, tasks in ((first, first_pass), (second, second_pass)):
        for task in tasks:
            review_id, text, entities = _parse_task_entities(task)
            if review_id in destination:
                raise ValueError(f"Duplicate review_id in annotation pass: {review_id!r}")
            destination[review_id] = (text, set(entities))
    if first.keys() != second.keys():
        raise ValueError("Annotation passes must contain the same review_id values")
    if any(first[key][0] != second[key][0] for key in first):
        raise ValueError("Annotation passes have different review text for a review_id")
    first_entities = {key: value[1] for key, value in first.items()}
    second_entities = {key: value[1] for key, value in second.items()}
    true_positives = sum(len(first_entities[key] & second_entities[key]) for key in first)
    first_count = sum(len(values) for values in first_entities.values())
    second_count = sum(len(values) for values in second_entities.values())
    precision = true_positives / second_count if second_count else 0.0
    recall = true_positives / first_count if first_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "review_count": len(first),
        "first_pass_entities": first_count,
        "second_pass_entities": second_count,
        "exact_true_positives": true_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _write_json_atomic(path: str | Path, value: Any) -> None:
    """Serialize JSON atomically to a configured output path."""
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"

    def write_payload(temporary: Path) -> None:
        temporary.write_text(payload, encoding="utf-8")

    atomic_write(path, write_payload)


def _load_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file from a caller-supplied path."""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _run_prepare(config: dict[str, Any]) -> None:
    """Create balanced TRAIN/VAL-only Label Studio tasks with weak predictions."""
    train = pd.read_parquet(config["data"]["train_path"])
    val = pd.read_parquet(config["data"]["val_path"])
    gold = pd.read_csv(config["data"]["sentiment_gold_path"])
    aspects = pd.read_parquet(config["data"]["aspects_path"])
    sample = config["sampling"]
    selected = sample_ner_reviews(
        train,
        val,
        gold_review_ids=set(gold["review_id"].astype(str)),
        categories=[str(category) for category in sample["categories"]],
        sample_size=int(sample["sample_size"]),
        min_tokens=int(sample["min_tokens"]),
        max_tokens=int(sample["max_tokens"]),
        seed=int(config["seed"]),
    )
    tasks = build_label_studio_tasks(selected, aspects)
    _write_json_atomic(config["data"]["label_studio_import_path"], tasks)
    LOGGER.info(
        "Wrote %s NER review tasks to %s; Label Studio config: %s",
        len(tasks),
        config["data"]["label_studio_import_path"],
        config["data"]["label_config_path"],
    )


def _run_convert(config: dict[str, Any], export_path: str | None) -> None:
    """Convert a completed Label Studio JSON export to spaCy DocBins and a card."""
    path = export_path or config["data"]["label_studio_export_path"]
    tasks = _load_json(path)
    if not isinstance(tasks, list):
        raise ValueError("Label Studio export root must be a JSON list")
    spacy = importlib.import_module("spacy")
    docbins, card, manifest = convert_label_studio_export(
        tasks,
        split_sizes={key: int(value) for key, value in config["splits"].items()},
        seed=int(config["seed"]),
        nlp=spacy.blank("en"),
    )
    for split, contents in docbins.items():

        def write_docbin(temporary: Path, payload: bytes = contents) -> None:
            temporary.write_bytes(payload)

        atomic_write(config["data"]["docbin_paths"][split], write_docbin)
    _write_json_atomic(config["data"]["data_card_path"], card)
    write_csv_atomic(manifest, config["data"]["split_manifest_path"], index=False)
    LOGGER.info("Wrote NER DocBins and data card from %s", path)


def _run_agreement(config: dict[str, Any], first_path: str, second_path: str) -> None:
    """Compare two completed Label Studio passes and save exact-span agreement."""
    first, second = _load_json(first_path), _load_json(second_path)
    if not isinstance(first, list) or not isinstance(second, list):
        raise ValueError("Both Label Studio exports must have a JSON list at the root")
    agreement = entity_level_agreement(first, second)
    _write_json_atomic(config["data"]["agreement_output_path"], agreement)
    LOGGER.info("NER annotation agreement: %s", json.dumps(agreement, sort_keys=True))


def main() -> None:
    """Prepare Label Studio tasks, convert exports, or compare annotation passes."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/ner_prep.yaml")
    parser.add_argument("--mode", choices=("prepare", "convert", "agreement"), default="prepare")
    parser.add_argument("--label-studio-export")
    parser.add_argument("--first-pass")
    parser.add_argument("--second-pass")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_yaml(args.config)
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(config, args.override)
    set_seed(int(config["seed"]))
    if args.mode == "prepare":
        _run_prepare(config)
    elif args.mode == "convert":
        _run_convert(config, args.label_studio_export)
    else:
        if not args.first_pass or not args.second_pass:
            parser.error("--mode agreement requires --first-pass and --second-pass")
        _run_agreement(config, args.first_pass, args.second_pass)


if __name__ == "__main__":
    main()
