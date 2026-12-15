"""Prepare review-only weak NER annotations and convert Label Studio exports."""

from __future__ import annotations

import argparse
import copy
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
    tasks: list[dict[str, Any]],
    *,
    split_sizes: dict[str, int],
    seed: int,
    minimum_reviews_for_full_test: int = 150,
) -> dict[str, list[dict[str, Any]]]:
    """Assign test reviews first, then split remaining review IDs 3:1 into train and dev."""
    required_splits = {"train", "dev", "test"}
    if set(split_sizes) != required_splits or any(size < 0 for size in split_sizes.values()):
        raise ValueError("NER split_sizes must define non-negative train, dev, and test counts")
    if split_sizes["train"] + split_sizes["dev"] == 0:
        raise ValueError("NER train and dev split sizes cannot both be zero")
    if split_sizes["train"] != 3 * split_sizes["dev"]:
        raise ValueError("NER train and dev split sizes must specify a 3:1 ratio")
    review_ids = [str(task.get("data", {}).get("review_id", "")) for task in tasks]
    if any(not review_id for review_id in review_ids) or len(review_ids) != len(set(review_ids)):
        raise ValueError("Label Studio tasks must have unique, non-empty review_id values")
    shuffled_ids = sorted(review_ids)
    random.Random(seed).shuffle(shuffled_ids)
    if len(shuffled_ids) < minimum_reviews_for_full_test and shuffled_ids:
        reduced_test_count = max(1, (2 * len(shuffled_ids)) // 3)
        test_count = min(split_sizes["test"], reduced_test_count)
    else:
        test_count = min(split_sizes["test"], len(shuffled_ids))
    remaining_ids = shuffled_ids[test_count:]
    train_fraction = split_sizes["train"] / (split_sizes["train"] + split_sizes["dev"])
    train_count = int(len(remaining_ids) * train_fraction)
    assigned: dict[str, str] = {}
    for review_id in shuffled_ids[:test_count]:
        assigned[review_id] = "test"
    for review_id in remaining_ids[:train_count]:
        assigned[review_id] = "train"
    for review_id in remaining_ids[train_count:]:
        assigned[review_id] = "dev"
    splits = {
        split: [task for task in tasks if assigned[str(task["data"]["review_id"])] == split]
        for split in ("test", "train", "dev")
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


def _submitted_annotations(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Return non-cancelled human annotations, excluding predictions and drafts."""
    annotations = task.get("annotations")
    if not isinstance(annotations, list):
        return []
    return [
        annotation
        for annotation in annotations
        if isinstance(annotation, dict) and not annotation.get("was_cancelled", False)
    ]


def _task_status(task: dict[str, Any]) -> str:
    """Classify export tasks as completed, skipped, or ignored."""
    annotations = task.get("annotations")
    if task.get("was_cancelled", False):
        return "skipped"
    if _submitted_annotations(task):
        return "completed"
    if isinstance(annotations, list) and any(
        isinstance(annotation, dict) and annotation.get("was_cancelled", False)
        for annotation in annotations
    ):
        return "skipped"
    return "ignored"


def _annotation_for_task(task: dict[str, Any]) -> dict[str, Any]:
    """Select the most recent non-cancelled human annotation for a task."""
    annotations = _submitted_annotations(task)
    review_id = str(task.get("data", {}).get("review_id", ""))
    if not annotations:
        raise ValueError(f"Expected a submitted annotation for review_id {review_id!r}")
    if len(annotations) == 1:
        return annotations[0]

    def timestamp_key(item: tuple[int, dict[str, Any]]) -> tuple[bool, int, int]:
        index, annotation = item
        timestamp = annotation.get("updated_at") or annotation.get("created_at")
        parsed = pd.to_datetime(timestamp, utc=True, errors="coerce")
        has_timestamp = not pd.isna(parsed)
        timestamp_value = int(parsed.value) if has_timestamp else -1
        return has_timestamp, timestamp_value, index

    selected = max(enumerate(annotations), key=timestamp_key)[1]
    LOGGER.warning(
        "Task %s has %d submitted annotations; using the most recent",
        review_id or task.get("id", "unknown"),
        len(annotations),
    )
    return selected


def _result_signature(result: dict[str, Any]) -> tuple[int, int, str, str]:
    """Return identity fields used to compare an annotation with its weak suggestion."""
    value = result.get("value", {})
    labels = value.get("labels", [])
    label = str(labels[0]) if len(labels) == 1 else ""
    return int(value.get("start", -1)), int(value.get("end", -1)), str(value.get("text", "")), label


def _weak_preannotation_index(
    tasks: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Index Label Studio import pre-annotations by review ID and fallback task ID."""
    by_review_id: dict[str, dict[str, Any]] = {}
    by_task_id: dict[str, dict[str, Any]] = {}
    for task in tasks:
        if not isinstance(task, dict):
            continue
        data = task.get("data")
        if isinstance(data, dict) and data.get("review_id") is not None:
            by_review_id.setdefault(str(data["review_id"]), task)
        if task.get("id") is not None:
            by_task_id.setdefault(str(task["id"]), task)
    return by_review_id, by_task_id


def _match_weak_preannotation(
    task: dict[str, Any],
    *,
    by_review_id: dict[str, dict[str, Any]],
    by_task_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    """Match by data.review_id first, then by Label Studio task ID."""
    data = task.get("data")
    review_id = data.get("review_id") if isinstance(data, dict) else None
    if review_id is not None and str(review_id) in by_review_id:
        return by_review_id[str(review_id)], "data.review_id"
    task_id = task.get("id")
    if task_id is not None and str(task_id) in by_task_id:
        return by_task_id[str(task_id)], "task.id"
    return None, "unmatched"


def _weak_preannotation_signatures(task: dict[str, Any] | None) -> set[tuple[int, int, str, str]]:
    """Extract weak label spans from an import task without trusting export predictions."""
    if task is None:
        return set()
    predictions = task.get("predictions")
    if not isinstance(predictions, list):
        return set()
    signatures: set[tuple[int, int, str, str]] = set()
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        results = prediction.get("result")
        if not isinstance(results, list):
            continue
        for result in results:
            if (
                not isinstance(result, dict)
                or result.get("type") != "labels"
                or result.get("from_name") != "label"
            ):
                continue
            signature = _result_signature(result)
            if signature[3] in ENTITY_LABELS and signature[0] >= 0 and signature[1] > signature[0]:
                signatures.add(signature)
    return signatures


def _weak_unchanged_counts(
    entities: list[tuple[int, int, str]],
    text: str,
    weak_signatures: set[tuple[int, int, str, str]],
) -> Counter[str]:
    """Count human entities exactly matching imported weak pre-annotations."""
    return Counter(
        label
        for start, end, label in entities
        if (start, end, text[start:end], label) in weak_signatures
    )


def _alignment_context(text: str, start: int, end: int, window: int) -> str:
    """Return source text around an annotation without changing its characters."""
    return text[max(0, start - window) : min(len(text), end + window)]


def _alignment_event(
    *,
    review_id: str,
    label: str,
    text: str,
    original_start: int,
    original_end: int,
    action: str,
    before_text: str,
    after_text: str,
    repaired_start: int | None = None,
    repaired_end: int | None = None,
    context_chars: int,
) -> dict[str, Any]:
    """Build an alignment-report row using original source offsets and text."""
    return {
        "review_id": review_id,
        "label": label,
        "start": original_start,
        "end": original_end,
        "span_text": text[original_start:original_end],
        "nearby_context": _alignment_context(text, original_start, original_end, context_chars),
        "action": action,
        "before_text": before_text,
        "after_text": after_text,
        "repaired_start": repaired_start,
        "repaired_end": repaired_end,
    }


def _align_entity_span(
    doc: Any,
    text: str,
    *,
    review_id: str,
    start: int,
    end: int,
    label: str,
    context_chars: int,
    max_contract_trim_chars: int,
) -> tuple[Any | None, list[dict[str, Any]], Counter[str]]:
    """Trim or contract an entity only within the configured character difference."""
    original_text = text[start:end]
    exact_span = doc.char_span(start, end, label=label, alignment_mode="strict")
    if exact_span is not None:
        return exact_span, [], Counter()

    events: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    current_start, current_end = start, end
    before_trim = text[current_start:current_end]
    leading_trim = len(before_trim) - len(before_trim.lstrip())
    trimmed_length = len(before_trim.rstrip())
    trimmed_start = current_start + leading_trim
    trimmed_end = current_start + trimmed_length
    if trimmed_start != current_start or trimmed_end != current_end:
        current_start, current_end = trimmed_start, trimmed_end
        events.append(
            _alignment_event(
                review_id=review_id,
                label=label,
                text=text,
                original_start=start,
                original_end=end,
                action="trimmed_whitespace",
                before_text=before_trim,
                after_text=text[current_start:current_end],
                repaired_start=current_start,
                repaired_end=current_end,
                context_chars=context_chars,
            )
        )
        action_counts["trimmed"] += 1
        trimmed_span = (
            doc.char_span(current_start, current_end, label=label, alignment_mode="strict")
            if current_end > current_start
            else None
        )
        if trimmed_span is not None:
            return trimmed_span, events, action_counts

    contracted = (
        doc.char_span(current_start, current_end, label=label, alignment_mode="contract")
        if current_end > current_start
        else None
    )
    if contracted is not None and contracted.start_char < contracted.end_char:
        changed_chars = abs(contracted.start_char - start) + abs(end - contracted.end_char)
        if changed_chars <= max_contract_trim_chars:
            before_contract = text[current_start:current_end]
            after_contract = text[contracted.start_char : contracted.end_char]
            if contracted.start_char != current_start or contracted.end_char != current_end:
                events.append(
                    _alignment_event(
                        review_id=review_id,
                        label=label,
                        text=text,
                        original_start=start,
                        original_end=end,
                        action="snapped_contract",
                        before_text=before_contract,
                        after_text=after_contract,
                        repaired_start=contracted.start_char,
                        repaired_end=contracted.end_char,
                        context_chars=context_chars,
                    )
                )
                action_counts["snapped"] += 1
            return contracted, events, action_counts

    candidate_text = (
        text[contracted.start_char : contracted.end_char] if contracted is not None else ""
    )
    events.append(
        _alignment_event(
            review_id=review_id,
            label=label,
            text=text,
            original_start=start,
            original_end=end,
            action="dropped_unresolved",
            before_text=original_text,
            after_text=candidate_text,
            context_chars=context_chars,
        )
    )
    action_counts["dropped"] += 1
    return None, events, action_counts


def _parse_task_entities(
    task: dict[str, Any],
    annotation: dict[str, Any] | None = None,
) -> tuple[str, str, list[tuple[int, int, str]]]:
    """Read submitted human annotations only and validate text/entity offsets."""
    data = task.get("data", {})
    review_id = str(data.get("review_id", ""))
    text = str(data.get("text", ""))
    if not review_id:
        raise ValueError("Label Studio task is missing data.review_id")
    annotation = annotation or _annotation_for_task(task)
    entities: set[tuple[int, int, str]] = set()
    for result in annotation.get("result", []):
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
    minimum_test_entities_per_label: int,
    minimum_reviews_for_full_test: int = 150,
    alignment_context_chars: int = 30,
    alignment_max_contract_trim_chars: int = 2,
    seed: int,
    nlp: Any,
    weak_preannotation_tasks: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, bytes], dict[str, Any], pd.DataFrame, dict[str, int], pd.DataFrame]:
    """Convert submitted annotations to DocBins, counts, card, and split manifest."""
    spacy = importlib.import_module("spacy")
    statuses = Counter(_task_status(task) for task in tasks)
    completed_tasks = [task for task in tasks if _task_status(task) == "completed"]
    splits = split_annotation_tasks(
        completed_tasks,
        split_sizes=split_sizes,
        seed=seed,
        minimum_reviews_for_full_test=minimum_reviews_for_full_test,
    )
    weak_by_review_id, weak_by_task_id = _weak_preannotation_index(weak_preannotation_tasks or [])
    docbin_bytes: dict[str, bytes] = {}
    card: dict[str, Any] = {
        "split_strategy": (
            "Seeded 100-review NER test set selected first; for fewer than the configured "
            "minimum completed reviews, the test set is reduced to about two thirds; "
            "remaining reviews split 3:1 into train and dev."
        ),
        "task_counts": {
            "converted": len(completed_tasks),
            "skipped": statuses["skipped"],
            "ignored": statuses["ignored"],
        },
        "tokenizer": f"spaCy blank({nlp.lang}) tokenizer",
        "offset_text_source": (
            "data.text from the Label Studio export, passed verbatim to nlp.make_doc; "
            "no whitespace, newline, or Unicode normalization"
        ),
        "alignment_policy": {
            "trim_edge_whitespace": True,
            "contract_max_character_difference": alignment_max_contract_trim_chars,
            "unresolved_entities_are_dropped_but_reviews_are_retained": True,
        },
        "splits": {},
    }
    manifest_rows: list[dict[str, str]] = []
    alignment_rows: list[dict[str, Any]] = []
    all_alignment_counts: dict[str, Any] = {}
    warnings: list[str] = []
    match_key_counts: Counter[str] = Counter()
    if len(completed_tasks) < minimum_reviews_for_full_test:
        warnings.append(
            f"Only {len(completed_tasks)} completed reviews (<{minimum_reviews_for_full_test}); "
            f"test split reduced to {len(splits['test'])} reviews."
        )
    for split, split_tasks in splits.items():
        doc_bin = spacy.tokens.DocBin(store_user_data=True)
        counts: Counter[str] = Counter()
        weak_counts: Counter[str] = Counter()
        weak_unknown_counts: Counter[str] = Counter()
        split_match_key_counts: Counter[str] = Counter()
        split_alignment_counts = {label: Counter[str]() for label in ENTITY_LABELS}
        for task in split_tasks:
            annotation = _annotation_for_task(task)
            review_id, text, entities = _parse_task_entities(task, annotation)
            weak_task, match_key = _match_weak_preannotation(
                task,
                by_review_id=weak_by_review_id,
                by_task_id=weak_by_task_id,
            )
            match_key_counts[match_key] += 1
            split_match_key_counts[match_key] += 1
            if weak_task is None:
                weak_unknown_counts.update(label for _, _, label in entities)
            else:
                weak_counts.update(
                    _weak_unchanged_counts(
                        entities, text, _weak_preannotation_signatures(weak_task)
                    )
                )
            doc = nlp.make_doc(text)
            doc.user_data["review_id"] = review_id
            spans = []
            for start, end, label in entities:
                span, span_events, action_counts = _align_entity_span(
                    doc,
                    text,
                    review_id=review_id,
                    start=start,
                    end=end,
                    label=label,
                    context_chars=alignment_context_chars,
                    max_contract_trim_chars=alignment_max_contract_trim_chars,
                )
                alignment_rows.extend(span_events)
                split_alignment_counts[label].update(action_counts)
                if span is None:
                    continue
                spans.append(span)
                counts[label] += 1
            doc.ents = spans
            doc_bin.add(doc)
            manifest_rows.append({"review_id": review_id, "split": split})
        docbin_bytes[split] = doc_bin.to_bytes()
        card["splits"][split] = {
            "review_count": len(split_tasks),
            "entity_counts": {label: counts[label] for label in ENTITY_LABELS},
            "weak_unchanged_entity_counts": {label: weak_counts[label] for label in ENTITY_LABELS},
            "weak_unchanged_entity_share": {
                label: (weak_counts[label] / counts[label] if counts[label] else 0.0)
                for label in ENTITY_LABELS
            },
            "weak_unknown_entity_counts": {
                label: weak_unknown_counts[label] for label in ENTITY_LABELS
            },
            "weak_preannotation_match_keys": {
                key: split_match_key_counts[key]
                for key in ("data.review_id", "task.id", "unmatched")
            },
        }
        all_alignment_counts[split] = {
            label: {
                action: split_alignment_counts[label][action]
                for action in ("trimmed", "snapped", "dropped")
            }
            for label in ENTITY_LABELS
        }
        if split == "test":
            low_count_labels = [
                label for label in ENTITY_LABELS if counts[label] < minimum_test_entities_per_label
            ]
            if low_count_labels:
                warnings.append(
                    "Warning: fewer than "
                    f"{minimum_test_entities_per_label} test entities for label(s): "
                    + ", ".join(low_count_labels)
                )
    manifest = pd.DataFrame(manifest_rows, columns=["review_id", "split"])
    card["warnings"] = warnings
    card["weak_preannotation_match_keys"] = {
        key: match_key_counts[key] for key in ("data.review_id", "task.id", "unmatched")
    }
    card["alignment_counts"] = all_alignment_counts
    card["alignment_dropped_total"] = sum(
        label_counts["dropped"]
        for split_counts in all_alignment_counts.values()
        for label_counts in split_counts.values()
    )
    task_counts = {status: statuses[status] for status in ("completed", "skipped", "ignored")}
    report_columns = [
        "review_id",
        "label",
        "start",
        "end",
        "span_text",
        "nearby_context",
        "action",
        "before_text",
        "after_text",
        "repaired_start",
        "repaired_end",
    ]
    alignment_report = pd.DataFrame(alignment_rows, columns=report_columns)
    return docbin_bytes, card, manifest, task_counts, alignment_report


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


def _trim_span_edges(text: str, start: int, end: int) -> tuple[int, int]:
    """Return offsets after trimming only whitespace at the edges of a span."""
    value = text[start:end]
    leading = len(value) - len(value.lstrip())
    return start + leading, start + len(value.rstrip())


def _pass_entities(
    tasks: list[dict[str, Any]], *, trim_whitespace: bool
) -> tuple[dict[str, str], dict[str, list[tuple[int, int, str]]]]:
    """Read review text and entities from submitted annotations in one pass."""
    texts: dict[str, str] = {}
    entities_by_review: dict[str, list[tuple[int, int, str]]] = {}
    for task in tasks:
        review_id, text, entities = _parse_task_entities(task)
        if review_id in texts:
            raise ValueError(f"Duplicate review_id in annotation pass: {review_id!r}")
        texts[review_id] = text
        if trim_whitespace:
            entities = [
                (*_trim_span_edges(text, start, end), label) for start, end, label in entities
            ]
        entities_by_review[review_id] = entities
    return texts, entities_by_review


def _metric_counts(true_positive: int, predicted: int, gold: int) -> dict[str, int | float]:
    """Calculate precision, recall, and F1 from entity counts."""
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": true_positive,
        "predicted": predicted,
        "gold": gold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _span_iou(left: tuple[int, int, str], right: tuple[int, int, str]) -> float:
    """Compute intersection-over-union for two character spans."""
    intersection = max(0, min(left[1], right[1]) - max(left[0], right[0]))
    union = max(left[1], right[1]) - min(left[0], right[0])
    return intersection / union if union else 0.0


def _greedy_overlap_pairs(
    first: list[tuple[int, int, str]],
    second: list[tuple[int, int, str]],
    *,
    minimum_iou: float,
    require_label_match: bool,
) -> list[tuple[int, int, float]]:
    """Greedily select highest-IoU one-to-one span pairs above the threshold."""
    candidates = [
        (iou, first_index, second_index)
        for first_index, left in enumerate(first)
        for second_index, right in enumerate(second)
        if (not require_label_match or left[2] == right[2])
        and (iou := _span_iou(left, right)) >= minimum_iou
    ]
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_first: set[int] = set()
    used_second: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for iou, first_index, second_index in candidates:
        if first_index not in used_first and second_index not in used_second:
            used_first.add(first_index)
            used_second.add(second_index)
            pairs.append((first_index, second_index, iou))
    return pairs


def _disagreement_context(
    text: str, first: tuple[int, int, str] | None, second: tuple[int, int, str] | None
) -> str:
    """Return disagreement text with 20 characters of context on either side."""
    spans = [span for span in (first, second) if span is not None]
    start = min(span[0] for span in spans)
    end = max(span[1] for span in spans)
    return text[max(0, start - 20) : min(len(text), end + 20)]


def agreement_diagnostics(
    first_pass: list[dict[str, Any]],
    second_pass: list[dict[str, Any]],
    *,
    weak_preannotation_tasks: list[dict[str, Any]] | None = None,
    minimum_iou: float = 0.5,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare passes with whitespace, span, label, and overlap diagnostics."""
    first_texts, first_raw = _pass_entities(first_pass, trim_whitespace=False)
    second_texts, second_raw = _pass_entities(second_pass, trim_whitespace=False)
    if first_texts.keys() != second_texts.keys():
        raise ValueError("Annotation passes must have identical review_id values")
    if any(first_texts[key] != second_texts[key] for key in first_texts):
        raise ValueError("Annotation passes have different review text for a review_id")
    _, first_trimmed = _pass_entities(first_pass, trim_whitespace=True)
    _, second_trimmed = _pass_entities(second_pass, trim_whitespace=True)

    def exact_metric(
        left_by_review: dict[str, list[tuple[int, int, str]]],
        right_by_review: dict[str, list[tuple[int, int, str]]],
        *,
        compare_label: bool,
    ) -> dict[str, int | float]:
        true_positive = first_total = second_total = 0
        for review_id, left in left_by_review.items():
            right = right_by_review[review_id]
            first_total += len(left)
            second_total += len(right)
            left_keys = {(start, end, label if compare_label else "") for start, end, label in left}
            right_keys = {
                (start, end, label if compare_label else "") for start, end, label in right
            }
            true_positive += len(left_keys & right_keys)
        return _metric_counts(true_positive, second_total, first_total)

    raw_exact = exact_metric(first_raw, second_raw, compare_label=True)
    trimmed_exact = exact_metric(first_trimmed, second_trimmed, compare_label=True)
    span_only = exact_metric(first_trimmed, second_trimmed, compare_label=False)
    gold_count = sum(map(len, first_trimmed.values()))
    predicted_count = sum(map(len, second_trimmed.values()))
    overlap_tp = sum(
        len(
            _greedy_overlap_pairs(
                first_trimmed[review_id],
                second_trimmed[review_id],
                minimum_iou=minimum_iou,
                require_label_match=True,
            )
        )
        for review_id in first_trimmed
    )
    per_label: dict[str, Any] = {}
    for label in ENTITY_LABELS:
        label_left = {
            review_id: [entity for entity in spans if entity[2] == label]
            for review_id, spans in first_trimmed.items()
        }
        label_right = {
            review_id: [entity for entity in spans if entity[2] == label]
            for review_id, spans in second_trimmed.items()
        }
        per_label[label] = exact_metric(label_left, label_right, compare_label=True)

    confusion = {
        left_label: {right_label: 0 for right_label in ENTITY_LABELS}
        for left_label in ENTITY_LABELS
    }
    disagreements: list[dict[str, str]] = []
    for review_id, text in first_texts.items():
        first_spans = first_trimmed[review_id]
        second_spans = second_trimmed[review_id]
        right_indices_by_span = {span: index for index, span in enumerate(second_spans)}
        exact_left = {
            index for index, span in enumerate(first_spans) if span in right_indices_by_span
        }
        exact_right = {right_indices_by_span[first_spans[index]] for index in exact_left}
        remaining_left = [index for index in range(len(first_spans)) if index not in exact_left]
        remaining_right = [index for index in range(len(second_spans)) if index not in exact_right]
        pairs = _greedy_overlap_pairs(
            [first_spans[index] for index in remaining_left],
            [second_spans[index] for index in remaining_right],
            minimum_iou=minimum_iou,
            require_label_match=False,
        )
        paired_left: set[int] = set()
        paired_right: set[int] = set()
        for left_index, right_index, _ in pairs:
            original_left, original_right = remaining_left[left_index], remaining_right[right_index]
            left_span = first_spans[original_left]
            right_span = second_spans[original_right]
            paired_left.add(original_left)
            paired_right.add(original_right)
            kind = "label_mismatch" if left_span[2] != right_span[2] else "boundary_mismatch"
            if kind == "label_mismatch":
                confusion[left_span[2]][right_span[2]] += 1
            disagreements.append(
                {
                    "review_id": review_id,
                    "pass1_span_text": text[left_span[0] : left_span[1]],
                    "pass1_label": left_span[2],
                    "pass2_span_text": text[right_span[0] : right_span[1]],
                    "pass2_label": right_span[2],
                    "type": kind,
                    "context": _disagreement_context(text, left_span, right_span),
                }
            )
        for index, span in enumerate(first_spans):
            if index not in exact_left and index not in paired_left:
                disagreements.append(
                    {
                        "review_id": review_id,
                        "pass1_span_text": text[span[0] : span[1]],
                        "pass1_label": span[2],
                        "pass2_span_text": "",
                        "pass2_label": "",
                        "type": "only_in_pass1",
                        "context": _disagreement_context(text, span, None),
                    }
                )
        for index, span in enumerate(second_spans):
            if index not in exact_right and index not in paired_right:
                disagreements.append(
                    {
                        "review_id": review_id,
                        "pass1_span_text": "",
                        "pass1_label": "",
                        "pass2_span_text": text[span[0] : span[1]],
                        "pass2_label": span[2],
                        "type": "only_in_pass2",
                        "context": _disagreement_context(text, None, span),
                    }
                )

    weak_counts: Counter[str] = Counter()
    weak_by_review, weak_by_task = _weak_preannotation_index(weak_preannotation_tasks or [])
    for task in first_pass:
        review_id = str(task.get("data", {}).get("review_id", ""))
        weak_task, _ = _match_weak_preannotation(
            task, by_review_id=weak_by_review, by_task_id=weak_by_task
        )
        text = first_texts[review_id]
        weak_signatures = _weak_preannotation_signatures(weak_task)
        normalized_weak = set()
        for start, end, _, label in weak_signatures:
            if 0 <= start < end <= len(text):
                trimmed_start, trimmed_end = _trim_span_edges(text, start, end)
                normalized_weak.add(
                    (trimmed_start, trimmed_end, text[trimmed_start:trimmed_end], label)
                )
        weak_counts.update(_weak_unchanged_counts(first_trimmed[review_id], text, normalized_weak))
    metrics = {
        "review_count": len(first_texts),
        "raw_offsets": {"label_aware_exact": raw_exact},
        "trimmed_offsets": {
            "label_aware_exact": trimmed_exact,
            "span_only_exact": span_only,
            "overlap": {
                "minimum_iou": minimum_iou,
                **_metric_counts(overlap_tp, predicted_count, gold_count),
            },
            "per_label": per_label,
        },
        "label_confusion_matrix": confusion,
        "pass1_unchanged_weak_labels": {
            "available": bool(weak_preannotation_tasks),
            "counts_by_label": {label: weak_counts[label] for label in ENTITY_LABELS},
        },
    }
    return metrics, pd.DataFrame(
        disagreements,
        columns=[
            "review_id",
            "pass1_span_text",
            "pass1_label",
            "pass2_span_text",
            "pass2_label",
            "type",
            "context",
        ],
    )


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
    weak_path = Path(config["data"]["label_studio_import_path"])
    if weak_path.is_file():
        weak_preannotation_tasks = _load_json(weak_path)
        if not isinstance(weak_preannotation_tasks, list):
            LOGGER.warning(
                "Weak pre-annotation import %s is not a JSON list; weak status will be unknown",
                weak_path,
            )
            weak_preannotation_tasks = []
    else:
        LOGGER.warning(
            "Weak pre-annotation import %s is missing; weak status will be unknown",
            weak_path,
        )
        weak_preannotation_tasks = []
    spacy = importlib.import_module("spacy")
    docbins, card, manifest, task_counts, alignment_report = convert_label_studio_export(
        tasks,
        split_sizes={key: int(value) for key, value in config["splits"].items()},
        minimum_test_entities_per_label=int(config["quality"]["minimum_test_entities_per_label"]),
        minimum_reviews_for_full_test=int(config["quality"]["minimum_reviews_for_full_test"]),
        alignment_context_chars=int(config["quality"]["alignment_context_chars"]),
        alignment_max_contract_trim_chars=int(
            config["quality"]["alignment_max_contract_trim_chars"]
        ),
        seed=int(config["seed"]),
        nlp=spacy.blank("en"),
        weak_preannotation_tasks=weak_preannotation_tasks,
    )
    for split, contents in docbins.items():

        def write_docbin(temporary: Path, payload: bytes = contents) -> None:
            temporary.write_bytes(payload)

        atomic_write(config["data"]["docbin_paths"][split], write_docbin)
    _write_json_atomic(config["data"]["data_card_path"], card)
    write_csv_atomic(manifest, config["data"]["split_manifest_path"], index=False)
    write_csv_atomic(alignment_report, config["data"]["alignment_report_path"], index=False)
    LOGGER.info(
        "NER tasks: converted=%d skipped=%d ignored=%d",
        task_counts["completed"],
        task_counts["skipped"],
        task_counts["ignored"],
    )
    LOGGER.info(
        "Weak pre-annotation matches: data.review_id=%d task.id=%d unmatched=%d",
        card["weak_preannotation_match_keys"]["data.review_id"],
        card["weak_preannotation_match_keys"]["task.id"],
        card["weak_preannotation_match_keys"]["unmatched"],
    )
    for warning in card["warnings"]:
        LOGGER.warning("%s", warning)
    LOGGER.info("Wrote NER DocBins and data card from %s", path)
    dropped = int(card["alignment_dropped_total"])
    if dropped:
        raise SystemExit(
            f"Conversion wrote all outputs but dropped {dropped} unresolved entities; "
            f"see {config['data']['alignment_report_path']}"
        )


def _run_reannotate(config: dict[str, Any], export_path: str | None) -> None:
    """Sample completed reviews for a clean second annotation pass."""
    path = export_path or config["data"]["label_studio_export_path"]
    tasks = _load_json(path)
    if not isinstance(tasks, list):
        raise ValueError("Label Studio export root must be a JSON list")
    completed = [task for task in tasks if _task_status(task) == "completed"]
    completed_with_annotations = []
    for task in completed:
        annotation = _annotation_for_task(task)
        _parse_task_entities(task, annotation)
        completed_with_annotations.append((task, annotation))
    sample_size = int(config["sampling"]["reannotate_sample_size"])
    if sample_size < 1 or len(completed_with_annotations) < sample_size:
        raise ValueError(
            f"Cannot select {sample_size} completed reviews for reannotation; "
            f"only {len(completed_with_annotations)} are available"
        )
    selected = random.Random(int(config["seed"])).sample(completed_with_annotations, sample_size)
    first_pass = [
        {
            "data": copy.deepcopy(task["data"]),
            "annotations": [copy.deepcopy(annotation)],
        }
        for task, annotation in selected
    ]
    reannotate_import = [{"data": copy.deepcopy(task["data"])} for task, _ in selected]
    _write_json_atomic(config["data"]["first_pass_path"], first_pass)
    _write_json_atomic(config["data"]["reannotate_import_path"], reannotate_import)
    LOGGER.info(
        "Wrote %d unlabelled reannotation tasks and their first-pass annotations",
        sample_size,
    )


def _run_agreement(config: dict[str, Any], first_path: str, second_path: str) -> None:
    """Compare two Label Studio JSON passes and write agreement diagnostics."""
    first, second = _load_json(first_path), _load_json(second_path)
    if not isinstance(first, list) or not isinstance(second, list):
        raise ValueError("Both Label Studio exports must have a JSON list at the root")
    weak_path = Path(config["data"]["label_studio_import_path"])
    weak_tasks = _load_json(weak_path) if weak_path.is_file() else []
    if not isinstance(weak_tasks, list):
        LOGGER.warning("Weak pre-annotation import %s is not a JSON list", weak_path)
        weak_tasks = []
    agreement, diagnostics = agreement_diagnostics(
        first,
        second,
        weak_preannotation_tasks=weak_tasks,
    )
    agreement["input_formats"] = {
        "pass1": f"JSON ({Path(first_path).suffix or 'no extension'})",
        "pass2": f"JSON ({Path(second_path).suffix or 'no extension'})",
    }
    _write_json_atomic(config["data"]["agreement_output_path"], agreement)
    write_csv_atomic(
        diagnostics,
        config["data"]["agreement_diagnostics_path"],
        index=False,
    )
    LOGGER.info(
        "Agreement input formats: pass1=%s, pass2=%s",
        agreement["input_formats"]["pass1"],
        agreement["input_formats"]["pass2"],
    )
    LOGGER.info("NER annotation agreement: %s", json.dumps(agreement, sort_keys=True))
    LOGGER.info(
        "Pass-1 label confusion matrix (rows=pass1, columns=pass2): %s",
        json.dumps(agreement["label_confusion_matrix"], sort_keys=True),
    )
    LOGGER.info(
        "Wrote %d disagreement rows to %s",
        len(diagnostics),
        config["data"]["agreement_diagnostics_path"],
    )


def main() -> None:
    """Prepare Label Studio tasks, convert exports, or compare annotation passes."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/ner_prep.yaml")
    parser.add_argument(
        "--mode", choices=("prepare", "convert", "reannotate", "agreement"), default="prepare"
    )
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
    elif args.mode == "reannotate":
        _run_reannotate(config, args.label_studio_export)
    else:
        if not args.first_pass or not args.second_pass:
            parser.error("--mode agreement requires --first-pass and --second-pass")
        _run_agreement(config, args.first_pass, args.second_pass)


if __name__ == "__main__":
    main()
