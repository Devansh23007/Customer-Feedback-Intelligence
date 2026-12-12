"""Parse SemEval-2014 ABSA XML without modifying annotated text or offsets."""

from __future__ import annotations

import argparse
import json
import logging
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import write_parquet_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
POLARITY_MAP = {"positive": "pos", "neutral": "neu", "negative": "neg", "conflict": "conflict"}
ASPECT_COLUMNS = ["sentence_id", "domain", "text", "aspect_terms", "apc_terms", "split"]


def parse_semeval_xml(path: str | Path, *, domain: str, split: str) -> list[dict[str, Any]]:
    """Parse one official SemEval XML file into sentence and character-span records."""
    records: list[dict[str, Any]] = []
    root = ET.parse(path).getroot()
    for sentence in root.findall(".//sentence"):
        sentence_id = sentence.get("id")
        text_node = sentence.find("text")
        if not sentence_id or text_node is None or text_node.text is None:
            raise ValueError(f"Sentence in {path} is missing an id or text")
        text = text_node.text
        terms: list[dict[str, Any]] = []
        terms_node = sentence.find("aspectTerms")
        if terms_node is not None:
            for node in terms_node.findall("aspectTerm"):
                term = node.get("term", "")
                start_text = node.get("from", "")
                end_text = node.get("to", "")
                if not start_text or not end_text:
                    continue
                start, end = int(start_text), int(end_text)
                if not term or term == "NULL" or start == end:
                    continue
                if start < 0 or end > len(text) or start > end:
                    raise ValueError(f"Invalid aspect offsets for {domain}:{sentence_id}: {term!r}")
                if text[start:end] != term:
                    raise ValueError(
                        f"Aspect offset mismatch for {domain}:{sentence_id}: "
                        f"{term!r} != {text[start:end]!r}"
                    )
                polarity = node.get("polarity", "")
                if polarity not in POLARITY_MAP:
                    raise ValueError(f"Unknown SemEval polarity {polarity!r}")
                terms.append(
                    {"start": start, "end": end, "term": term, "polarity": POLARITY_MAP[polarity]}
                )
        records.append(
            {
                "sentence_id": f"{domain}:{sentence_id}",
                "domain": domain,
                "text": text,
                "aspect_terms": terms,
                "split": split,
            }
        )
    return records


def annotation_diagnostics(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count exact duplicate spans and overlapping distinct spans without dropping them."""
    duplicate_count = 0
    overlap_count = 0
    for record in records:
        terms = sorted(record["aspect_terms"], key=lambda item: (item["start"], item["end"]))
        seen: set[tuple[int, int, str]] = set()
        for term in terms:
            key = (term["start"], term["end"], term["term"])
            if key in seen:
                duplicate_count += 1
            seen.add(key)
        for index, left in enumerate(terms):
            for right in terms[index + 1 :]:
                if right["start"] >= left["end"]:
                    break
                if (left["start"], left["end"]) != (right["start"], right["end"]):
                    overlap_count += 1
    return {"duplicate_terms": duplicate_count, "overlapping_span_pairs": overlap_count}


def split_training_records(
    records: list[dict[str, Any]], *, validation_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create a seeded, domain-stratified sentence-level TRAIN/VAL split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    domains = sorted({str(row["domain"]) for row in records})
    for domain in domains:
        rows = [row for row in records if row["domain"] == domain]
        order = rng.permutation(len(rows))
        val_count = min(len(rows) - 1, max(1, int(round(len(rows) * validation_fraction))))
        validation_ids = set(int(index) for index in order[:val_count])
        train.extend(
            dict(row, split="train")
            for index, row in enumerate(rows)
            if index not in validation_ids
        )
        validation.extend(
            dict(row, split="val") for index, row in enumerate(rows) if index in validation_ids
        )
    return train, validation


def apply_conflict_policy(
    records: list[dict[str, Any]], *, include_conflict: bool
) -> list[dict[str, Any]]:
    """Add APC targets while retaining every aspect span for ATE."""
    result = []
    for row in records:
        all_terms = list(row["aspect_terms"])
        apc_terms = (
            all_terms
            if include_conflict
            else [term for term in all_terms if term["polarity"] != "conflict"]
        )
        result.append(
            {**row, "apc_terms": apc_terms, "conflict_dropped": len(all_terms) - len(apc_terms)}
        )
    return result


def build_data_card(
    records_by_split: dict[str, list[dict[str, Any]]], diagnostics: dict[str, int]
) -> dict[str, Any]:
    """Summarize sentence, annotation, polarity, empty-sentence and span-length counts."""
    result: dict[str, Any] = {"splits": {}, "annotation_diagnostics": diagnostics}
    for split, records in records_by_split.items():
        by_domain: dict[str, Any] = {}
        for domain in sorted({str(row["domain"]) for row in records}):
            domain_rows = [row for row in records if row["domain"] == domain]
            terms = [term for row in domain_rows for term in row["aspect_terms"]]
            polarity_counts = Counter(str(term["polarity"]) for term in terms)
            lengths = np.asarray([len(str(term["term"])) for term in terms], dtype=float)
            by_domain[domain] = {
                "sentences": len(domain_rows),
                "terms": len(terms),
                "polarity_counts": dict(polarity_counts),
                "sentences_without_aspects": sum(not row["aspect_terms"] for row in domain_rows),
                "share_without_aspects": (
                    sum(not row["aspect_terms"] for row in domain_rows) / len(domain_rows)
                    if domain_rows
                    else 0.0
                ),
                "term_length_chars": {
                    "min": int(lengths.min()) if len(lengths) else 0,
                    "p50": float(np.percentile(lengths, 50)) if len(lengths) else 0.0,
                    "p95": float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
                    "max": int(lengths.max()) if len(lengths) else 0,
                },
                "conflict_terms_dropped_for_apc": sum(
                    int(row.get("conflict_dropped", 0)) for row in domain_rows
                ),
            }
        result["splits"][split] = by_domain
    return result


def _frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Serialize aspect lists as JSON for a stable Parquet representation."""
    rows = []
    for record in records:
        rows.append(
            {
                **{key: record[key] for key in ("sentence_id", "domain", "text", "split")},
                "aspect_terms": json.dumps(record["aspect_terms"], ensure_ascii=False),
                "apc_terms": json.dumps(record["apc_terms"], ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows, columns=ASPECT_COLUMNS)


def prepare_absa_data(config: dict[str, Any], *, include_test: bool = False) -> dict[str, Any]:
    """Read official training XML, split train/val, and read official test only on request."""
    set_seed(int(config["seed"]))
    files = config["data"]["files"]
    train_rows = []
    for domain, path in files["train"].items():
        train_rows.extend(parse_semeval_xml(path, domain=domain, split="train"))
    diagnostics = annotation_diagnostics(train_rows)
    train_rows, val_rows = split_training_records(
        train_rows,
        validation_fraction=float(config["data"]["validation_fraction"]),
        seed=int(config["seed"]),
    )
    records: dict[str, list[dict[str, Any]]] = {
        "train": apply_conflict_policy(
            train_rows, include_conflict=bool(config["data"]["include_conflict"])
        ),
        "val": apply_conflict_policy(
            val_rows, include_conflict=bool(config["data"]["include_conflict"])
        ),
    }
    if include_test:
        test_rows = []
        for domain, path in files["test"].items():
            test_rows.extend(parse_semeval_xml(path, domain=domain, split="test"))
        diagnostics["duplicate_terms"] += annotation_diagnostics(test_rows)["duplicate_terms"]
        diagnostics["overlapping_span_pairs"] += annotation_diagnostics(test_rows)[
            "overlapping_span_pairs"
        ]
        records["test"] = apply_conflict_policy(
            test_rows,
            include_conflict=bool(config["data"]["include_conflict"]),
        )
    card = build_data_card(records, diagnostics)
    output_dir = Path(config["data"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in records.items():
        write_parquet_atomic(_frame(rows), output_dir / f"absa_{split}.parquet", index=False)
    card_path = output_dir / "absa_data_card.json"
    card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("SemEval ABSA data card:\n%s", json.dumps(card, indent=2, ensure_ascii=False))
    return card


def main() -> None:
    """Prepare SemEval TRAIN/VAL; include official test only with --eval-test."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/absa_ate.yaml")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prepare_absa_data(
        load_yaml(args.config) if not args.override else _overridden(args.config, args.override),
        include_test=args.eval_test,
    )


def _overridden(config_path: str, overrides: list[str]) -> dict[str, Any]:
    """Load the shared typed override utility without importing model runtime code."""
    from cfip.models.transformer import apply_overrides

    return apply_overrides(load_yaml(config_path), overrides)


if __name__ == "__main__":
    main()
