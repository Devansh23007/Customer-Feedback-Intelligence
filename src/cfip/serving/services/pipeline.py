"""Inference pipeline, text cleaning, offset mapping, and error types for serving."""

from __future__ import annotations

import difflib
import logging
import time
from typing import Any

from cfip.data.clean import clean_text
from cfip.models.ner_eval import _torch_predict
from cfip.serving.schemas import (
    AnalyzeResponse,
    AspectResult,
    BatchResponse,
    EntityResult,
    SentimentResult,
    SentimentScores,
)
from cfip.serving.services.loader import LoadedModels

LOGGER = logging.getLogger(__name__)
_SENTIMENT_ID_TO_LABEL = {0: "neg", 1: "neu", 2: "pos"}


class APIError(Exception):
    """Typed HTTP error mapped to DESIGN.md Sec 3.4 error responses."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def build_offset_maps(original: str, cleaned: str) -> tuple[list[int], list[int]]:
    """Build start and end index maps from cleaned text back to original text."""
    start_map = [0] * (len(cleaned) + 1)
    end_map = [len(original)] * (len(cleaned) + 1)
    end_map[0] = 0
    matcher = difflib.SequenceMatcher(None, original, cleaned, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(j2 - j1):
                start_map[j1 + offset] = i1 + offset
                end_map[j1 + offset + 1] = i1 + offset + 1
        else:
            for j in range(j1, j2):
                start_map[j] = i1
                end_map[j + 1] = i2
    start_map[len(cleaned)] = len(original)
    return start_map, end_map


def map_span(start_map: list[int], end_map: list[int], start: int, end: int) -> tuple[int, int]:
    """Map a character span [start, end) in cleaned text to original text."""
    clamped_start = max(0, min(start, len(start_map) - 1))
    clamped_end = max(clamped_start, min(end, len(end_map) - 1))
    orig_start = start_map[clamped_start]
    orig_end = max(orig_start, end_map[clamped_end])
    return orig_start, orig_end


def _clean_and_validate(texts: list[str], config: dict[str, Any]) -> list[str]:
    """Validate batch/text limits and clean each text without lowercasing."""
    limits = config["limits"]
    max_batch = int(limits["max_batch"])
    max_chars = int(limits["max_text_chars"])
    punctuation_cap = int(config["cleaning"]["punctuation_cap"])
    if len(texts) > max_batch:
        raise APIError(
            422,
            "BATCH_TOO_LARGE",
            f"Batch size {len(texts)} exceeds maximum {max_batch}",
        )
    cleaned_list: list[str] = []
    for text in texts:
        if len(text) > max_chars:
            raise APIError(
                422,
                "TEXT_TOO_LONG",
                f"Text length {len(text)} exceeds maximum {max_chars} characters",
            )
        cleaned = clean_text(text, punctuation_cap)
        if cleaned is None:
            raise APIError(422, "EMPTY_TEXT", "Text is empty after cleaning")
        cleaned_list.append(cleaned)
    return cleaned_list


def _predict_sentiment_batch(
    models: LoadedModels, cleaned_texts: list[str]
) -> list[SentimentResult]:
    """Run batched sentiment classification under torch.inference_mode()."""
    max_length = int(models.config["models"]["sentiment"]["max_length"])
    encoded = models.sentiment_tokenizer(
        cleaned_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    inputs = {key: value.to(models.device) for key, value in encoded.items()}
    with models.torch.inference_mode():
        logits = models.sentiment_model(**inputs).logits
        probs = models.torch.softmax(logits, dim=-1).cpu().tolist()

    id2label = getattr(models.sentiment_model.config, "id2label", _SENTIMENT_ID_TO_LABEL)
    results: list[SentimentResult] = []
    for row_probs in probs:
        score_map: dict[str, float] = {"neg": 0.0, "neu": 0.0, "pos": 0.0}
        for idx, prob in enumerate(row_probs):
            raw_label = id2label.get(idx, id2label.get(str(idx), _SENTIMENT_ID_TO_LABEL.get(idx)))
            label = str(raw_label).lower()
            if label in score_map:
                score_map[label] = float(prob)
        best_label = max(score_map, key=lambda key: score_map[key])
        results.append(
            SentimentResult(
                label=best_label,
                scores=SentimentScores(**score_map),
            )
        )
    return results


def _predict_ner_batch(
    models: LoadedModels, cleaned_texts: list[str]
) -> tuple[list[list[tuple[int, int, str]]], str | None]:
    """Run batched NER when enabled, or return empty predictions with note."""
    if models.ner_model is None or models.ner_tokenizer is None:
        return [[] for _ in cleaned_texts], "ner_disabled"
    ner_cfg = models.config["models"]["ner"]
    rows = [
        {"review_id": str(index), "text": text, "entities": []}
        for index, text in enumerate(cleaned_texts)
    ]
    predicted = _torch_predict(
        models.ner_model,
        models.ner_tokenizer,
        rows,
        torch=models.torch,
        batch_size=int(ner_cfg["batch_size"]),
        max_length=int(ner_cfg["max_length"]),
    )
    return [list(row["entities"]) for row in predicted], None


def analyze_batch(models: LoadedModels, texts: list[str], *, request_id: str) -> BatchResponse:
    """Clean texts, run batched sentiment/ABSA/NER inference, and map offsets back."""
    started = time.perf_counter()
    cleaned_texts = _clean_and_validate(texts, models.config)
    sentiments = _predict_sentiment_batch(models, cleaned_texts)
    aspects_batch = models.absa_pipeline.predict_batch(cleaned_texts)
    ner_batch, note = _predict_ner_batch(models, cleaned_texts)
    total_ms = max(1, int(round((time.perf_counter() - started) * 1000)))

    results: list[AnalyzeResponse] = []
    for original, cleaned, sentiment, aspects, entities in zip(
        texts, cleaned_texts, sentiments, aspects_batch, ner_batch, strict=True
    ):
        if original == cleaned:
            mapped_aspects = [
                AspectResult(
                    term=str(item["term"]),
                    polarity=str(item["polarity"]),
                    start=int(item["start"]),
                    end=int(item["end"]),
                    confidence=float(item["confidence"]),
                )
                for item in aspects
            ]
            mapped_entities = [
                EntityResult(
                    text=original[int(start) : int(end)],
                    label=str(label),
                    start=int(start),
                    end=int(end),
                )
                for start, end, label in entities
            ]
        else:
            start_map, end_map = build_offset_maps(original, cleaned)
            mapped_aspects = []
            for item in aspects:
                o_start, o_end = map_span(start_map, end_map, int(item["start"]), int(item["end"]))
                mapped_aspects.append(
                    AspectResult(
                        term=original[o_start:o_end],
                        polarity=str(item["polarity"]),
                        start=o_start,
                        end=o_end,
                        confidence=float(item["confidence"]),
                    )
                )
            mapped_entities = []
            for start, end, label in entities:
                o_start, o_end = map_span(start_map, end_map, int(start), int(end))
                mapped_entities.append(
                    EntityResult(
                        text=original[o_start:o_end],
                        label=str(label),
                        start=o_start,
                        end=o_end,
                    )
                )
        results.append(
            AnalyzeResponse(
                request_id=request_id,
                sentiment=sentiment,
                aspects=mapped_aspects,
                entities=mapped_entities,
                note=note,
                model_versions=dict(models.model_versions),
                latency_ms=total_ms,
            )
        )

    LOGGER.info(
        "request_id=%s batch_size=%d status=200 latency_ms=%d",
        request_id,
        len(texts),
        total_ms,
    )
    return BatchResponse(
        request_id=request_id,
        results=results,
        model_versions=dict(models.model_versions),
        latency_ms=total_ms,
    )
