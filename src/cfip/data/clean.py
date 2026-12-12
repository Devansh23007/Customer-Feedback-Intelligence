"""Pure review text transforms and dataframe-level filtering."""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from cfip.utils.config import load_yaml
from cfip.utils.io import write_parquet_atomic

LOGGER = logging.getLogger(__name__)
_HTML_RE = re.compile(r"<!--.*?-->|<[^>]+>", flags=re.DOTALL)
_URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", flags=re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_MENTION_RE = re.compile(r"(?<![\w@])@[A-Z0-9_]{1,30}\b", flags=re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"([!?.,;:])\1{3,}")


def remove_empty_text(text: object | None) -> str | None:
    """Return normalized text input or None when it is empty or missing."""
    if text is None or pd.isna(text):
        return None
    value = str(text)
    return value if value.strip() else None


def strip_html_and_normalize_unicode(text: str) -> str:
    """Remove HTML markup and normalize Unicode using NFKC."""
    return unicodedata.normalize("NFKC", html.unescape(_HTML_RE.sub(" ", text)))


def strip_personal_identifiers(text: str) -> str:
    """Remove emails and phone numbers and redact social handles."""
    without_email = _EMAIL_RE.sub(" ", text)
    without_phone = _PHONE_RE.sub(" ", without_email)
    redacted = _MENTION_RE.sub("<USER>", without_phone)
    return _SPACE_RE.sub(" ", redacted).strip()


def replace_urls_and_identifiers(text: str) -> str:
    """Replace URLs and redact email, phone, and mention identifiers."""
    without_urls = _URL_RE.sub("<URL>", text)
    return strip_personal_identifiers(without_urls)


def demojize_text(text: str) -> str:
    """Replace emoji with readable names, using emoji when installed."""
    try:
        import emoji
    except ImportError:
        return _demojize_with_unicode_names(text)
    return str(emoji.demojize(text, language="en"))


def _demojize_with_unicode_names(text: str) -> str:
    """Use Unicode character names as a lightweight emoji fallback."""
    output: list[str] = []
    for char in text:
        if unicodedata.category(char) in {"So", "Sk"}:
            name = unicodedata.name(char, "")
            if name:
                output.append(f":{name.lower().replace(' ', '_')}:")
                continue
        output.append(char)
    return "".join(output)


def normalize_whitespace_and_punctuation(text: str, punctuation_cap: int) -> str:
    """Collapse whitespace and cap runs of repeated punctuation."""
    if punctuation_cap < 1:
        raise ValueError("punctuation_cap must be positive")
    capped = _PUNCTUATION_RE.sub(lambda match: match.group(1) * punctuation_cap, text)
    return _SPACE_RE.sub(" ", capped).strip()


def clean_text(text: object | None, punctuation_cap: int) -> str | None:
    """Run the ordered text normalization steps without lowercasing."""
    value = remove_empty_text(text)
    if value is None:
        return None
    value = strip_html_and_normalize_unicode(value)
    value = replace_urls_and_identifiers(value)
    value = demojize_text(value)
    value = normalize_whitespace_and_punctuation(value, punctuation_cap)
    return value or None


def is_english(text: str, threshold: float, seed: int, min_chars: int) -> bool:
    """Return True if text is confidently English; short texts are kept."""
    if len(text) < min_chars:
        return True
    DetectorFactory.seed = seed  # makes detection deterministic
    try:
        candidates = detect_langs(text[:300])  # first 300 chars is enough and much faster
    except LangDetectException:
        return False  # no linguistic features (e.g. only digits), can't confirm English
    return any(c.lang == "en" and c.prob >= threshold for c in candidates)


def clean_dataframe(
    frame: pd.DataFrame,
    *,
    language_threshold: float,
    seed: int,
    min_detection_characters: int,
    min_tokens: int,
    max_tokens: int,
    punctuation_cap: int,
    language_checker: Callable[[str, float, int, int], bool] | None = None,
) -> pd.DataFrame:
    """Clean review text, redact identifiers, filter language/length, and dedupe."""
    if "text" not in frame.columns:
        raise ValueError("Input dataframe must include a 'text' column")
    if min_tokens < 0 or max_tokens < min_tokens:
        raise ValueError("Token limits must satisfy 0 <= min_tokens <= max_tokens")

    result = frame.copy()
    if "text_raw" not in result.columns:
        result["text_raw"] = result["text"]
    result["text_raw"] = result["text_raw"].map(
        lambda value: strip_personal_identifiers(str(value)) if remove_empty_text(value) else value
    )
    result["text"] = result["text"].map(lambda value: clean_text(value, punctuation_cap))
    result = result.dropna(subset=["text"])

    check_language = language_checker or is_english
    keep_language = result["text"].map(
        lambda text: check_language(text, language_threshold, seed, min_detection_characters)
    )
    result = result.loc[keep_language].copy()
    result = result.drop_duplicates(subset=["text"], keep="first")
    token_counts = result["text"].map(lambda value: len(str(value).split()))
    result = result.loc[token_counts.between(min_tokens, max_tokens)].copy()
    return result.reset_index(drop=True)


def run_cleaning(config_path: str | Path) -> Path:
    """Load ingested Parquet, clean it, and write the configured interim file."""
    config: dict[str, Any] = load_yaml(config_path)
    paths = config["paths"]
    cleaning = config["cleaning"]
    language = config["language"]
    source = pd.read_parquet(paths["ingested_file"])
    cleaned = clean_dataframe(
        source,
        language_threshold=float(language["threshold"]),
        seed=int(config["seed"]),
        min_detection_characters=int(language["min_detection_characters"]),
        min_tokens=int(cleaning["min_tokens"]),
        max_tokens=int(cleaning["max_tokens"]),
        punctuation_cap=int(cleaning["repeated_punctuation_cap"]),
    )
    output_path = Path(paths["cleaned_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(cleaned, output_path, index=False)
    LOGGER.info("Wrote cleaned review data to %s", output_path)
    return output_path


def main() -> None:
    """Run the cleaning command-line entry point."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the data YAML config")
    args = parser.parse_args()
    run_cleaning(args.config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
