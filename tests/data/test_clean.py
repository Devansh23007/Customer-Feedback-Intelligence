"""Synthetic-data tests for ordered text cleaning."""

import pandas as pd

from cfip.data.clean import clean_dataframe, clean_text, is_english


def test_clean_text_replaces_url_and_redacts_personal_identifiers() -> None:
    """URLs and mentions are replaced; email addresses and phone numbers are removed."""
    text = (
        "Read https://example.test/page, email a.person@example.com, "
        "call +1 (212) 555-0199 or @private"
    )
    cleaned = clean_text(text, punctuation_cap=3)
    assert cleaned is not None
    assert "<URL>" in cleaned
    assert "<USER>" in cleaned
    assert "example.com" not in cleaned
    assert "555-0199" not in cleaned


def test_clean_text_strips_html_and_applies_nfkc() -> None:
    """HTML is removed and compatibility characters are normalized."""
    assert clean_text("<b>Cafe\u0301</b> ＡＢＣ", punctuation_cap=3) == "Café ABC"


def test_clean_text_demojizes_emoji() -> None:
    """Emoji signal is retained as a readable name."""
    cleaned = clean_text("Great 😊 product", punctuation_cap=3)
    assert cleaned is not None
    assert ":" in cleaned
    assert "product" in cleaned


def test_clean_text_collapses_whitespace_and_repeated_punctuation() -> None:
    """Whitespace is collapsed and long punctuation runs are capped."""
    assert clean_text("  Great!!!!   really???  ", punctuation_cap=3) == "Great!!! really???"


def test_short_text_skips_language_detection() -> None:
    """Short text is retained without importing or invoking a detector."""
    assert is_english("Muy bien", threshold=0.8, seed=42, min_detection_characters=20)


def test_short_review_is_kept_when_it_meets_minimum_token_count() -> None:
    """Short text bypasses language detection and survives the configured token rule."""
    frame = pd.DataFrame({"review_id": ["short"], "text": ["Muy bien hoy"]})
    cleaned = clean_dataframe(
        frame,
        language_threshold=0.8,
        seed=42,
        min_detection_characters=20,
        min_tokens=3,
        max_tokens=512,
        punctuation_cap=3,
    )
    assert cleaned["review_id"].tolist() == ["short"]


def test_dataframe_drops_empty_short_long_non_english_and_duplicates() -> None:
    """Dataframe cleaning applies filtering in order and preserves redacted raw text."""
    frame = pd.DataFrame(
        {
            "review_id": ["a", "b", "c", "d", "e", "f", "g"],
            "text": [
                "Clear English words with a.person@example.com included",
                "Clear English words with a.person@example.com included",
                "ok",
                " ",
                " ".join(["word"] * 513),
                "DROP non English sample words in this row",
                None,
            ],
        }
    )
    cleaned = clean_dataframe(
        frame,
        language_threshold=0.8,
        seed=42,
        min_detection_characters=20,
        min_tokens=3,
        max_tokens=512,
        punctuation_cap=3,
        language_checker=lambda text, _threshold, _seed, _min_chars: not text.startswith("DROP"),
    )
    assert cleaned["review_id"].tolist() == ["a"]
    assert cleaned.loc[0, "text_raw"] == "Clear English words with included"
    assert "@example.com" not in cleaned.loc[0, "text"]
