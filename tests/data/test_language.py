"""Tests for the real language detector integration."""

from cfip.data.clean import is_english


def test_clear_english_text_is_english() -> None:
    """Keep clear English text."""
    text = "The customer service team resolved my issue quickly and the product works as described."

    assert is_english(text, threshold=0.8, seed=17, min_chars=20)


def test_clear_french_text_is_not_english() -> None:
    """Drop clear French text."""
    text = (
        "Le service client a résolu mon problème rapidement et le produit fonctionne comme prévu."
    )

    assert not is_english(text, threshold=0.8, seed=17, min_chars=20)


def test_short_text_is_kept_without_detection() -> None:
    """Keep text shorter than the configured detection minimum."""
    assert is_english("ok", threshold=0.8, seed=17, min_chars=20)


def test_digits_only_text_is_dropped_without_exception() -> None:
    """Treat detector input without linguistic features as undetectable."""
    assert not is_english("123456789012345678901234567890", threshold=0.8, seed=17, min_chars=20)


def test_same_seed_gives_same_language_result() -> None:
    """Return the same language result on repeated calls with the same seed."""
    text = "This review clearly explains how the replacement part fixed the problem."

    first = is_english(text, threshold=0.8, seed=23, min_chars=20)
    second = is_english(text, threshold=0.8, seed=23, min_chars=20)

    assert first == second
