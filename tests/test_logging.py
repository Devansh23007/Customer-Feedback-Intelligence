"""Tests for JSON logging utilities."""

import json
import logging

from cfip.utils.logging import JsonFormatter


def test_json_formatter_emits_structured_record() -> None:
    """A formatted record is valid JSON with the expected fields."""
    record = logging.LogRecord("cfip", logging.INFO, "app.py", 10, "ready", (), None)
    payload = json.loads(JsonFormatter().format(record))
    assert payload["logger"] == "cfip"
    assert payload["level"] == "INFO"
    assert payload["message"] == "ready"
    assert "timestamp" in payload
