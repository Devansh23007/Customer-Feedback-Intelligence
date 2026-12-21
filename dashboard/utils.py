"""Shared data loaders, color semantics, HTML escaping, and API client for dashboard."""

from __future__ import annotations

import html
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

SENTIMENT_COLORS = {"pos": "#2e7d32", "neu": "#757575", "neg": "#c62828"}
ENTITY_COLORS = {"PRODUCT": "#1565c0", "BRAND": "#6a1b9a", "FEATURE": "#00838f"}
DEFAULT_DATA_DIR = Path("data/insights/dashboard")


def data_dir() -> Path:
    """Return configured dashboard data directory."""
    return Path(os.environ.get("CFIP_DASHBOARD_DATA_DIR", str(DEFAULT_DATA_DIR)))


@st.cache_data
def load_parquet(filename: str) -> pd.DataFrame | None:
    """Load a precomputed parquet table from the dashboard data directory."""
    path = data_dir() / filename
    if not path.is_file():
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_models_summary() -> dict[str, Any] | None:
    """Load models_summary.json from the dashboard data directory."""
    path = data_dir() / "models_summary.json"
    if not path.is_file():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


def render_highlighted_entities_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Render user text with HTML-escaped content and non-overlapping entity highlights."""
    if not text:
        return ""
    valid = sorted(
        (
            (max(0, int(e["start"])), min(len(text), int(e["end"])), str(e["label"]))
            for e in entities
            if 0 <= int(e.get("start", -1)) < int(e.get("end", -1)) <= len(text)
        ),
        key=lambda item: (item[0], -(item[1] - item[0])),
    )
    non_overlapping: list[tuple[int, int, str]] = []
    cursor = 0
    for start, end, label in valid:
        if start < cursor:
            continue
        non_overlapping.append((start, end, label))
        cursor = end

    parts: list[str] = []
    pos = 0
    for start, end, label in non_overlapping:
        if start > pos:
            parts.append(html.escape(text[pos:start]))
        color = ENTITY_COLORS.get(label, "#455a64")
        span_text = html.escape(text[start:end])
        safe_label = html.escape(label)
        parts.append(
            f'<mark style="background-color:{color}22;border:1px solid {color};'
            f'border-radius:4px;padding:1px 4px;">'
            f"{span_text} <small><b>{safe_label}</b></small></mark>"
        )
        pos = end
    if pos < len(text):
        parts.append(html.escape(text[pos:]))
    return "".join(parts)


def call_analyze_api(
    text: str,
    *,
    api_url: str | None = None,
    timeout: float = 15.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Call POST /analyze and return (payload, error_message)."""
    base = (api_url or os.environ.get("CFIP_API_URL", "http://127.0.0.1:8000")).rstrip("/")
    payload = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/analyze",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return (data if isinstance(data, dict) else None), None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            err = json.loads(body).get("error", {})
            return None, f"{err.get('code', 'ERROR')}: {err.get('message', body)}"
        except Exception:
            return None, f"API returned HTTP {exc.code}."
    except TimeoutError:
        return None, f"Request timed out after {timeout:.0f}s while contacting {base}."
    except urllib.error.URLError:
        return None, f"API is unreachable at {base}. Start it with `./tasks.ps1 serve`."
