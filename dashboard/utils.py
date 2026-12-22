"""Shared data loaders, branding, Nimbus-inspired theme CSS, HTML escaping, and API client."""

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

SENTIMENT_COLORS = {"pos": "#10b981", "neu": "#94a3b8", "neg": "#f43f5e"}
ENTITY_COLORS = {"PRODUCT": "#6366f1", "BRAND": "#a855f7", "FEATURE": "#06b6d4"}
DEFAULT_DATA_DIR = Path("data/insights/dashboard")
LOGO_DARK_PATH = Path(__file__).resolve().parent / "assets" / "logo.svg"
LOGO_LIGHT_PATH = Path(__file__).resolve().parent / "assets" / "logo_light.svg"


def _theme_css(*, is_dark: bool) -> str:
    if is_dark:
        bg = "#0b0f19"
        app_bg = (
            "radial-gradient(ellipse 80% 50% at 15% -10%, rgba(108, 99, 255, 0.22), transparent),"
            "radial-gradient(ellipse 60% 40% at 85% 0%, rgba(6, 182, 212, 0.14), transparent),"
            "#0b0f19"
        )
        surface = "linear-gradient(160deg, rgba(22, 28, 45, 0.92), rgba(15, 20, 34, 0.95))"
        metric_bg = "linear-gradient(145deg, rgba(30, 36, 58, 0.95), rgba(16, 21, 36, 0.98))"
        border = "rgba(129, 140, 248, 0.22)"
        text, muted, input_bg = "#f8fafc", "#94a3b8", "#13192b"
        h1_grad = "linear-gradient(90deg, #a5b4fc 0%, #38bdf8 52%, #34d399 100%)"
        shadow = "0 4px 20px rgba(0, 0, 0, 0.28)"
    else:
        bg = "#f4f7fb"
        app_bg = (
            "radial-gradient(ellipse 80% 50% at 15% -10%, rgba(99, 102, 241, 0.10), transparent),"
            "radial-gradient(ellipse 60% 40% at 85% 0%, rgba(14, 165, 233, 0.09), transparent),"
            "#f4f7fb"
        )
        surface = "linear-gradient(160deg, #ffffff, #f8fafc)"
        metric_bg = "linear-gradient(145deg, #ffffff, #f1f5ff)"
        border = "rgba(99, 102, 241, 0.20)"
        text, muted, input_bg = "#0f172a", "#475569", "#ffffff"
        h1_grad = "linear-gradient(90deg, #4f46e5 0%, #0284c7 52%, #059669 100%)"
        shadow = "0 4px 16px rgba(79, 70, 229, 0.08)"
    return f"""
<style>
.stApp, [data-testid="stAppViewContainer"] {{
    background: {app_bg} !important;
    color: {text} !important;
}}
[data-testid="stHeader"] {{
    background: rgba({("11, 15, 25, 0.78" if is_dark else "244, 247, 251, 0.82")}) !important;
    backdrop-filter: blur(10px);
    border-bottom: 1px solid {border};
}}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
    background: {bg} !important;
    border-right: 1px solid {border};
    color: {text} !important;
}}
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {surface} !important;
    border: 1px solid {border} !important;
    border-radius: 12px !important;
    box-shadow: {shadow};
}}
.stApp h1 {{
    background: {h1_grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp span:not(.cfip-chip), [data-testid="stHeader"] a, [data-testid="stHeader"] span,
[data-testid="stSidebar"] a, [data-testid="stSidebar"] span,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"],
[data-testid="stMarkdownContainer"] * {{
    color: {text} !important;
}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{
    color: {muted} !important;
}}
[data-testid="stMetric"] {{
    background: {metric_bg} !important;
    border: 1px solid {border} !important;
    border-top: 2px solid #6366f1 !important;
    border-radius: 12px !important;
    padding: 0.85rem 1.05rem !important;
    box-shadow: {shadow};
    transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
}}
[data-testid="stMetric"]:hover {{
    border-color: rgba(56, 189, 248, 0.55) !important;
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.18);
}}
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input,
[data-baseweb="select"] > div {{
    background-color: {input_bg} !important;
    color: {text} !important;
    border-color: {border} !important;
}}
[data-baseweb="tag"], button[kind="pills"], button[kind="pillsActive"] {{
    color: {text} !important;
    border-color: {border} !important;
}}
button[kind="pillsActive"] {{
    border-color: #6366f1 !important;
    background: linear-gradient(
        90deg, rgba(99, 102, 241, 0.28), rgba(6, 182, 212, 0.22)
    ) !important;
}}
button[kind="primary"] {{
    background: linear-gradient(90deg, #6366f1, #06b6d4) !important;
    border: none !important;
    color: #ffffff !important;
}}
.cfip-chip {{
    display: inline-block;
    border-radius: 14px;
    padding: 3px 10px;
    margin: 2px 6px 4px 0;
    font-size: 0.88rem;
    font-weight: 500;
    color: {text} !important;
}}
</style>
"""


def is_dark_theme() -> bool:
    """Return True when the dashboard dark theme is active."""
    return bool(st.session_state.get("cfip_dark_theme", True))


def plotly_template() -> str:
    """Return Plotly template matching the active theme."""
    return "plotly_dark" if is_dark_theme() else "plotly_white"


def plotly_font_color() -> str:
    """Return readable Plotly font color for the active theme."""
    return "#fafafa" if is_dark_theme() else "#0f172a"


def apply_page_style() -> None:
    """Apply logo branding and theme CSS matching the active dark/light toggle."""
    dark = is_dark_theme()
    logo_path = LOGO_DARK_PATH if dark else LOGO_LIGHT_PATH
    if logo_path.is_file():
        st.logo(str(logo_path), size="medium")
    st.markdown(_theme_css(is_dark=dark), unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str, *, icon: str) -> None:
    """Render a Nimbus-style header row with title, subtitle, and dark/light toggle."""
    left, right = st.columns([5, 1], vertical_alignment="center")
    with left:
        st.title(f"{icon} {title}")
        st.caption(subtitle)
    with right:
        st.toggle(
            "Dark",
            value=is_dark_theme(),
            key="cfip_dark_theme",
            help="Toggle between dark and light dashboard themes.",
        )


def data_dir() -> Path:
    """Return configured dashboard data directory."""
    return Path(os.environ.get("CFIP_DASHBOARD_DATA_DIR", str(DEFAULT_DATA_DIR)))


@st.cache_data
def load_parquet(filename: str) -> pd.DataFrame | None:
    """Load a precomputed parquet table safely with friendly error reporting."""
    path = data_dir() / filename
    if not path.is_file():
        return None
    try:
        return pd.read_parquet(path)
    except Exception as exc:
        st.error(f"Could not read `{filename}`: {exc}")
        return None


@st.cache_data
def load_models_summary() -> dict[str, Any] | None:
    """Load models_summary.json safely with friendly error reporting."""
    path = data_dir() / "models_summary.json"
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except Exception as exc:
        st.error(f"Could not read `models_summary.json`: {exc}")
        return None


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
