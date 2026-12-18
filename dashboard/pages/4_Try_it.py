"""Try it page: live API review analysis with HTML-escaped entity highlights."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.utils import (  # noqa: E402
    SENTIMENT_COLORS,
    call_analyze_api,
    render_highlighted_entities_html,
)

st.set_page_config(page_title="Try it", layout="wide")
st.title("Try it")

user_text = st.text_area(
    "Enter a customer review",
    placeholder="e.g. Great battery life, but the Sony screen is dim.",
    max_chars=2000,
)

if st.button("Analyze", type="primary"):
    if not user_text.strip():
        st.warning("Please enter non-empty review text.")
    else:
        with st.spinner("Calling CFIP API..."):
            payload, error = call_analyze_api(user_text, timeout=15.0)
        if error is not None:
            st.error(error)
        elif payload is not None:
            sent = payload["sentiment"]
            scores = sent["scores"]
            label = str(sent["label"])
            color = SENTIMENT_COLORS.get(label, "#757575")
            st.markdown(
                f"### Sentiment: <span style='color:{color}'>{html.escape(label.upper())}</span> "
                f"(pos={scores['pos']:.2f}, neu={scores['neu']:.2f}, neg={scores['neg']:.2f})",
                unsafe_allow_html=True,
            )

            st.subheader("Aspects")
            aspects = payload.get("aspects", [])
            if not aspects:
                st.info("No aspect terms extracted.")
            else:
                chips = " ".join(
                    f"<span style='background:{SENTIMENT_COLORS.get(a['polarity'], '#757575')}22;"
                    f"border:1px solid {SENTIMENT_COLORS.get(a['polarity'], '#757575')};"
                    f"border-radius:12px;padding:3px 8px;margin-right:6px;'>"
                    f"{html.escape(str(a['term']))} ({html.escape(str(a['polarity']))})</span>"
                    for a in aspects
                )
                st.markdown(chips, unsafe_allow_html=True)

            st.subheader("Entities")
            entities = payload.get("entities", [])
            if payload.get("note") == "ner_disabled":
                st.info("NER is disabled in the default API configuration.")
            if not entities:
                st.markdown(html.escape(user_text))
            else:
                st.markdown(
                    render_highlighted_entities_html(user_text, entities),
                    unsafe_allow_html=True,
                )
            st.caption(
                f"request_id={payload.get('request_id')} | latency_ms={payload.get('latency_ms')}"
            )
