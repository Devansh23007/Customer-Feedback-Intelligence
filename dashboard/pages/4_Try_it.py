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
    apply_page_style,
    call_analyze_api,
    render_highlighted_entities_html,
    render_page_header,
)

st.set_page_config(page_title="Try it", page_icon=":material/psychology:", layout="wide")
apply_page_style()
render_page_header(
    "Try it",
    "Live single-review inference via FastAPI POST /analyze",
    icon=":material/psychology:",
)

with st.container(border=True):
    user_text = st.text_area(
        "Enter a customer review",
        placeholder="e.g. Great battery life, but the Sony screen is dim.",
        max_chars=2000,
        help="Submitted text (up to 2,000 characters) is sent to POST /analyze.",
    )
    analyze_clicked = st.button(
        "Analyze",
        type="primary",
        icon=":material/play_arrow:",
        help="Run sentiment, ABSA, and optional NER inference via the FastAPI backend.",
    )

if analyze_clicked:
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
            color = SENTIMENT_COLORS.get(label, "#9ca3af")
            st.markdown(
                f"### Sentiment: <span style='color:{color}'>{html.escape(label.upper())}</span> "
                f"(pos={scores['pos']:.2f}, neu={scores['neu']:.2f}, neg={scores['neg']:.2f})",
                unsafe_allow_html=True,
            )
            with st.container(horizontal=True, gap="medium"):
                st.metric("Positive", f"{scores['pos']:.1%}", border=True)
                st.metric("Neutral", f"{scores['neu']:.1%}", border=True)
                st.metric("Negative", f"{scores['neg']:.1%}", border=True)

            with st.container(border=True):
                st.subheader("Aspects")
                aspects = payload.get("aspects", [])
                if not aspects:
                    st.info("No aspect terms extracted.")
                else:
                    chips = " ".join(
                        f"<span class='cfip-chip' "
                        f"style='background:{SENTIMENT_COLORS.get(a['polarity'], '#9ca3af')}22;"
                        f"border:1px solid {SENTIMENT_COLORS.get(a['polarity'], '#9ca3af')};'>"
                        f"{html.escape(str(a['term']))} ({html.escape(str(a['polarity']))})</span>"
                        for a in aspects
                    )
                    st.markdown(chips, unsafe_allow_html=True)

            with st.container(border=True):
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
                "Model outputs are automated predictions, not ground truth. "
                "Sentiment scores are class probabilities (DistilBERT test ECE 0.0331)."
            )
            st.caption(
                f"request_id={payload.get('request_id')} | latency_ms={payload.get('latency_ms')}"
            )
