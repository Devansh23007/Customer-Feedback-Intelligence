"""Overview page: KPI cards, sentiment distribution, and optional monthly trend."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.utils import SENTIMENT_COLORS, load_parquet  # noqa: E402

st.set_page_config(page_title="Overview", layout="wide")
st.title("Overview")
st.caption("Sentiment counts use rating-derived labels, train+val.")

sent_df = load_parquet("sentiment_by_category.parquet")
aspect_df = load_parquet("aspect_summary.parquet")
trend_df = load_parquet("sentiment_trend.parquet")

if sent_df is None or sent_df.empty:
    st.warning("No sentiment aggregate data found. Run `scripts/build_dashboard_data.py`.")
    st.stop()

categories = sorted(sent_df["category"].unique().tolist())
selected_cats = st.sidebar.multiselect("Categories", categories, default=categories)
if not selected_cats:
    st.info("Select at least one category in the sidebar.")
    st.stop()

filtered = sent_df.loc[sent_df["category"].isin(selected_cats)]
total_reviews = int(filtered["count"].sum())
neg_reviews = int(filtered.loc[filtered["label"].eq("neg"), "count"].sum())
neg_share = neg_reviews / total_reviews if total_reviews else 0.0
aspects_extracted = 0
if aspect_df is not None and not aspect_df.empty:
    aspects_extracted = int(
        aspect_df.loc[aspect_df["category"].isin(selected_cats), "mentions"].sum()
    )

col1, col2, col3 = st.columns(3)
col1.metric("Reviews analysed", f"{total_reviews:,}")
col2.metric("Share negative", f"{neg_share:.1%}")
col3.metric("Aspects extracted", f"{aspects_extracted:,}")

fig_dist = px.bar(
    filtered,
    x="category",
    y="share",
    color="label",
    barmode="stack",
    color_discrete_map=SENTIMENT_COLORS,
    title="Sentiment Share by Category (rating-derived labels, train+val)",
    labels={"category": "Category", "share": "Review Share", "label": "Sentiment"},
)
st.plotly_chart(fig_dist, use_container_width=True)
st.caption("Takeaway: Positive reviews dominate all three categories on rating-derived labels.")

if trend_df is not None and not trend_df.empty:
    trend_filtered = trend_df.loc[trend_df["category"].isin(selected_cats)]
    if not trend_filtered.empty:
        fig_trend = px.line(
            trend_filtered.loc[trend_filtered["label"].eq("neg")],
            x="month",
            y="share",
            color="category",
            title="Monthly Negative Sentiment Share (rating-derived labels, train+val)",
            labels={"month": "Month", "share": "Negative Share", "category": "Category"},
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        st.caption("Takeaway: Monthly negative share tracks category-level shifts over time.")
else:
    st.info("Sentiment trend is unavailable because no timestamp column was present.")
