"""Topics page: exploratory negative-review clusters and blind-checked caption."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.utils import SENTIMENT_COLORS, load_parquet  # noqa: E402

st.set_page_config(page_title="Topics", layout="wide")
st.title("Topics (Exploratory)")
st.caption(
    "Exploratory grouping; a blind check found 40% of sampled reviews fit their topic's "
    "complaint theme."
)

summary_df = load_parquet("topic_summary.parquet")
examples_df = load_parquet("topic_examples.parquet")

if summary_df is None or summary_df.empty:
    st.warning("No topic summary data found. Run `scripts/build_dashboard_data.py`.")
    st.stop()

non_outlier = summary_df.loc[summary_df["topic_id"].ne(-1)].sort_values("size", ascending=False)
if non_outlier.empty:
    st.info("No non-outlier topics found.")
    st.stop()

fig = px.bar(
    non_outlier,
    x="topic_id",
    y="size",
    color_discrete_sequence=[SENTIMENT_COLORS["neg"]],
    title="Negative-Review Topic Sizes (excluding outlier -1)",
    labels={"topic_id": "Topic ID", "size": "Review Count"},
)
st.plotly_chart(fig, use_container_width=True)
st.caption("Takeaway: Topic sizes skew toward broad category clusters; use ABSA for complaints.")

st.dataframe(
    non_outlier[["topic_id", "size", "size_share", "top_10_keywords"]],
    use_container_width=True,
    hide_index=True,
)

st.subheader("Sample Reviews by Topic")
if examples_df is None or examples_df.empty:
    st.info("No topic examples available.")
else:
    topic_ids = sorted(non_outlier["topic_id"].astype(int).tolist())
    chosen_topic = st.selectbox("Select Topic ID", topic_ids)
    rows = examples_df.loc[examples_df["topic_id"].eq(chosen_topic)].head(5)
    if rows.empty:
        st.info("No example reviews for this topic.")
    else:
        for row in rows.itertuples(index=False):
            tag = "reassigned" if bool(row.reassigned) else "core"
            st.markdown(f"- **[{row.category} | {tag}]** `{row.review_id}`: {row.text}")
