"""Aspects page: sentiment heatmap, top-10 negative aspects, and review drill-down."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.utils import SENTIMENT_COLORS, load_parquet  # noqa: E402

st.set_page_config(page_title="Aspects", layout="wide")
st.title("Aspects")

aspect_df = load_parquet("aspect_summary.parquet")
examples_df = load_parquet("aspect_examples.parquet")

if aspect_df is None or aspect_df.empty:
    st.warning("No aspect summary data found. Run `scripts/build_dashboard_data.py`.")
    st.stop()

categories = ["ALL", *sorted(c for c in aspect_df["category"].unique() if c != "ALL")]
selected_cat = st.sidebar.selectbox("Category", categories, index=0)
min_mentions = st.sidebar.slider("Minimum mentions", min_value=30, max_value=1000, value=100)

filtered = aspect_df.loc[
    aspect_df["category"].eq(selected_cat) & aspect_df["mentions"].ge(min_mentions)
].copy()
if filtered.empty:
    st.info("No aspects match the current category and minimum mentions threshold.")
    st.stop()

top_neg = filtered.sort_values(["neg", "mentions"], ascending=[False, False]).head(10)
fig_bar = px.bar(
    top_neg.sort_values("neg", ascending=True),
    x="neg",
    y="canonical_aspect",
    orientation="h",
    color_discrete_sequence=[SENTIMENT_COLORS["neg"]],
    title=f"Top 10 Negative Aspects ({selected_cat})",
    labels={"neg": "Negative Mentions", "canonical_aspect": "Aspect"},
)
st.plotly_chart(fig_bar, use_container_width=True)
st.caption("Takeaway: Top complaint drivers reflect high-volume product attributes.")

heat_src = filtered.sort_values("mentions", ascending=False).head(20).copy()
heat_src["pos_share"] = heat_src["pos"] / heat_src["mentions"]
heat_src["neu_share"] = heat_src["neu"] / heat_src["mentions"]
heat_matrix = heat_src.set_index("canonical_aspect")[["pos_share", "neu_share", "neg_share"]]
fig_heat = px.imshow(
    heat_matrix,
    color_continuous_scale=[
        SENTIMENT_COLORS["pos"],
        SENTIMENT_COLORS["neu"],
        SENTIMENT_COLORS["neg"],
    ],
    title=f"Aspect Polarity Share Heatmap (Top 20 by Mentions, {selected_cat})",
    labels={"x": "Sentiment Share", "y": "Aspect", "color": "Share"},
)
st.plotly_chart(fig_heat, use_container_width=True)
st.caption("Takeaway: Negative share highlights pain points even among lower-volume aspects.")

st.subheader("Example Reviews")
if examples_df is None or examples_df.empty:
    st.info("No aspect example snippets available.")
else:
    ex_filtered = examples_df
    if selected_cat != "ALL":
        ex_filtered = ex_filtered.loc[ex_filtered["category"].eq(selected_cat)]
    avail_aspects = sorted(
        set(filtered["canonical_aspect"]).intersection(set(ex_filtered["canonical_aspect"]))
    )
    if not avail_aspects:
        st.info("Example snippets are stored for the top 40 overall aspects; none match filter.")
    else:
        chosen_aspect = st.selectbox("Select aspect", avail_aspects)
        chosen_polarity = st.radio("Polarity", ["neg", "neu", "pos"], horizontal=True)
        rows = ex_filtered.loc[
            ex_filtered["canonical_aspect"].eq(chosen_aspect)
            & ex_filtered["polarity"].eq(chosen_polarity)
        ].head(5)
        if rows.empty:
            st.info("No examples for this aspect and polarity.")
        else:
            for row in rows.itertuples(index=False):
                st.markdown(f"- **[{row.category}]** `{row.review_id}`: {row.text}")
