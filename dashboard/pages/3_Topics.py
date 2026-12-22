"""Topics page: exploratory clusters, category composition chart, and ProgressColumn table."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.utils import (  # noqa: E402
    SENTIMENT_COLORS,
    apply_page_style,
    load_parquet,
    plotly_font_color,
    plotly_template,
    render_page_header,
)

st.set_page_config(page_title="Topics", page_icon=":material/hub:", layout="wide")
apply_page_style()
render_page_header(
    "Topics (Exploratory)",
    "Exploratory grouping; a blind check found 40% of sampled reviews fit their topic's "
    "complaint theme.",
    icon=":material/hub:",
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

outlier_rows = summary_df.loc[summary_df["topic_id"].eq(-1)]
outlier_share = float(outlier_rows["size_share"].iloc[0]) if not outlier_rows.empty else 0.0

with st.container(horizontal=True, gap="medium"):
    st.metric(
        "Non-outlier topics",
        f"{len(non_outlier)}",
        help="BERTopic clusters excluding the -1 outlier bucket.",
        icon=":material/workspaces:",
        border=True,
    )
    st.metric(
        "Outlier share",
        f"{outlier_share:.1%}",
        help="Share of 30,000 negative reviews remaining in topic -1 after reduction.",
        icon=":material/scatter_plot:",
        border=True,
    )
    st.metric(
        "Blind theme fit",
        "39.5%",
        help="75/190 sampled reviews matched their topic's complaint theme in blind review.",
        icon=":material/fact_check:",
        border=True,
    )

cat_cols = [c for c in non_outlier.columns if c.startswith("category_")]
with st.container(border=True):
    if cat_cols:
        melted = non_outlier.melt(
            id_vars=["topic_id", "size", "top_10_keywords"],
            value_vars=cat_cols,
            var_name="category",
            value_name="reviews",
        )
        melted["category"] = melted["category"].str.removeprefix("category_")
        fig = px.bar(
            melted,
            x="topic_id",
            y="reviews",
            color="category",
            barmode="stack",
            color_discrete_sequence=["#6366f1", "#06b6d4", "#ec4899"],
            title="Negative-Review Topic Sizes by Category (excluding outlier -1)",
            labels={"topic_id": "Topic ID", "reviews": "Review Count", "category": "Category"},
            hover_data={"top_10_keywords": True},
        )
    else:
        fig = px.bar(
            non_outlier,
            x="topic_id",
            y="size",
            color_discrete_sequence=[SENTIMENT_COLORS["neg"]],
            title="Negative-Review Topic Sizes (excluding outlier -1)",
            labels={"topic_id": "Topic ID", "size": "Review Count"},
            hover_data={"size_share": ":.1%", "top_10_keywords": True},
        )
    fig.update_layout(
        template=plotly_template(),
        font={"color": plotly_font_color()},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"t": 44, "b": 24, "l": 16, "r": 16},
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Takeaway: Most topics are dominated by one category; use ABSA for complaints.")

with st.container(border=True):
    st.dataframe(
        non_outlier[["topic_id", "size", "size_share", "top_10_keywords"]],
        width="stretch",
        hide_index=True,
        column_config={
            "topic_id": st.column_config.NumberColumn("Topic", format="%d"),
            "size": st.column_config.NumberColumn("Reviews", format="%d"),
            "size_share": st.column_config.ProgressColumn(
                "Share", min_value=0.0, max_value=1.0, format="%.1%%"
            ),
            "top_10_keywords": st.column_config.TextColumn("Top 10 keywords"),
        },
    )

st.subheader("Sample Reviews by Topic")
if examples_df is None or examples_df.empty:
    st.info("No topic examples available.")
else:
    topic_ids = sorted(non_outlier["topic_id"].astype(int).tolist())
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        chosen_topic = st.selectbox(
            "Select Topic ID",
            topic_ids,
            help="Inspect up to 5 sampled negative reviews assigned to this topic.",
        )
        assignment_filter = st.pills(
            "Assignment type",
            ["All", "Core", "Reassigned"],
            selection_mode="single",
            default="All",
            help="Filter between core HDBSCAN assignments and outlier-reassigned reviews.",
        )
    rows = examples_df.loc[examples_df["topic_id"].eq(chosen_topic)]
    if assignment_filter == "Core":
        rows = rows.loc[~rows["reassigned"].astype(bool)]
    elif assignment_filter == "Reassigned":
        rows = rows.loc[rows["reassigned"].astype(bool)]
    rows = rows.head(5)
    if rows.empty:
        st.info("No example reviews for this topic and filter.")
    else:
        for row in rows.itertuples(index=False):
            tag = "reassigned" if bool(row.reassigned) else "core"
            with st.container(border=True):
                st.caption(f"{row.category} · `{row.review_id}` · {tag}")
                st.write(row.text)
