"""Aspects page: search, bubble scatter, ProgressColumn table, heatmap, and review cards."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.utils import (  # noqa: E402
    apply_page_style,
    load_parquet,
    plotly_font_color,
    plotly_template,
    render_page_header,
)

st.set_page_config(page_title="Aspects", page_icon=":material/category:", layout="wide")
apply_page_style()
render_page_header(
    "Aspects",
    "Primary ABSA complaint view · SemEval-trained ATE + APC over Amazon TRAIN+VAL",
    icon=":material/category:",
)

aspect_df = load_parquet("aspect_summary.parquet")
examples_df = load_parquet("aspect_examples.parquet")

if aspect_df is None or aspect_df.empty:
    st.warning("No aspect summary data found. Run `scripts/build_dashboard_data.py`.")
    st.stop()

categories = ["ALL", *sorted(c for c in aspect_df["category"].unique() if c != "ALL")]
with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
    selected_cat = st.pills(
        "Category",
        categories,
        selection_mode="single",
        default="ALL",
        help="Choose ALL for cross-category totals or focus on one category (this page only).",
    )
    if selected_cat is None:
        selected_cat = "ALL"
    search_q = st.text_input(
        "Search aspects",
        placeholder="e.g. battery, scent, lid",
        label_visibility="collapsed",
        help="Filter canonical aspects by substring match.",
    )
    with st.popover("Filters", icon=":material/tune:"):
        min_mentions = st.slider(
            "Minimum mentions",
            min_value=30,
            max_value=1000,
            value=100,
            help="Exclude aspects with fewer total mentions than this threshold.",
        )

filtered = aspect_df.loc[
    aspect_df["category"].eq(selected_cat) & aspect_df["mentions"].ge(min_mentions)
].copy()
if search_q.strip():
    filtered = filtered.loc[
        filtered["canonical_aspect"].astype(str).str.contains(search_q.strip(), case=False)
    ]
if filtered.empty:
    st.info("No aspects match the current filters.")
    st.stop()

filtered["pos_share"] = filtered["pos"] / filtered["mentions"]
filtered["neu_share"] = filtered["neu"] / filtered["mentions"]

with st.container(horizontal=True, gap="medium"):
    st.metric(
        "Matching aspects",
        f"{len(filtered):,}",
        help="Number of canonical aspects meeting the current filters.",
        icon=":material/filter_list:",
        border=True,
    )
    st.metric(
        "Negative mentions",
        f"{int(filtered['neg'].sum()):,}",
        help="Total negative aspect mentions across matching aspects.",
        icon=":material/report_problem:",
        border=True,
    )
    st.metric(
        "Highest neg share",
        f"{float(filtered['neg_share'].max()):.1%}",
        help="Maximum negative mention share among the filtered aspects.",
        icon=":material/trending_up:",
        border=True,
    )

# Row 1: Volume vs Negative Share bubble chart + Top 10 negative bar
col_scatter, col_bar = st.columns([1.2, 1.0], gap="medium")
with col_scatter:
    with st.container(border=True):
        fig_bubble = px.scatter(
            filtered,
            x="mentions",
            y="neg_share",
            size="review_count",
            color="neg_share",
            color_continuous_scale=[
                "#10b981",
                "#38bdf8",
                "#f59e0b",
                "#f43f5e",
            ],
            hover_name="canonical_aspect",
            hover_data={"pos": True, "neu": True, "neg": True, "review_count": True},
            log_x=True,
            title=f"Aspect Volume vs. Negative Share ({selected_cat})",
            labels={"mentions": "Mentions (log scale)", "neg_share": "Negative Share"},
        )
        fig_bubble.update_layout(
            template=plotly_template(),
            font={"color": plotly_font_color()},
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin={"t": 44, "b": 24, "l": 16, "r": 16},
        )
        st.plotly_chart(fig_bubble, width="stretch")
        st.caption("Takeaway: Upper-right bubbles combine high volume with high complaint rate.")

with col_bar:
    with st.container(border=True):
        top_neg = filtered.sort_values(["neg", "mentions"], ascending=[False, False]).head(10)
        fig_bar = px.bar(
            top_neg.sort_values("neg", ascending=True),
            x="neg",
            y="canonical_aspect",
            orientation="h",
            color="neg",
            color_continuous_scale=["#6366f1", "#a855f7", "#f43f5e"],
            title=f"Top 10 Negative Aspects ({selected_cat})",
            labels={"neg": "Negative Mentions", "canonical_aspect": "Aspect"},
            hover_data={"mentions": True, "neg_share": ":.1%"},
        )
        fig_bar.update_layout(
            template=plotly_template(),
            font={"color": plotly_font_color()},
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin={"t": 44, "b": 24, "l": 16, "r": 16},
        )
        st.plotly_chart(fig_bar, width="stretch")
        st.caption("Takeaway: Top complaint drivers reflect high-volume product attributes.")

# Row 2: Rich ProgressColumn table + Top 15 Heatmap
tbl_col, heat_col = st.columns([1.1, 1.0], gap="medium")
with tbl_col:
    with st.container(border=True):
        st.subheader("Aspect explorer")
        display_df = filtered.sort_values(["neg", "mentions"], ascending=[False, False])[
            ["canonical_aspect", "mentions", "neg", "pos_share", "neg_share", "review_count"]
        ]
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "canonical_aspect": st.column_config.TextColumn("Aspect"),
                "mentions": st.column_config.NumberColumn("Mentions", format="%d"),
                "neg": st.column_config.NumberColumn("Neg", format="%d"),
                "pos_share": st.column_config.ProgressColumn(
                    "Pos share", min_value=0.0, max_value=1.0, format="%.0%%"
                ),
                "neg_share": st.column_config.ProgressColumn(
                    "Neg share", min_value=0.0, max_value=1.0, format="%.0%%"
                ),
                "review_count": st.column_config.NumberColumn("Reviews", format="%d"),
            },
        )

with heat_col:
    with st.container(border=True):
        heat_src = filtered.sort_values("mentions", ascending=False).head(15).copy()
        heat_matrix = heat_src.set_index("canonical_aspect")[
            ["pos_share", "neu_share", "neg_share"]
        ]
        fig_heat = px.imshow(
            heat_matrix,
            text_auto=".0%",
            color_continuous_scale=[
                "#10b981",
                "#38bdf8",
                "#f59e0b",
                "#f43f5e",
            ],
            title=f"Aspect Polarity Share Heatmap (Top 15, {selected_cat})",
            labels={"x": "Sentiment Share", "y": "Aspect", "color": "Share"},
        )
        fig_heat.update_layout(
            template=plotly_template(),
            font={"color": plotly_font_color()},
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin={"t": 44, "b": 24, "l": 16, "r": 16},
        )
        st.plotly_chart(fig_heat, width="stretch")
        st.caption("Takeaway: Negative share flags pain points even at lower mention volume.")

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
        with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
            chosen_aspect = st.selectbox(
                "Select aspect",
                avail_aspects,
                help="Pick one of the top-40 aspects to inspect sample reviews.",
            )
            chosen_polarity = st.pills(
                "Polarity",
                ["neg", "neu", "pos"],
                selection_mode="single",
                default="neg",
                help="Filter review snippets by predicted aspect polarity.",
            )
            if chosen_polarity is None:
                chosen_polarity = "neg"
        rows = ex_filtered.loc[
            ex_filtered["canonical_aspect"].eq(chosen_aspect)
            & ex_filtered["polarity"].eq(chosen_polarity)
        ].head(5)
        if rows.empty:
            st.info("No examples for this aspect and polarity.")
        else:
            for row in rows.itertuples(index=False):
                with st.container(border=True):
                    st.caption(f"{row.category} · `{row.review_id}` · {chosen_polarity}")
                    st.write(row.text)
