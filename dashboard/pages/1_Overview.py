"""Overview page: period control, KPI sparklines, Sankey flow, donut, and trend chart."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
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

st.set_page_config(page_title="Overview", page_icon=":material/insights:", layout="wide")
apply_page_style()
render_page_header(
    "Overview",
    "Rating-derived labels, train+val · test data is never read",
    icon=":material/insights:",
)

sent_df = load_parquet("sentiment_by_category.parquet")
aspect_df = load_parquet("aspect_summary.parquet")
trend_df = load_parquet("sentiment_trend.parquet")

if sent_df is None or sent_df.empty:
    st.warning("No sentiment aggregate data found. Run `scripts/build_dashboard_data.py`.")
    st.stop()

categories = sorted(sent_df["category"].unique().tolist())
with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
    selected_cats = st.pills(
        "Categories",
        categories,
        selection_mode="multi",
        default=categories,
        help="Filter KPIs and charts by product category (applies to this page only).",
    )
    period = st.segmented_control(
        "Trend window",
        ["6M", "12M", "24M", "All"],
        default="24M",
        help="Number of recent months shown in the trend chart and KPI sparklines.",
    )
if not selected_cats:
    st.info("Select at least one category above.")
    st.stop()

filtered = sent_df.loc[sent_df["category"].isin(selected_cats)]
total_reviews = int(filtered["count"].sum())
neg_reviews = int(filtered.loc[filtered["label"].eq("neg"), "count"].sum())
pos_reviews = int(filtered.loc[filtered["label"].eq("pos"), "count"].sum())
neg_share = neg_reviews / total_reviews if total_reviews else 0.0
pos_share = pos_reviews / total_reviews if total_reviews else 0.0
aspects_extracted = 0
if aspect_df is not None and not aspect_df.empty:
    aspects_extracted = int(
        aspect_df.loc[aspect_df["category"].isin(selected_cats), "mentions"].sum()
    )

period_months = {"6M": 6, "12M": 12, "24M": 24}.get(str(period))
neg_spark: list[float] | None = None
pos_spark: list[float] | None = None
trend_window = None
if trend_df is not None and not trend_df.empty:
    t_filt = trend_df.loc[trend_df["category"].isin(selected_cats)]
    if not t_filt.empty:
        all_months = sorted(t_filt["month"].unique())
        keep_months = all_months[-period_months:] if period_months else all_months
        trend_window = t_filt.loc[t_filt["month"].isin(keep_months)]
        monthly = trend_window.groupby(["month", "label"], as_index=False)["count"].sum()
        totals = monthly.groupby("month")["count"].transform("sum")
        monthly["share"] = monthly["count"] / totals
        neg_spark = monthly.loc[monthly["label"].eq("neg")].sort_values("month")["share"].tolist()
        pos_spark = monthly.loc[monthly["label"].eq("pos")].sort_values("month")["share"].tolist()

with st.container(horizontal=True, gap="medium"):
    st.metric(
        "Reviews analysed",
        f"{total_reviews:,}",
        help="Eligible Amazon TRAIN+VAL reviews in selected categories.",
        icon=":material/reviews:",
        border=True,
    )
    st.metric(
        "Positive share",
        f"{pos_share:.1%}",
        help="Fraction of selected reviews rated 4-5 stars ('pos').",
        icon=":material/thumb_up:",
        border=True,
        chart_data=pos_spark if pos_spark else None,
        chart_type="area",
    )
    st.metric(
        "Negative share",
        f"{neg_share:.1%}",
        help="Fraction of selected reviews rated 1-2 stars ('neg').",
        icon=":material/thumb_down:",
        border=True,
        chart_data=neg_spark if neg_spark else None,
        chart_type="bar",
    )
    st.metric(
        "Aspects extracted",
        f"{aspects_extracted:,}",
        help="Total ABSA aspect mentions across selected categories (min_mentions >= 30).",
        icon=":material/label:",
        border=True,
    )

# Row 1: Stacked sentiment bar + Donut share
left_col, right_col = st.columns([1.35, 1.0], gap="medium")
with left_col:
    with st.container(border=True):
        st.subheader("Sentiment by category")
        fig_dist = px.bar(
            filtered,
            x="category",
            y="share",
            color="label",
            barmode="stack",
            color_discrete_map=SENTIMENT_COLORS,
            title="Sentiment Share (rating-derived labels, train+val)",
            labels={"category": "Category", "share": "Review Share", "label": "Sentiment"},
            hover_data={"count": True, "share": ":.1%"},
        )
        fig_dist.update_layout(
            hovermode="x unified",
            template=plotly_template(),
            font={"color": plotly_font_color()},
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin={"t": 44, "b": 24, "l": 16, "r": 16},
        )
        st.plotly_chart(fig_dist, width="stretch")
        neg_by_cat = filtered.loc[filtered["label"].eq("neg")].sort_values("share", ascending=False)
        if not neg_by_cat.empty:
            top_cat = neg_by_cat.iloc[0]
            st.caption(
                f"Takeaway: {top_cat['category']} has the highest negative share "
                f"({float(top_cat['share']):.1%}) among selected categories."
            )
        else:
            st.caption("Takeaway: Positive reviews dominate all selected categories.")

with right_col:
    with st.container(border=True):
        st.subheader("Overall sentiment mix")
        overall = filtered.groupby("label", as_index=False)["count"].sum()
        fig_donut = px.pie(
            overall,
            names="label",
            values="count",
            hole=0.6,
            color="label",
            color_discrete_map=SENTIMENT_COLORS,
            title="Total Reviews by Polarity",
        )
        fig_donut.update_layout(
            template=plotly_template(),
            font={"color": plotly_font_color()},
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin={"t": 44, "b": 16, "l": 16, "r": 16},
            annotations=[
                {
                    "text": f"{total_reviews:,}<br>reviews",
                    "showarrow": False,
                    "font": {"size": 14, "color": plotly_font_color()},
                }
            ],
        )
        st.plotly_chart(fig_donut, width="stretch")
        st.caption("Takeaway: Star-rating imbalance skews heavily toward positive reviews.")

# Row 2: Sankey flow + Monthly trend
sankey_col, trend_col = st.columns([1.0, 1.35], gap="medium")
with sankey_col:
    with st.container(border=True):
        st.subheader("Category → sentiment flow")
        sent_labels = [lbl for lbl in ("pos", "neu", "neg") if lbl in set(filtered["label"])]
        nodes = [*selected_cats, *sent_labels]
        node_idx = {name: i for i, name in enumerate(nodes)}
        cat_palette = ["#6366f1", "#06b6d4", "#a855f7", "#38bdf8"]
        node_colors = [cat_palette[i % len(cat_palette)] for i in range(len(selected_cats))] + [
            SENTIMENT_COLORS[lbl] for lbl in sent_labels
        ]
        link_rgba = {
            "pos": "rgba(16, 185, 129, 0.38)",
            "neu": "rgba(148, 163, 184, 0.30)",
            "neg": "rgba(244, 63, 94, 0.42)",
        }
        sources = [node_idx[str(r.category)] for r in filtered.itertuples(index=False)]
        targets = [node_idx[str(r.label)] for r in filtered.itertuples(index=False)]
        values = [int(r.count) for r in filtered.itertuples(index=False)]
        link_colors = [
            link_rgba.get(str(r.label), "rgba(99,102,241,0.3)")
            for r in filtered.itertuples(index=False)
        ]
        fig_sankey = go.Figure(
            data=[
                go.Sankey(
                    node={"label": nodes, "color": node_colors, "pad": 16, "thickness": 18},
                    link={
                        "source": sources,
                        "target": targets,
                        "value": values,
                        "color": link_colors,
                    },
                )
            ]
        )
        fig_sankey.update_layout(
            title="Review Flow (Category to Rating Label)",
            template=plotly_template(),
            font={"color": plotly_font_color()},
            paper_bgcolor="rgba(0,0,0,0)",
            margin={"t": 44, "b": 16, "l": 12, "r": 12},
        )
        st.plotly_chart(fig_sankey, width="stretch")
        st.caption("Takeaway: All three categories feed a similar share of negative reviews.")

with trend_col:
    with st.container(border=True):
        st.subheader("Negative share trend")
        if trend_window is not None and not trend_window.empty:
            fig_trend = px.line(
                trend_window.loc[trend_window["label"].eq("neg")],
                x="month",
                y="share",
                color="category",
                title=f"Monthly Negative Share ({period} window, train+val)",
                labels={"month": "Month", "share": "Negative Share", "category": "Category"},
                hover_data={"count": True, "share": ":.1%"},
            )
            fig_trend.update_layout(
                hovermode="x unified",
                template=plotly_template(),
                font={"color": plotly_font_color()},
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin={"t": 44, "b": 24, "l": 16, "r": 16},
            )
            st.plotly_chart(fig_trend, width="stretch")
            st.caption("Takeaway: Monthly negative share tracks category shifts over time.")
        else:
            st.info("Sentiment trend is unavailable because no timestamp column was present.")
