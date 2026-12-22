"""Models page: headline F1 comparison chart, gauges, confusion matrix, and benchmark table."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.utils import (  # noqa: E402
    apply_page_style,
    load_models_summary,
    plotly_font_color,
    plotly_template,
    render_page_header,
)

st.set_page_config(page_title="Models", page_icon=":material/leaderboard:", layout="wide")
apply_page_style()
render_page_header(
    "Models & Evaluation",
    "Archived metrics from docs/results/ · single annotator · NER exploratory",
    icon=":material/leaderboard:",
)

summary = load_models_summary()
if summary is None:
    st.warning("No models_summary.json found. Run `scripts/build_dashboard_data.py`.")
    st.stop()

sent = summary.get("sentiment", {})
absa = summary.get("absa", {})
ner = summary.get("ner", {})
api = summary.get("api", {})

with st.container(horizontal=True, gap="medium"):
    if sent.get("distilbert_test"):
        st.metric(
            "DistilBERT Macro-F1",
            f"{sent['distilbert_test']['macro_f1']:.4f}",
            help="Amazon eligible test set (n=41,176) Macro-F1.",
            icon=":material/sentiment_satisfied:",
            border=True,
        )
    if absa.get("end_to_end_test"):
        st.metric(
            "ABSA End-to-End F1",
            f"{absa['end_to_end_test']['combined']['f1']:.4f}",
            help="Row-scoped exact span + polarity F1 on SemEval-2014 test.",
            icon=":material/fact_check:",
            border=True,
        )
    if api.get("benchmark") and api["benchmark"].get("runs"):
        gpu_run = next((r for r in api["benchmark"]["runs"] if r.get("device") == "cuda"), None)
        if gpu_run and gpu_run.get("analyze_p95_ms") is not None:
            st.metric(
                "GPU /analyze p95",
                f"{gpu_run['analyze_p95_ms']:.1f} ms",
                help="50 sequential /analyze calls on RTX 3050 (NER disabled).",
                icon=":material/speed:",
                border=True,
            )

rows = []
chart_rows = []
if sent.get("comparison_test"):
    comp = sent["comparison_test"]
    rows.append(
        {
            "Task": "Sentiment",
            "Model": "TF-IDF + LinearSVC (baseline)",
            "Headline Metric": "Test Macro-F1",
            "Value": f"{comp['first_macro_f1']:.4f}",
            "Source": comp["source_file"],
        }
    )
    chart_rows.append({"Model": "Sentiment Baseline", "Score": float(comp["first_macro_f1"])})
if sent.get("distilbert_test"):
    db = sent["distilbert_test"]
    rows.append(
        {
            "Task": "Sentiment",
            "Model": "DistilBERT",
            "Headline Metric": "Test Macro-F1 (95% CI)",
            "Value": (
                f"{db['macro_f1']:.4f} "
                f"[{db['macro_f1_ci_lower']:.4f}, {db['macro_f1_ci_upper']:.4f}]"
            ),
            "Source": db["source_file"],
        }
    )
    chart_rows.append({"Model": "Sentiment DistilBERT", "Score": float(db["macro_f1"])})
if absa.get("ate_test"):
    ate = absa["ate_test"]
    rows.append(
        {
            "Task": "ABSA ATE",
            "Model": "BERT Token Classifier",
            "Headline Metric": "Exact Span F1",
            "Value": f"{ate['combined']['exact_f1']:.4f}",
            "Source": ate["source_file"],
        }
    )
    chart_rows.append({"Model": "ABSA ATE", "Score": float(ate["combined"]["exact_f1"])})
if absa.get("apc_test"):
    apc = absa["apc_test"]
    rows.append(
        {
            "Task": "ABSA APC",
            "Model": "BERT Sequence-Pair",
            "Headline Metric": "Macro-F1",
            "Value": f"{apc['combined']['macro_f1']:.4f}",
            "Source": apc["source_file"],
        }
    )
    chart_rows.append({"Model": "ABSA APC", "Score": float(apc["combined"]["macro_f1"])})
if absa.get("end_to_end_test"):
    e2e = absa["end_to_end_test"]
    rows.append(
        {
            "Task": "ABSA End-to-End",
            "Model": "ATE + APC",
            "Headline Metric": "Exact Span+Polarity F1",
            "Value": f"{e2e['combined']['f1']:.4f}",
            "Source": e2e["source_file"],
        }
    )
    chart_rows.append({"Model": "ABSA End-to-End", "Score": float(e2e["combined"]["f1"])})
if ner.get("rules_test"):
    nr = ner["rules_test"]
    rows.append(
        {
            "Task": "NER (exploratory)",
            "Model": "Rules baseline",
            "Headline Metric": "Test Micro-F1",
            "Value": f"{nr['micro']['f1']:.4f}",
            "Source": nr["source_file"],
        }
    )
    chart_rows.append({"Model": "NER Rules", "Score": float(nr["micro"]["f1"])})
for label, key in (
    ("spaCy NER (5 seeds)", "spacy_test"),
    ("BERT NER (5 seeds)", "transformer_test"),
):
    if ner.get(key):
        nm = ner[key]
        ms = nm["mean_std"]["micro"]["f1"]
        rows.append(
            {
                "Task": "NER (exploratory)",
                "Model": label,
                "Headline Metric": "Test Micro-F1 (mean ± std)",
                "Value": f"{ms['mean']:.4f} ± {ms['std']:.4f}",
                "Source": nm["source_file"],
            }
        )
        chart_rows.append({"Model": label, "Score": float(ms["mean"])})

left_col, right_col = st.columns([1.3, 1.0], gap="medium")
with left_col:
    if chart_rows:
        with st.container(border=True):
            cdf = pd.DataFrame(chart_rows).sort_values("Score", ascending=True)
            fig_scores = px.bar(
                cdf,
                x="Score",
                y="Model",
                orientation="h",
                color="Score",
                color_continuous_scale=["#6366f1", "#38bdf8", "#10b981"],
                title="Headline F1 Scores Across Tasks",
                labels={"Score": "F1 Score", "Model": "Model"},
                text_auto=".3f",
            )
            fig_scores.update_layout(
                xaxis={"range": [0, 1]},
                template=plotly_template(),
                font={"color": plotly_font_color()},
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin={"t": 44, "b": 24, "l": 16, "r": 16},
            )
            st.plotly_chart(fig_scores, width="stretch")
            st.caption(
                "Takeaway: ABSA performs strongest; NER remains exploratory on 100 test rows."
            )

with right_col:
    cm = sent.get("distilbert_confusion_matrix_test")
    if cm:
        with st.container(border=True):
            fig_cm = px.imshow(
                cm["matrix"],
                x=cm["labels"],
                y=cm["labels"],
                text_auto=True,
                color_continuous_scale=["#1e1b4b", "#6366f1", "#38bdf8", "#a5f3fc"],
                title="DistilBERT Test Confusion Matrix",
                labels={"x": "Predicted", "y": "True", "color": "Count"},
            )
            fig_cm.update_layout(
                template=plotly_template(),
                font={"color": plotly_font_color()},
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin={"t": 44, "b": 24, "l": 16, "r": 16},
            )
            st.plotly_chart(fig_cm, width="stretch")
            st.caption("Takeaway: Neutral reviews account for most misclassifications.")

if api.get("benchmark"):
    bench = api["benchmark"]
    g_col, t_col = st.columns([1.0, 1.3], gap="medium")
    with g_col:
        gpu_run = next((r for r in bench.get("runs", []) if r.get("device") == "cuda"), None)
        if gpu_run and gpu_run.get("analyze_p95_ms") is not None:
            with st.container(border=True):
                fig_g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=float(gpu_run["analyze_p95_ms"]),
                        number={"suffix": " ms"},
                        title={"text": "GPU /analyze p95 vs 500 ms target"},
                        gauge={
                            "axis": {"range": [0, 600]},
                            "bar": {"color": "#10b981"},
                            "threshold": {
                                "line": {"color": "#ef4444", "width": 3},
                                "value": 500,
                            },
                        },
                    )
                )
                fig_g.update_layout(
                    template=plotly_template(),
                    font={"color": plotly_font_color()},
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin={"t": 50, "b": 16, "l": 24, "r": 24},
                    height=260,
                )
                st.plotly_chart(fig_g, width="stretch")
    with t_col:
        with st.container(border=True):
            st.subheader("API Latency Benchmark")
            st.dataframe(pd.DataFrame(bench["runs"]), width="stretch", hide_index=True)
            st.caption(
                f"Hardware: {bench.get('hardware')} | Limitations: {bench.get('limitations')}"
            )

with st.container(border=True):
    st.subheader("Benchmark Summary Table")
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with st.container(border=True):
    st.subheader("Limitations")
    st.markdown(
        "- **Single annotator:** Gold sentiment and NER labels were annotated by one annotator.\n"
        "- **Rating-derived labels:** Sentiment training/test labels come from 1-5 star ratings.\n"
        "- **Single seed:** Sentiment DistilBERT and ABSA ATE/APC were trained on one seed.\n"
        "- **NER exploratory:** NER models use 150 train / 50 dev / 100 test reviews."
    )

superseded = summary.get("superseded", [])
with st.expander(f"Superseded results ({len(superseded)} files)"):
    for item in superseded:
        st.json(item)
