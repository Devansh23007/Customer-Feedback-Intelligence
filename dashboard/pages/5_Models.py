"""Models page: archived evaluation metrics, confusion matrix, latency, and limitations."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.utils import load_models_summary  # noqa: E402

st.set_page_config(page_title="Models", layout="wide")
st.title("Models & Evaluation")

summary = load_models_summary()
if summary is None:
    st.warning("No models_summary.json found. Run `scripts/build_dashboard_data.py`.")
    st.stop()

sent = summary.get("sentiment", {})
absa = summary.get("absa", {})
ner = summary.get("ner", {})
api = summary.get("api", {})

rows = []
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

st.subheader("Benchmark Summary")
if rows:
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

cm = sent.get("distilbert_confusion_matrix_test")
if cm:
    fig_cm = px.imshow(
        cm["matrix"],
        x=cm["labels"],
        y=cm["labels"],
        text_auto=True,
        color_continuous_scale="Blues",
        title="DistilBERT Sentiment Test Confusion Matrix",
        labels={"x": "Predicted", "y": "True", "color": "Count"},
    )
    st.plotly_chart(fig_cm, use_container_width=True)
    st.caption("Takeaway: Neutral reviews account for most misclassifications.")

if api.get("benchmark"):
    st.subheader("API Latency Benchmark")
    bench = api["benchmark"]
    st.dataframe(pd.DataFrame(bench["runs"]), use_container_width=True, hide_index=True)
    st.caption(f"Hardware: {bench.get('hardware')} | Limitations: {bench.get('limitations')}")

st.subheader("Limitations")
st.markdown(
    "- **Single annotator:** Gold sentiment and NER labels were annotated by a single annotator.\n"
    "- **Rating-derived labels:** Sentiment training/test labels come from 1-5 star ratings.\n"
    "- **Single seed:** Sentiment DistilBERT and ABSA ATE/APC were trained on one seed.\n"
    "- **NER exploratory:** NER models are exploratory on 150 train / 50 dev / 100 test reviews."
)

superseded = summary.get("superseded", [])
with st.expander(f"Superseded results ({len(superseded)} files)"):
    for item in superseded:
        st.json(item)
