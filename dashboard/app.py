"""Streamlit entry point with top horizontal navigation (Nimbus BI-inspired layout)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="CFIP · Customer Feedback Intelligence",
    page_icon=":material/insights:",
    layout="wide",
)

pages = [
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/insights:", default=True),
    st.Page("pages/2_Aspects.py", title="Aspects", icon=":material/category:"),
    st.Page("pages/3_Topics.py", title="Topics", icon=":material/hub:"),
    st.Page("pages/4_Try_it.py", title="Try it", icon=":material/psychology:"),
    st.Page("pages/5_Models.py", title="Models", icon=":material/leaderboard:"),
]
nav = st.navigation(pages, position="top")
nav.run()
