"""Streamlit entry point for Customer Feedback Intelligence Platform."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Customer Feedback Intelligence", layout="wide")
st.title("Customer Feedback Intelligence Platform")
st.markdown(
    "Navigate using the sidebar pages: **Overview**, **Aspects**, **Topics**, "
    "**Try it**, and **Models**."
)
st.info("All dashboard charts use precomputed TRAIN+VAL aggregates; test data is never read.")
