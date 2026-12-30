"""Summary cards, charts, history tables, and the PDF download."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.database import fetch_table, init_db, summary_counts
from src.reports import build_report_pdf, save_report
from src.utils import show_disclaimer


def _bar(frame: pd.DataFrame, x: str, y: str, title: str):
    import plotly.express as px

    figure = px.bar(frame, x=x, y=y, title=title, text_auto=True)
    figure.update_layout(xaxis_title="", yaxis_title="Count", showlegend=False)
    return figure


def render_dashboard_page() -> None:
    import streamlit as st

    st.header("Farm dashboard")
    st.write("History saved on this computer, plus a PDF you can download or share.")
    init_db()
    counts = summary_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Disease checks", counts["disease_history"])
    c2.metric("Crop plans", counts["crop_history"])
    c3.metric("Fertilizer plans", counts["fertilizer_history"])
    c4.metric("Chat messages", counts["chat_history"])

    if sum(counts.values()) == 0:
        show_disclaimer("No checks yet. Run a disease, crop, fertilizer, or chat action and come back here.")
        return

    disease = pd.DataFrame(fetch_table("disease_history", limit=200))
    crops = pd.DataFrame(fetch_table("crop_history", limit=200))
    predictions = pd.DataFrame(fetch_table("prediction_history", limit=300))

    left, right = st.columns(2)
    with left:
        if not disease.empty:
            counted = disease["disease_name"].value_counts().rename_axis("disease").reset_index(name="count")
            st.plotly_chart(_bar(counted, "disease", "count", "Diseases checked"), use_container_width=True)
        else:
            st.info("Disease chart appears after the first leaf check.")
    with right:
        if not crops.empty:
            counted = crops["recommended_crop"].value_counts().rename_axis("crop").reset_index(name="count")
            st.plotly_chart(_bar(counted, "crop", "count", "Recommended crops"), use_container_width=True)
        else:
            st.info("Crop chart appears after the first recommendation.")

    if not predictions.empty:
        predictions["day"] = predictions["created_at"].str.slice(0, 10)
        daily = predictions.groupby(["day", "module"]).size().reset_index(name="count")
        import plotly.express as px

        trend = px.bar(daily, x="day", y="count", color="module", title="Saved predictions by day")
        st.plotly_chart(trend, use_container_width=True)

    st.subheader("Recent history")
    tabs = st.tabs(["Disease", "Crops", "Fertilizer", "Chat"])
    with tabs[0]:
        st.dataframe(disease.head(15) if not disease.empty else disease, use_container_width=True, hide_index=True)
    with tabs[1]:
        st.dataframe(crops.head(15) if not crops.empty else crops, use_container_width=True, hide_index=True)
    with tabs[2]:
        fertilizer = pd.DataFrame(fetch_table("fertilizer_history", limit=15))
        st.dataframe(fertilizer, use_container_width=True, hide_index=True)
    with tabs[3]:
        chat = pd.DataFrame(fetch_table("chat_history", limit=15))
        st.dataframe(chat, use_container_width=True, hide_index=True)

    try:
        pdf_bytes = build_report_pdf()
        st.download_button(
            "Download PDF report",
            data=pdf_bytes,
            file_name="smart_agri_report.pdf",
            mime="application/pdf",
            type="primary",
        )
        if st.button("Also save a copy in reports/"):
            path = save_report()
            st.success(f"Saved {path.name}")
    except Exception as error:
        st.error(f"Could not build the PDF report. Details: {error}")
