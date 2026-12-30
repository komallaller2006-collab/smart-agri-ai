"""Smart Agriculture AI — Streamlit entry point.

Run from the project folder:

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.chatbot import render_chat_page
from src.crop_recommendation import render_crop_page
from src.dashboard import render_dashboard_page
from src.database import init_db
from src.disease_detection import render_disease_page
from src.fertilizer_recommendation import render_fertilizer_page
from src.utils import inject_styles
from src.weather_service import render_weather_page

PAGES = {
    "Dashboard": render_dashboard_page,
    "Disease detection": render_disease_page,
    "Crop recommendation": render_crop_page,
    "Fertilizer advice": render_fertilizer_page,
    "Weather": render_weather_page,
    "Farmer chat": render_chat_page,
}


def main() -> None:
    st.set_page_config(
        page_title="Smart Agriculture AI",
        page_icon="🌱",
        layout="wide",
    )
    inject_styles()
    try:
        init_db()
    except Exception as error:
        st.error(f"The local database could not be opened. Details: {error}")
        return

    st.sidebar.title("Smart Agriculture AI")
    st.sidebar.caption("Leaf checks, crop choice, weather, and a farmer chat.")
    page_name = st.sidebar.radio("Open a module", list(PAGES))
    st.sidebar.divider()
    st.sidebar.caption(
        "Educational tool. Confirm sprays and fertilizer with a local agriculture officer."
    )
    try:
        PAGES[page_name]()
    except Exception as error:
        st.error(f"This page hit an unexpected error. Details: {error}")


if __name__ == "__main__":
    main()
