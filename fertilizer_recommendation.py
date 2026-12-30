"""Plain-language fertilizer advice from a crop choice and an NPK soil test."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configuration import CROP_FEATURE_LIMITS
from src.crop_recommendation import load_profiles
from src.database import log_fertilizer
from src.utils import show_disclaimer


def _gap_level(value: float, low: float, high: float) -> str:
    if value < low:
        gap = (low - value) / max(low, 1)
        return "very low" if gap > 0.35 else "low"
    if value > high:
        return "high"
    return "ok"


def recommend_fertilizer(crop: str, nitrogen: float, phosphorus: float, potassium: float, ph: float) -> dict[str, Any]:
    profiles = load_profiles()
    crop_key = crop.strip().lower()
    if crop_key not in profiles:
        known = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown crop '{crop}'. Choose one of: {known}.")
    for name, value, low, high in (
        ("Nitrogen", nitrogen, *CROP_FEATURE_LIMITS["N"]),
        ("Phosphorus", phosphorus, *CROP_FEATURE_LIMITS["P"]),
        ("Potassium", potassium, *CROP_FEATURE_LIMITS["K"]),
        ("pH", ph, *CROP_FEATURE_LIMITS["ph"]),
    ):
        if value < low or value > high:
            raise ValueError(f"{name} must be between {low} and {high}.")

    profile = profiles[crop_key]
    nitrogen_state = _gap_level(nitrogen, *profile["N"])
    phosphorus_state = _gap_level(phosphorus, *profile["P"])
    potassium_state = _gap_level(potassium, *profile["K"])
    actions: list[str] = []

    if nitrogen_state == "very low":
        actions.append("Nitrogen is well short. Apply urea at about 40 to 60 kg per acre, split into two doses.")
    elif nitrogen_state == "low":
        actions.append("Nitrogen is a bit low. Apply urea at about 20 to 40 kg per acre on moist soil.")
    elif nitrogen_state == "high":
        actions.append("Nitrogen is already high. Do not add more urea. Extra nitrogen makes plants soft and attractive to pests.")
    else:
        actions.append("Nitrogen is in the usual range for this crop. Skip extra urea for now.")

    if phosphorus_state in {"low", "very low"}:
        dose = "40 to 50" if phosphorus_state == "very low" else "20 to 40"
        actions.append(
            f"Phosphorus is {phosphorus_state}. Apply DAP at about {dose} kg per acre near sowing, then mix it into the soil."
        )
    elif phosphorus_state == "high":
        actions.append("Phosphorus is high. Do not add more DAP this season.")
    else:
        actions.append("Phosphorus looks adequate. No extra DAP is needed from these numbers.")

    if potassium_state in {"low", "very low"}:
        dose = "25 to 40" if potassium_state == "very low" else "15 to 25"
        actions.append(f"Potassium is {potassium_state}. Apply MOP (muriate of potash) at about {dose} kg per acre.")
    elif potassium_state == "high":
        actions.append("Potassium is high. More potash will not help this season.")
    else:
        actions.append("Potassium is in range. You can skip MOP unless the crop is banana or potato and a lab test says otherwise.")

    if ph < 5.5:
        actions.append("Soil is acidic. Ask about agricultural lime. Lime changes pH slowly, so apply it before sowing, not with the seed.")
    elif ph > 8.0:
        actions.append("Soil is alkaline. Gypsum and compost usually help more than another bag of NPK.")
    else:
        actions.append("pH is in a workable range for most field crops.")

    advice = (
        "Before sowing, add 2 to 4 tonnes of well-rotted compost per acre if you have it. "
        "Put fertilizer on moist soil and keep granules away from tender stems. "
        "Wear gloves, and store bags away from children, animals, grain, and drinking water. "
        "If heavy rain is due, wait. Rain washes fertilizer into drains. "
        "These doses are a teaching guide from your numbers, not a prescription."
    )
    recommendation = " ".join(actions)
    return {
        "crop": crop_key,
        "N": nitrogen,
        "P": phosphorus,
        "K": potassium,
        "ph": ph,
        "recommendation": recommendation,
        "advice": advice,
    }


def render_fertilizer_page() -> None:
    import streamlit as st

    st.header("Fertilizer recommendation")
    st.write("Pick the crop you plan to grow and enter the soil test. The advice uses simple field language.")
    show_disclaimer(
        "Confirm the dose with a soil-testing lab or the local agriculture office before you buy fertilizer."
    )
    profiles = load_profiles()
    with st.form("fertilizer_form"):
        crop = st.selectbox("Crop", options=sorted(profiles), format_func=str.title)
        col1, col2 = st.columns(2)
        with col1:
            nitrogen = st.number_input("Nitrogen (kg/ha)", min_value=0.0, max_value=200.0, value=40.0)
            phosphorus = st.number_input("Phosphorus (kg/ha)", min_value=0.0, max_value=200.0, value=20.0)
        with col2:
            potassium = st.number_input("Potassium (kg/ha)", min_value=0.0, max_value=250.0, value=25.0)
            ph = st.number_input("Soil pH", min_value=3.0, max_value=10.0, value=7.8, step=0.1)
        submitted = st.form_submit_button("Suggest fertilizer", type="primary")
    if not submitted:
        return
    try:
        result = recommend_fertilizer(crop, nitrogen, phosphorus, potassium, ph)
        log_fertilizer(result)
    except Exception as error:
        st.error(str(error))
        return
    st.subheader(result["crop"].title())
    for sentence in result["recommendation"].split(". "):
        if sentence:
            st.write(f"- {sentence.rstrip('.')}.")
    st.markdown("**How to apply it**")
    st.write(result["advice"])
