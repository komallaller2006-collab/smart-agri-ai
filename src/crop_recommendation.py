"""Recommend a crop from soil nutrients and local weather, using a Random Forest."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configuration import (
    CROP_DATASET_PATH,
    CROP_FEATURE_LIMITS,
    CROP_FEATURES,
    CROP_MODEL_PATH,
    CROP_PROFILES_PATH,
    FIGURES_DIR,
)
from src.database import log_crop
from src.utils import format_percent, show_disclaimer

FEATURE_LABELS = {
    "N": "Nitrogen (kg/ha)",
    "P": "Phosphorus (kg/ha)",
    "K": "Potassium (kg/ha)",
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm)",
}


def load_profiles() -> dict[str, dict[str, Any]]:
    with CROP_PROFILES_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def build_training_frame(samples_per_crop: int = 40, seed: int = 42) -> pd.DataFrame:
    """Build a labelled table from the crop ranges in data/crop_profiles.json.

    These rows are typical growing conditions for a demo model. Replace the CSV
    with a lab or Kaggle crop dataset when you have field measurements.
    """
    rng = np.random.default_rng(seed)
    profiles = load_profiles()
    rows: list[dict[str, Any]] = []
    for crop, profile in profiles.items():
        for _ in range(samples_per_crop):
            row: dict[str, Any] = {"label": crop}
            for feature in CROP_FEATURES:
                low, high = profile[feature]
                span = high - low
                value = rng.uniform(low - span * 0.05, high + span * 0.05)
                low_limit, high_limit = CROP_FEATURE_LIMITS[feature]
                row[feature] = float(np.clip(value, low_limit, high_limit))
            rows.append(row)
    return pd.DataFrame(rows)


def save_correlation_figure(frame: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axis = plt.subplots(figsize=(7, 5))
    sns.heatmap(frame[CROP_FEATURES].corr(), annot=True, cmap="YlGn", fmt=".2f", ax=axis)
    axis.set_title("How the soil and weather inputs move together")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "feature_correlation.png", dpi=140)
    plt.close(figure)


def train_model(samples_per_crop: int = 40) -> Any:
    from sklearn.ensemble import RandomForestClassifier

    frame = build_training_frame(samples_per_crop)
    CROP_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CROP_DATASET_PATH, index=False)
    save_correlation_figure(frame)
    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(frame[CROP_FEATURES], frame["label"])
    CROP_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, CROP_MODEL_PATH)
    return model


def load_model():
    if not CROP_MODEL_PATH.exists():
        return train_model()
    return joblib.load(CROP_MODEL_PATH)


def validate_inputs(values: dict[str, float]) -> None:
    for feature, (low, high) in CROP_FEATURE_LIMITS.items():
        number = float(values[feature])
        if number < low or number > high:
            raise ValueError(f"{FEATURE_LABELS[feature]} must be between {low} and {high}.")


def _range_comment(feature: str, value: float, low: float, high: float) -> str:
    label = FEATURE_LABELS[feature].split(" (")[0].lower()
    if value < low:
        return f"{label} is below the usual range ({low:g}-{high:g})"
    if value > high:
        return f"{label} is above the usual range ({low:g}-{high:g})"
    return f"{label} sits inside the usual range ({low:g}-{high:g})"


def recommend_crop(values: dict[str, float]) -> dict[str, Any]:
    validate_inputs(values)
    model = load_model()
    row = pd.DataFrame([{feature: float(values[feature]) for feature in CROP_FEATURES}])
    probabilities = model.predict_proba(row)[0]
    order = np.argsort(probabilities)[::-1]
    classes = list(model.classes_)
    best = classes[order[0]]
    profiles = load_profiles()
    profile = profiles[best]
    comments = [
        _range_comment(feature, float(values[feature]), *profile[feature])
        for feature in CROP_FEATURES
    ]
    reasoning = (
        f"{best.title()} is the closest match. {profile['why']} "
        f"It is usually grown in {profile['season']}. "
        + "; ".join(comments)
        + "."
    )
    alternatives = []
    for index in order[1:3]:
        alternatives.append(
            {"crop": classes[index], "confidence": float(probabilities[index])}
        )
    second = alternatives[0]
    if second["confidence"] > 0.2 and float(probabilities[order[0]]) - second["confidence"] < 0.15:
        reasoning += (
            f" {second['crop'].title()} is close behind, so check local seed availability "
            "and the coming week's weather before you decide."
        )
    return {
        **{feature: float(values[feature]) for feature in CROP_FEATURES},
        "crop": best,
        "confidence": float(probabilities[order[0]]),
        "reasoning": reasoning,
        "alternatives": alternatives,
    }


def render_crop_page() -> None:
    import streamlit as st

    st.header("Crop recommendation")
    st.write(
        "Enter a soil test and the weather you expect this season. "
        "The model compares your numbers with typical conditions for each crop."
    )
    show_disclaimer(
        "The included model is trained on typical ranges for learning and demos. "
        "Use a local soil-test dataset before you rely on it for a planting decision."
    )
    defaults = {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "temperature": 27.0,
        "humidity": 82.0,
        "ph": 6.4,
        "rainfall": 220.0,
    }
    with st.form("crop_form"):
        columns = st.columns(2)
        values = {}
        for index, feature in enumerate(CROP_FEATURES):
            low, high = CROP_FEATURE_LIMITS[feature]
            with columns[index % 2]:
                values[feature] = st.number_input(
                    FEATURE_LABELS[feature],
                    min_value=float(low),
                    max_value=float(high),
                    value=float(defaults[feature]),
                )
        submitted = st.form_submit_button("Recommend crop", type="primary")
    if not submitted:
        return
    try:
        result = recommend_crop(values)
        log_crop(result)
    except Exception as error:
        st.error(str(error))
        return
    st.subheader(result["crop"].title())
    st.metric("Confidence", format_percent(result["confidence"]))
    st.write(result["reasoning"])
    st.write("Other crops the model considered:")
    for item in result["alternatives"]:
        st.write(f"- {item['crop'].title()}: {format_percent(item['confidence'])}")
