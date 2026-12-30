"""Leaf disease screening: image prep, CNN prediction, and a color-based fallback."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configuration import (
    DISEASE_CLASSES,
    DISEASE_KNOWLEDGE_PATH,
    DISEASE_MODEL_PATH,
    IMAGE_SIZE,
)
from src.database import log_disease
from src.gradcam import make_gradcam_heatmap, overlay_heatmap
from src.utils import ensure_sample_leaf, format_percent, pil_to_rgb_array, show_disclaimer

DISCLAIMER = (
    "This is a screening aid, not a lab test. Confirm the disease with a local "
    "agriculture officer before you buy or spray any chemical."
)


def load_disease_knowledge() -> dict[str, dict[str, str]]:
    with DISEASE_KNOWLEDGE_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize one leaf photo to the CNN input size and scale pixels to 0-1."""
    resized = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.array(resized).astype("float32") / 255.0
    return np.expand_dims(array, axis=0)


def load_cnn():
    """Load trained weights when they exist. Return None on a fresh checkout."""
    if not DISEASE_MODEL_PATH.exists():
        return None
    import tensorflow as tf

    return tf.keras.models.load_model(DISEASE_MODEL_PATH)


def build_cnn(num_classes: int = len(DISEASE_CLASSES)):
    """Small CNN used by the training script. The last conv layer is named for Grad-CAM."""
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = tf.keras.layers.Rescaling(1.0)(inputs)  # preprocessing already scales to 0-1
    x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same", name="last_conv")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def _leaf_mask(sat: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Keep the leaf and ignore a light photo background."""
    background = ((sat < 35) & (value > 215)) | (value > 248)
    leaf = (~background).astype(np.uint8) * 255
    found = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    if not contours:
        return ~background
    mask = np.zeros_like(leaf)
    cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, thickness=-1)
    return mask > 0


def _ratios(rgb: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Estimate how much of the leaf is green, spotted, powdery, or rust-coloured."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, value = cv2.split(hsv)
    leaf = _leaf_mask(sat, value)
    tissue = leaf & (sat > 25)
    green = tissue & (hue >= 35) & (hue <= 95)
    yellow = tissue & (hue >= 18) & (hue < 35)
    # Rust pustules are bright orange. Dark brown blight spots stay in the brown mask.
    rust = tissue & (hue >= 8) & (hue < 22) & (sat > 120) & (value > 150)
    brown = tissue & (hue >= 4) & (hue < 25) & (value <= 160) & ~rust
    powder = leaf & (sat <= 25) & (value > 170) & (value < 245)
    lesion = brown | yellow | rust | powder
    area = max(int(leaf.sum()), 1)
    ratios = {
        "green": float(green.sum()) / area,
        "yellow": float(yellow.sum()) / area,
        "brown": float(brown.sum()) / area,
        "rust": float(rust.sum()) / area,
        "powder": float(powder.sum()) / area,
        "lesion": float(lesion.sum()) / area,
    }
    return ratios, lesion


def highlight_lesions(rgb: np.ndarray, lesion_mask: np.ndarray) -> np.ndarray:
    overlay = rgb.copy()
    red = np.array([210, 48, 42], dtype=np.float32)
    overlay[lesion_mask] = (0.45 * overlay[lesion_mask] + 0.55 * red).astype(np.uint8)
    return overlay


def _knowledge_for(name: str, knowledge: dict[str, dict[str, str]]) -> dict[str, str]:
    return knowledge.get(name, knowledge["Leaf Spot"])


def predict_with_color_scan(image: Image.Image) -> dict[str, Any]:
    """Screen a leaf from colour and spot area when CNN weights are not available."""
    rgb = pil_to_rgb_array(image)
    rgb = cv2.resize(rgb, (256, 256))
    ratios, lesion = _ratios(rgb)
    knowledge = load_disease_knowledge()

    if ratios["lesion"] < 0.08 and ratios["green"] > 0.55:
        name, confidence = "Healthy", min(0.9, 0.55 + ratios["green"] * 0.35)
    elif ratios["powder"] > 0.08 and ratios["powder"] >= ratios["brown"]:
        name, confidence = "Powdery Mildew", min(0.8, 0.4 + ratios["powder"])
    elif ratios["rust"] > 0.07 and ratios["rust"] >= ratios["brown"]:
        name, confidence = "Rust", min(0.8, 0.42 + ratios["rust"])
    elif ratios["yellow"] > 0.18 and ratios["yellow"] > ratios["brown"] * 1.4:
        name, confidence = "Yellow Leaf Curl", min(0.75, 0.4 + ratios["yellow"])
    elif ratios["brown"] > 0.16:
        name, confidence = "Early Blight", min(0.78, 0.4 + ratios["brown"])
    elif ratios["brown"] > 0.08 and ratios["yellow"] > 0.05:
        name, confidence = "Late Blight", min(0.7, 0.38 + ratios["lesion"])
    else:
        name, confidence = "Leaf Spot", min(0.66, 0.35 + ratios["lesion"])

    facts = _knowledge_for(name, knowledge)
    return {
        "disease": name,
        "confidence": float(confidence),
        "symptoms": facts["symptoms"],
        "treatment": facts["treatment"],
        "prevention": facts["prevention"],
        "model_used": "Colour and spot scan. Train the CNN for a model-based result.",
        "heatmap": highlight_lesions(rgb, lesion),
        "heatmap_caption": "Red marks the yellow, brown, rust, or powdery area found by colour.",
        "disclaimer": DISCLAIMER,
        "ratios": ratios,
    }


def predict_with_cnn(image: Image.Image, model) -> dict[str, Any]:
    batch = preprocess_image(image)
    probabilities = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    name = DISEASE_CLASSES[index]
    facts = _knowledge_for(name, load_disease_knowledge())
    heatmap_image = None
    caption = "Grad-CAM could not be drawn for this model."
    try:
        heatmap = make_gradcam_heatmap(model, batch, "last_conv")
        preview = cv2.resize(pil_to_rgb_array(image), (256, 256))
        heatmap_image = overlay_heatmap(preview, heatmap)
        caption = "Grad-CAM: warmer colours are the area the CNN used for this class."
    except Exception as error:
        caption = f"Grad-CAM was skipped: {error}"
    return {
        "disease": name,
        "confidence": float(probabilities[index]),
        "symptoms": facts["symptoms"],
        "treatment": facts["treatment"],
        "prevention": facts["prevention"],
        "model_used": "Convolutional neural network",
        "heatmap": heatmap_image,
        "heatmap_caption": caption,
        "disclaimer": DISCLAIMER,
        "probabilities": {
            DISEASE_CLASSES[i]: float(probabilities[i]) for i in range(len(DISEASE_CLASSES))
        },
    }


def predict_disease(image: Image.Image) -> dict[str, Any]:
    try:
        model = load_cnn()
    except Exception as error:
        result = predict_with_color_scan(image)
        result["model_used"] = f"Colour scan, because the CNN could not load: {error}"
        return result
    if model is None:
        return predict_with_color_scan(image)
    return predict_with_cnn(image, model)


def render_disease_page() -> None:
    import streamlit as st

    st.header("Crop disease detection")
    st.write(
        "Upload a close photo of one leaf in daylight. The app prepares the image, "
        "estimates the problem, and shows what to look for."
    )
    show_disclaimer(DISCLAIMER)

    uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png", "webp"])
    use_sample = st.checkbox("Use the sample spotted leaf", value=uploaded is None)
    if st.button("Check leaf", type="primary"):
        try:
            if uploaded is not None and not use_sample:
                image = Image.open(uploaded)
                image_name = uploaded.name
            else:
                image = Image.open(ensure_sample_leaf())
                image_name = "sample_leaf.png"
            with st.spinner("Looking at the leaf..."):
                result = predict_disease(image)
            log_disease({**result, "image_name": image_name})
            _show_result(image, result)
        except Exception as error:
            st.error(f"Could not read that image. Use a JPG or PNG photo. Details: {error}")


def _show_result(image: Image.Image, result: dict[str, Any]) -> None:
    import streamlit as st

    left, right = st.columns(2)
    with left:
        st.image(image, caption="Uploaded leaf", use_container_width=True)
    with right:
        if result.get("heatmap") is not None:
            st.image(result["heatmap"], caption=result["heatmap_caption"], use_container_width=True)
    st.subheader(result["disease"])
    st.metric("Confidence", format_percent(result["confidence"]))
    st.caption(result["model_used"])
    st.markdown(f"**Symptoms.** {result['symptoms']}")
    st.markdown(f"**Treatment.** {result['treatment']}")
    st.markdown(f"**Prevention.** {result['prevention']}")
    if result.get("probabilities"):
        st.bar_chart(result["probabilities"])
