"""Small helpers used by more than one page."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configuration import SAMPLE_LEAF_PATH


def inject_styles() -> None:
    import streamlit as st

    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.1rem; padding-bottom: 2rem;}
        div[data-testid="stMetric"] {
            background: #f3f8f1;
            border: 1px solid #d5e6d2;
            border-radius: 12px;
            padding: 10px 12px;
        }
        .agri-note {
            background: #fff8e8;
            border-left: 4px solid #e0a106;
            padding: 0.7rem 0.9rem;
            border-radius: 8px;
            margin: 0.4rem 0 0.8rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_disclaimer(text: str) -> None:
    import streamlit as st

    st.markdown(f'<div class="agri-note">{text}</div>', unsafe_allow_html=True)


def ensure_sample_leaf() -> Path:
    """Create a simple demo leaf so the disease page works before a farmer uploads a photo."""
    SAMPLE_LEAF_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SAMPLE_LEAF_PATH.exists():
        return SAMPLE_LEAF_PATH

    image = Image.new("RGB", (320, 420), (245, 246, 240))
    draw = ImageDraw.Draw(image)
    draw.ellipse((70, 30, 250, 390), fill=(62, 130, 58))
    draw.polygon([(160, 30), (168, 200), (152, 200)], fill=(86, 64, 36))
    for center, radius in [((120, 140), 28), ((185, 200), 34), ((135, 270), 26), ((175, 320), 18)]:
        x, y = center
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(112, 72, 32))
        draw.ellipse((x - radius // 3, y - radius // 3, x + radius // 3, y + radius // 3), fill=(78, 48, 22))
    for point in [(150, 110), (168, 165), (128, 230), (188, 250)]:
        x, y = point
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(196, 164, 48))
    image.save(SAMPLE_LEAF_PATH)
    return SAMPLE_LEAF_PATH


def pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"))


def format_percent(confidence: float | None) -> str:
    if confidence is None:
        return "n/a"
    return f"{confidence * 100:.1f}%"
