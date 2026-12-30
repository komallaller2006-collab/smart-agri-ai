"""Paths, model names, and settings shared by every module."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"
ASSETS_DIR = ROOT / "assets"

DB_PATH = DATA_DIR / "agri_assistant.db"
CROP_PROFILES_PATH = DATA_DIR / "crop_profiles.json"
CROP_DATASET_PATH = DATA_DIR / "crop_recommendation.csv"
CROP_MODEL_PATH = MODELS_DIR / "crop_recommender.joblib"
DISEASE_KNOWLEDGE_PATH = DATA_DIR / "disease_knowledge.json"
KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
DISEASE_MODEL_PATH = MODELS_DIR / "disease_cnn.keras"
SAMPLE_LEAF_PATH = ASSETS_DIR / "sample_leaf.png"

IMAGE_SIZE = (128, 128)
DISEASE_CLASSES = [
    "Healthy",
    "Early Blight",
    "Late Blight",
    "Leaf Spot",
    "Powdery Mildew",
    "Rust",
    "Bacterial Spot",
    "Yellow Leaf Curl",
]

# Soil and weather inputs accepted by the crop form.
CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CROP_FEATURE_LIMITS = {
    "N": (0, 200),
    "P": (0, 200),
    "K": (0, 250),
    "temperature": (0, 50),
    "humidity": (0, 100),
    "ph": (3.0, 10.0),
    "rainfall": (0, 400),
}


def get_setting(name: str, default: str = "") -> str:
    """Read an environment variable, then a Streamlit secret if one exists."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    secrets_file = ROOT / ".streamlit" / "secrets.toml"
    if not secrets_file.exists():
        return default
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        return default
    return default


def llm_settings() -> dict | None:
    """Return chat-API settings, or None when the app should stay offline."""
    custom_key = get_setting("AGRI_LLM_API_KEY")
    if custom_key:
        return {
            "api_key": custom_key,
            "base_url": get_setting("AGRI_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            "model": get_setting("AGRI_LLM_MODEL", "gpt-4o-mini"),
            "provider": "custom",
        }
    openai_key = get_setting("OPENAI_API_KEY")
    if openai_key:
        return {
            "api_key": openai_key,
            "base_url": "https://api.openai.com/v1",
            "model": get_setting("AGRI_LLM_MODEL", "gpt-4o-mini"),
            "provider": "openai",
        }
    hf_token = get_setting("HF_TOKEN")
    if hf_token:
        return {
            "api_key": hf_token,
            "base_url": "https://router.huggingface.co/v1",
            "model": get_setting("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
            "provider": "huggingface",
        }
    return None
