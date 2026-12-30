# Smart Agriculture AI

A local agriculture assistant for a GitHub portfolio. It checks a leaf photo, suggests a crop from soil and weather numbers, explains fertilizer in plain language, shows a 7-day forecast, and answers farmer questions in English, Hindi, or simple Haryanvi.

The app runs without paid API keys. A convolutional neural network and a hosted chat model are optional upgrades.

## What you can do

| Module | What it does |
| --- | --- |
| Disease detection | Preprocesses a leaf photo, predicts a disease, shows confidence, symptoms, treatment, and prevention. Draws the spotted area. Uses Grad-CAM when CNN weights exist. |
| Crop recommendation | Takes nitrogen, phosphorus, potassium, temperature, humidity, rainfall, and pH. Returns the best crop, confidence, and a short reason. |
| Fertilizer advice | Compares the soil test with that crop's usual range and explains what to apply. |
| Weather | Current temperature, humidity, rain, and wind, plus a 7-day forecast from Open-Meteo. |
| Farmer chat | Retrieval-augmented answers from a small knowledge base. Optional LangChain or Hugging Face / OpenAI-compatible API. |
| Dashboard | History cards, charts, and a PDF report. |

## Folder structure

```
app.py                  Streamlit entry point
configuration.py        Paths, labels, and API settings
requirements.txt        Packages needed to run the app
requirements-ai.txt     TensorFlow, FAISS, LangChain (Python 3.10–3.12)
src/                    One file per feature
data/                   Crop ranges, disease notes, chat knowledge
models/                 Saved crop model and optional CNN weights
notebooks/              Short training and demo notebooks
figures/                Correlation chart from crop training
reports/                PDF copies you save from the dashboard
assets/                 Sample leaf image
```

## Run it locally

Use Python 3.10 or newer. This project was checked on Python 3.15 for the core app. TensorFlow, FAISS, and LangChain are more reliable on Python 3.10, 3.11, or 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first crop recommendation trains a small Random Forest and writes:

- `data/crop_recommendation.csv`
- `models/crop_recommender.joblib`
- `figures/feature_correlation.png`

History is stored in `data/agri_assistant.db` (SQLite). That file stays on your machine.

## How the modules fit together

1. **Disease detection** (`src/disease_detection.py`) resizes the photo and, if `models/disease_cnn.keras` is missing, measures green, yellow, brown, rust, and powdery pixels inside the leaf. Red marks that area. Symptoms and treatment come from `data/disease_knowledge.json`.
2. **Grad-CAM** (`src/gradcam.py`) runs only after you train the CNN. It highlights the pixels that pushed the model toward the chosen class.
3. **Crop recommendation** (`src/crop_recommendation.py`) fits a scikit-learn Random Forest on typical ranges in `data/crop_profiles.json`. Swap in a real soil-test CSV with the same columns when you have one: `N,P,K,temperature,humidity,ph,rainfall,label`.
4. **Fertilizer** (`src/fertilizer_recommendation.py`) uses those same ranges. It does not invent a precise lab dose.
5. **Weather** (`src/weather_service.py`) geocodes a place and loads a 7-day forecast. No key is required.
6. **Chat** (`src/chatbot.py`) retrieves the closest notes with TF-IDF. If FAISS and sentence-transformers are installed, it uses embeddings instead. If an API key is set, LangChain (when installed) or a direct chat API writes the answer from those notes only.
7. **Database and dashboard** save each check and build a PDF with `fpdf2`.

## Train the disease CNN

Put photos in class folders whose names match `configuration.DISEASE_CLASSES`:

```
data/plantvillage/Healthy/
data/plantvillage/Early Blight/
data/plantvillage/Late Blight/
data/plantvillage/Leaf Spot/
data/plantvillage/Powdery Mildew/
data/plantvillage/Rust/
data/plantvillage/Bacterial Spot/
data/plantvillage/Yellow Leaf Curl/
```

On Python 3.10–3.12:

```bash
pip install -r requirements-ai.txt
python -m src.train_disease --data data/plantvillage --epochs 8
```

Restart the app. Disease detection will load the Keras model and show Grad-CAM.

The public [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) dataset is a common source. Map its folder names onto the class names above. The colour scan remains available as a fallback if the weights fail to load.

## Optional chat model

Copy `.env.example` to `.env` or add Streamlit secrets.

```bash
# Any OpenAI-compatible API
AGRI_LLM_API_KEY=your_key
AGRI_LLM_BASE_URL=https://api.openai.com/v1
AGRI_LLM_MODEL=gpt-4o-mini
```

Or set `HF_TOKEN` to call the Hugging Face router. Without a key, the chat still answers from `data/knowledge_base.json` in the selected language.

For FAISS retrieval and the LangChain chain:

```bash
pip install -r requirements-ai.txt
```

## Deploy

### This computer

```bash
streamlit run app.py
```

Open the local URL Streamlit prints, usually `http://localhost:8501`.

### Docker

The image uses Python 3.11 so TensorFlow and the other AI extras can install.

```bash
docker build -t smart-agri-ai .
docker run --rm -p 8501:8501 smart-agri-ai
```

### Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. In Streamlit Cloud, create an app from `app.py`.
3. Set the Python version to 3.11 if you also install `requirements-ai.txt`. The default `requirements.txt` is enough for the core app.
4. Put `AGRI_LLM_API_KEY` in the app secrets if you want generative chat. Do not commit `.env`.

The SQLite file on Cloud is temporary. History lasts for that running container, which is fine for a demo.

## Limits

- The included crop model learns typical ranges, not your district's soil survey.
- The colour leaf scan can confuse stain, shadow, and disease. It is a screening aid.
- Fertilizer sentences are educational. A soil lab dose is the one to buy.
- Chat answers are limited to the notes in `data/knowledge_base.json` unless you add a model key. Even then, the prompt tells the model not to invent spray doses.
- Scheme rules such as PM-KISAN change. Use the official portal.

## Tech stack

Python, Streamlit, OpenCV, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, SQLite, Plotly, Pillow, and optional TensorFlow/Keras, Hugging Face, FAISS, and LangChain.
