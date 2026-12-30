"""Farmer chatbot with local retrieval and an optional hosted language model.

The default path searches the JSON knowledge base with scikit-learn TF-IDF.
That works with no API key and answers in English, Hindi, or simple Haryanvi.
If FAISS and sentence-transformers are installed, retrieval uses embeddings.
If LangChain and an API key are available, the answer is written by the model
from the retrieved notes only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configuration import KNOWLEDGE_BASE_PATH, MODELS_DIR, llm_settings
from src.database import fetch_table, log_chat
from src.utils import show_disclaimer

LANGUAGES = {
    "English": "en",
    "हिन्दी": "hi",
    "हरियाणवी": "hry",
}
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "hry": "simple Haryanvi"}
TEXT_FIELD = {"en": "text_en", "hi": "text_hi", "hry": "text_hry"}


def load_knowledge() -> list[dict[str, str]]:
    with KNOWLEDGE_BASE_PATH.open(encoding="utf-8") as handle:
        records = json.load(handle)
    if not records:
        raise ValueError("The agriculture knowledge base is empty.")
    return records


class KnowledgeRetriever:
    """Small retrieval layer. FAISS is used when the extra packages are installed."""

    def __init__(self, records: list[dict[str, str]]):
        self.records = records
        self.backend = "tfidf"
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._faiss_index = None
        self._embedder = None
        if not self._try_faiss():
            corpus = [
                " ".join([item["topic"], item["text_en"], item["text_hi"], item["text_hry"]])
                for item in records
            ]
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2))
            self._matrix = self._vectorizer.fit_transform(corpus)

    def _try_faiss(self) -> bool:
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except Exception:
            return False
        try:
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            corpus = [f"{item['topic']}. {item['text_en']}" for item in self.records]
            vectors = model.encode(corpus, normalize_embeddings=True)
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(np.asarray(vectors, dtype="float32"))
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(MODELS_DIR / "faiss.index"))
            self._faiss_index = index
            self._embedder = model
            self.backend = "faiss"
            return True
        except Exception:
            return False

    def search(self, question: str, limit: int = 3) -> list[tuple[dict[str, str], float]]:
        if self.backend == "faiss" and self._embedder is not None:
            query = self._embedder.encode([question], normalize_embeddings=True)
            scores, indices = self._faiss_index.search(np.asarray(query, dtype="float32"), limit)
            found = []
            for score, index in zip(scores[0], indices[0]):
                if index < 0 or float(score) < 0.25:
                    continue
                found.append((self.records[int(index)], float(score)))
            return found
        assert self._vectorizer is not None
        query_vector = self._vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self._matrix).ravel()
        order = np.argsort(scores)[::-1][:limit]
        return [
            (self.records[int(index)], float(scores[int(index)]))
            for index in order
            if scores[int(index)] > 0.08
        ]


def _fallback_answer(language: str, hits: list[tuple[dict[str, str], float]]) -> str:
    if not hits:
        messages = {
            "en": "I am not sure about that. Ask in simpler words, or check with your agriculture officer.",
            "hi": "मुझे इस बात का पक्का उत्तर नहीं मिला। आसान शब्दों में पूछें, या कृषि अधिकारी से पूछें।",
            "hry": "भाई, ए बात मेरे नोट्स म्हं नहीं सै। सरल शब्दों म्हं पूछ, या कृषि अधिकारी ते पूछ ले।",
        }
        return messages[language]
    field = TEXT_FIELD[language]
    parts = [item[field] for item, _score in hits[:2]]
    return "\n\n".join(parts)


def _context_block(hits: list[tuple[dict[str, str], float]]) -> str:
    blocks = []
    for item, score in hits:
        blocks.append(
            f"Topic: {item['topic']}\nEnglish: {item['text_en']}\nHindi: {item['text_hi']}\nHaryanvi: {item['text_hry']}"
        )
    return "\n\n".join(blocks)


def _answer_with_langchain(question: str, language: str, hits: list[tuple[dict[str, str], float]]) -> str | None:
    settings = llm_settings()
    if settings is None or not hits:
        return None
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
    except Exception:
        return None
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a patient agriculture assistant. Answer in {language_name} "
                "using short sentences a farmer can follow. Use only the notes. "
                "If the notes do not answer the question, say you are not sure and "
                "tell the farmer to ask a local agriculture officer. Do not invent spray doses.",
            ),
            ("human", "Notes:\n{context}\n\nQuestion: {question}"),
        ]
    )
    model = ChatOpenAI(
        api_key=settings["api_key"],
        base_url=settings["base_url"],
        model=settings["model"],
        temperature=0.2,
        timeout=30,
    )
    chain = prompt | model | StrOutputParser()
    return chain.invoke(
        {
            "language_name": LANGUAGE_NAMES[language],
            "context": _context_block(hits),
            "question": question,
        }
    )


def _answer_with_http(question: str, language: str, hits: list[tuple[dict[str, str], float]]) -> str | None:
    settings = llm_settings()
    if settings is None or not hits:
        return None
    import requests

    system = (
        f"You are a patient agriculture assistant. Answer in {LANGUAGE_NAMES[language]} "
        "using short sentences. Use only the notes. If the notes do not answer the "
        "question, say you are not sure and tell the farmer to ask a local agriculture "
        "officer. Do not invent spray doses.\n\nNotes:\n"
        + _context_block(hits)
    )
    response = requests.post(
        f"{settings['base_url']}/chat/completions",
        headers={"Authorization": f"Bearer {settings['api_key']}"},
        json={
            "model": settings["model"],
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
        },
        timeout=40,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


_RETRIEVER: KnowledgeRetriever | None = None


def shared_retriever() -> KnowledgeRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = KnowledgeRetriever(load_knowledge())
    return _RETRIEVER


def answer_question(question: str, language: str) -> dict[str, Any]:
    cleaned = question.strip()
    if len(cleaned) < 3:
        raise ValueError("Ask a slightly longer question.")
    if language not in TEXT_FIELD:
        raise ValueError("Choose English, Hindi, or Haryanvi.")
    hits = shared_retriever().search(cleaned)
    source = "local notes"
    try:
        generated = _answer_with_langchain(cleaned, language, hits)
        if generated:
            text = generated
            source = "LangChain + retrieved notes"
        else:
            generated = _answer_with_http(cleaned, language, hits)
            text = generated or _fallback_answer(language, hits)
            if generated:
                source = "API model + retrieved notes"
    except Exception:
        text = _fallback_answer(language, hits)
        source = "local notes (the online model was unavailable)"
    sources = ", ".join(item["topic"] for item, _score in hits) or "none"
    return {"answer": text, "sources": sources, "mode": source, "language": language}


def render_chat_page() -> None:
    import streamlit as st

    st.header("Farmer chat")
    st.write("Ask about watering, fertilizer, leaf spots, sowing, or harvest. Answers stay in simple language.")
    language_label = st.radio("Language", list(LANGUAGES), horizontal=True)
    language = LANGUAGES[language_label]
    settings = llm_settings()
    if settings is None:
        show_disclaimer(
            "No model API key is set, so answers come straight from the saved agriculture notes. "
            "Add AGRI_LLM_API_KEY or HF_TOKEN when you want a generative answer."
        )
    else:
        st.caption(f"Online model ready: {settings['provider']} / {settings['model']}")

    if "messages" not in st.session_state:
        history = list(reversed(fetch_table("chat_history", limit=8)))
        messages = []
        for item in history:
            messages.append({"role": "user", "content": item["question"]})
            messages.append({"role": "assistant", "content": item["answer"]})
        st.session_state["messages"] = messages

    prompts = [
        "When should I water wheat?",
        "NPK का मतलब क्या है?",
        "पत्ते पै भूरे धब्बे हों तो के करां?",
    ]
    columns = st.columns(len(prompts))
    for column, prompt in zip(columns, prompts):
        if column.button(prompt, use_container_width=True):
            st.session_state["pending_question"] = prompt

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("caption"):
                st.caption(message["caption"])

    typed = st.chat_input("Type the farmer's question")
    question = typed or st.session_state.pop("pending_question", None)
    if not question:
        return
    try:
        result = answer_question(question, language)
        log_chat(language, question, result["answer"], result["sources"])
        reply = result["answer"]
        caption = f"{result['mode']} · {result['sources']}"
    except Exception as error:
        reply = f"I could not answer that. {error}"
        caption = ""
    st.session_state["messages"].append({"role": "user", "content": question})
    st.session_state["messages"].append({"role": "assistant", "content": reply, "caption": caption})
    st.rerun()
