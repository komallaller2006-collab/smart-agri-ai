"""SQLite history for disease checks, crops, fertilizer, chat, and predictions."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configuration import DB_PATH

TABLES = (
    "prediction_history",
    "disease_history",
    "crop_history",
    "fertilizer_history",
    "chat_history",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    module TEXT NOT NULL,
    summary TEXT,
    result TEXT,
    confidence REAL
);

CREATE TABLE IF NOT EXISTS disease_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    image_name TEXT,
    disease_name TEXT NOT NULL,
    confidence REAL,
    symptoms TEXT,
    treatment TEXT,
    prevention TEXT,
    model_used TEXT
);

CREATE TABLE IF NOT EXISTS crop_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    nitrogen REAL,
    phosphorus REAL,
    potassium REAL,
    temperature REAL,
    humidity REAL,
    rainfall REAL,
    ph REAL,
    recommended_crop TEXT,
    confidence REAL,
    reasoning TEXT
);

CREATE TABLE IF NOT EXISTS fertilizer_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    crop TEXT,
    nitrogen REAL,
    phosphorus REAL,
    potassium REAL,
    ph REAL,
    recommendation TEXT,
    advice TEXT
);

CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    language TEXT,
    question TEXT,
    answer TEXT,
    sources TEXT
);
"""


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def connect():
    """Open a database connection and commit only when the block succeeds."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    with connect() as connection:
        connection.executescript(SCHEMA)


def _insert(query: str, values: tuple[Any, ...]) -> None:
    with connect() as connection:
        connection.execute(query, values)


def log_prediction(module: str, summary: str, result: str, confidence: float | None) -> None:
    _insert(
        """
        INSERT INTO prediction_history (created_at, module, summary, result, confidence)
        VALUES (?, ?, ?, ?, ?)
        """,
        (now_stamp(), module, summary, result, confidence),
    )


def log_disease(record: dict[str, Any]) -> None:
    _insert(
        """
        INSERT INTO disease_history (
            created_at, image_name, disease_name, confidence, symptoms,
            treatment, prevention, model_used
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_stamp(),
            record.get("image_name", ""),
            record["disease"],
            record.get("confidence"),
            record.get("symptoms", ""),
            record.get("treatment", ""),
            record.get("prevention", ""),
            record.get("model_used", ""),
        ),
    )
    log_prediction(
        "disease",
        record.get("image_name", ""),
        record["disease"],
        record.get("confidence"),
    )


def log_crop(record: dict[str, Any]) -> None:
    _insert(
        """
        INSERT INTO crop_history (
            created_at, nitrogen, phosphorus, potassium, temperature, humidity,
            rainfall, ph, recommended_crop, confidence, reasoning
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_stamp(),
            record["N"],
            record["P"],
            record["K"],
            record["temperature"],
            record["humidity"],
            record["rainfall"],
            record["ph"],
            record["crop"],
            record["confidence"],
            record["reasoning"],
        ),
    )
    log_prediction("crop", record["crop"], record["crop"], record["confidence"])


def log_fertilizer(record: dict[str, Any]) -> None:
    _insert(
        """
        INSERT INTO fertilizer_history (
            created_at, crop, nitrogen, phosphorus, potassium, ph,
            recommendation, advice
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now_stamp(),
            record["crop"],
            record["N"],
            record["P"],
            record["K"],
            record["ph"],
            record["recommendation"],
            record["advice"],
        ),
    )
    log_prediction("fertilizer", record["crop"], record["recommendation"], None)


def log_chat(language: str, question: str, answer: str, sources: str) -> None:
    _insert(
        """
        INSERT INTO chat_history (created_at, language, question, answer, sources)
        VALUES (?, ?, ?, ?, ?)
        """,
        (now_stamp(), language, question, answer, sources),
    )


def fetch_table(name: str, limit: int = 100) -> list[dict[str, Any]]:
    if name not in TABLES:
        raise ValueError(f"Unknown table: {name}")
    with connect() as connection:
        rows = connection.execute(
            f"SELECT * FROM {name} ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]


def summary_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    with connect() as connection:
        for name in TABLES:
            counts[name] = int(connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
    return counts
