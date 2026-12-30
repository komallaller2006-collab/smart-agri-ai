"""PDF report of saved disease, crop, fertilizer, and chat history."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configuration import REPORTS_DIR
from src.database import fetch_table, summary_counts


def _font_path() -> Path | None:
    candidates = [
        Path(r"C:\Windows\Fonts\Nirmala.ttf"),
        Path(r"C:\Windows\Fonts\nirmala.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _clip(text: str, limit: int = 280) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def build_report_pdf() -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()
    font = _font_path()
    if font is not None:
        pdf.add_font("Body", "", str(font))
        pdf.set_font("Body", size=16)
    else:
        pdf.set_font("Helvetica", size=16)

    def write(text: str, size: int = 11, height: int = 6) -> None:
        pdf.set_font("Body" if font is not None else "Helvetica", size=size)
        safe = text if font is not None else text.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, height, safe)
        pdf.ln(1)

    counts = summary_counts()
    write("Smart Agriculture AI report", size=18, height=9)
    write(datetime.now().strftime("Created %Y-%m-%d %H:%M"))
    write(
        "This report lists checks saved in the local database. "
        "It is a study aid. Confirm disease sprays and fertilizer doses with a local officer."
    )
    write(
        "Counts: "
        f"{counts['disease_history']} disease checks, "
        f"{counts['crop_history']} crop recommendations, "
        f"{counts['fertilizer_history']} fertilizer plans, "
        f"{counts['chat_history']} chat messages."
    )

    write("Disease checks", size=14, height=8)
    for row in fetch_table("disease_history", limit=8):
        write(
            f"{row['created_at']} | {row['disease_name']} | confidence {row['confidence']:.0%}"
            if row["confidence"] is not None
            else f"{row['created_at']} | {row['disease_name']}"
        )
        write(_clip(row["treatment"] or ""))

    write("Crop recommendations", size=14, height=8)
    for row in fetch_table("crop_history", limit=8):
        confidence = row["confidence"] or 0
        write(f"{row['created_at']} | {row['recommended_crop']} | confidence {confidence:.0%}")
        write(_clip(row["reasoning"] or ""))

    write("Fertilizer plans", size=14, height=8)
    for row in fetch_table("fertilizer_history", limit=8):
        write(f"{row['created_at']} | {row['crop']}")
        write(_clip(row["recommendation"] or ""))

    write("Recent questions", size=14, height=8)
    for row in fetch_table("chat_history", limit=6):
        write(f"Q: {_clip(row['question'] or '', 160)}")
        write(f"A: {_clip(row['answer'] or '', 220)}")

    raw = pdf.output()
    return bytes(raw)


def save_report() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / datetime.now().strftime("agri_report_%Y%m%d_%H%M%S.pdf")
    path.write_bytes(build_report_pdf())
    return path
