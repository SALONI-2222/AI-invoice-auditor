"""PDF text extraction: embedded text layer first, OCR only when there is none."""
from __future__ import annotations

import logging

import pdfplumber

from config.settings import get_settings
from services.ocr import ocr_pdf

log = logging.getLogger(__name__)


def extract_pdf(path: str) -> tuple[str, str]:
    """Return (raw_text, method). method is 'pdfplumber' or 'tesseract'."""
    settings = get_settings()
    pages: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    text = "\n\n".join(p.strip() for p in pages).strip()
    if len(text) >= settings.pdf_min_text_chars:
        return text, "pdfplumber"
    log.info("No usable text layer in %s (%d chars); falling back to OCR", path, len(text))
    return ocr_pdf(path), "tesseract"
